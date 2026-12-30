// The cards' Level Zero lists and events as UbersMeerFiber::Exchange records on them
// (mqb/fiber/ubers_meer_fiber.h): the one implementation every model's prompt pass takes.
//
// A card has a compute list, which runs its launches in order, and a copy list on its copy engine, whose copies run
// beside them. The events lie in one pool every card sees. A copy list waits on events; a compute list waits for a
// copy list's rows on a word in its own card's memory where the driver has that wait (l0::SyncEventPool::arrivals: a
// card reads an event in host memory late while rows cross), else on the event. A card without a copy engine copies
// on its compute list, in order.
//
// The pool is owned here: prepare() before a walk, release() for lists whose rows will not come, host_wait() for the
// host's waits, each within the bound prepare() was given. `Compute` is the model's compute list type (l0::CmdList or
// mqb::prefill::Context, through its UbersMeerCompute), `Copy` its copy list type (l0::CmdList, or a raw list
// handle).
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <level_zero/ze_api.h>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/sync_event.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/prefill/context.h"

namespace mqb::fiber {

// What the lists need of a compute list type.
template <class T>
struct UbersMeerCompute;
template <>
struct UbersMeerCompute<l0::CmdList> {
  static ze_command_list_handle_t handle(l0::CmdList& l) { return l.handle(); }
  static void before(l0::CmdList& l) { l.before(); }   // ahead of a command appended to handle()
  static void signal(l0::CmdList& l, ze_event_handle_t e) { l.barrier_signal(e); }
  static void wait(l0::CmdList& l, ze_event_handle_t e) { l.wait_event(e); }
  static void await(l0::CmdList& l, const l0::SyncEventPool& pool, uint32_t card, uint32_t i) {
    l.before();
    pool.await(l.handle(), card, i);
  }
  static bool ended(l0::CmdList& l, uint64_t timeout_ns) { return l.host_synchronize(timeout_ns); }
};
template <>
struct UbersMeerCompute<mqb::prefill::Context> {
  static ze_command_list_handle_t handle(mqb::prefill::Context& l) { return l.l0_list(); }
  static void before(mqb::prefill::Context& l) { l.before(); }
  static void signal(mqb::prefill::Context& l, ze_event_handle_t e) { l.signal(e); }
  static void wait(mqb::prefill::Context& l, ze_event_handle_t e) { l.wait_event(e); }
  static void await(mqb::prefill::Context& l, const l0::SyncEventPool& pool, uint32_t card, uint32_t i) {
    l.wait_arrival(pool, card, i);
  }
  static bool ended(mqb::prefill::Context& l, uint64_t timeout_ns) { return l.wait_for(timeout_ns); }
};
// ... and of a copy list type.
inline ze_command_list_handle_t ubers_meer_copy_handle(l0::CmdList& l) { return l.handle(); }
inline ze_command_list_handle_t ubers_meer_copy_handle(ze_command_list_handle_t l) { return l; }
inline bool ubers_meer_copy_ended(l0::CmdList& l, uint64_t timeout_ns) { return l.host_synchronize(timeout_ns); }
inline bool ubers_meer_copy_ended(ze_command_list_handle_t l, uint64_t timeout_ns) {
  return zeCommandListHostSynchronize(l, timeout_ns) == ZE_RESULT_SUCCESS;
}

template <class Compute, class Copy>
class UbersMeerLists final : public UbersMeerFiber::Lists {
 public:
  // `waits`: how a compute list waits for a crossing (the model's exchange settings).
  UbersMeerLists(std::vector<l0::Context*> cards, model::Wait waits)
      : cards_(std::move(cards)), lists_(cards_.size()), waits_(waits) {}

  // Card `card`'s lists for the walks that follow. `copy` null: the card has no copy engine.
  void bind(uint32_t card, Compute* compute, Copy* copy) { lists_.at(card) = {compute, copy}; }
  // Before a walk: a pool of `events` events at least, the arrival words at a new round, and the events the walks
  // before it signalled reset - a walk signals a part of the events its shape could name, and a reset is a call into
  // the driver each. `timeout_ns` bounds every wait of the host until the next call.
  void prepare(uint32_t events, uint64_t timeout_ns) override {
    if (!pool_ || pool_->size() < events) {
      std::vector<const l0::Context*> seen(cards_.begin(), cards_.end());
      pool_ = std::make_unique<l0::SyncEventPool>(*cards_.at(0), seen, events);   // its events are not signalled
      if (waits_ == model::Wait::Word) pool_->arrivals(cards_);
      signalled_.clear();
      all_signalled_ = false;
    }
    if (std::exchange(all_signalled_, false))
      for (uint32_t i = 0; i < pool_->size(); ++i) pool_->host_reset(i);
    else
      for (const uint32_t i : signalled_) pool_->host_reset(i);
    signalled_.clear();
    pool_->next_round();
    events_ = events;
    timeout_ns_ = timeout_ns;
  }
  // Lists that wait for rows which will not come go on: the walk's events signalled, every word written. False: the
  // words were not written within the bound.
  bool release() noexcept override {
    if (!pool_) return true;
    all_signalled_ = true;
    for (uint32_t i = 0; i < events_; ++i) {
      try {
        pool_->host_signal(i);
      } catch (...) {   // a lost card: its lists do not wait any more
      }
    }
    try {
      return pool_->release_arrivals(timeout_ns_);
    } catch (...) {
      return false;
    }
  }
  // Every bound list has ended, within the bound each.
  bool ended() noexcept override {
    bool all = true;
    for (Card& c : lists_) {
      try {
        if (c.compute) all = UbersMeerCompute<Compute>::ended(*c.compute, timeout_ns_) && all;
        if (c.copy) all = ubers_meer_copy_ended(*c.copy, timeout_ns_) && all;
      } catch (...) {
        all = false;
      }
    }
    return all;
  }
  void abandon() noexcept override {
    release();
    ended();
  }
  bool host_wait(uint32_t event) const override { return pool_->host_wait(event, timeout_ns_); }
  bool signalled(uint32_t event) const override { return pool_ && event < pool_->size() && pool_->signalled(event); }
  bool prepared() const { return pool_ != nullptr; }

  void signal(uint32_t card, uint32_t event) override {
    UbersMeerCompute<Compute>::signal(*compute(card), signals(event));
  }
  void signal_done(uint32_t card, uint32_t event) override { signal(card, event); }
  void wait_done(uint32_t card, uint32_t event) override {
    UbersMeerCompute<Compute>::wait(*compute(card), pool_->handle(event));
  }
  void wait(uint32_t card, uint32_t event) override {
    if (worded()) UbersMeerCompute<Compute>::await(*compute(card), *pool_, card, event);
    else UbersMeerCompute<Compute>::wait(*compute(card), pool_->handle(event));
  }
  void copy_wait(uint32_t card, uint32_t event) override {
    ze_event_handle_t e = pool_->handle(event);
    if (Copy* const c = lists_.at(card).copy) ZE_CHECK(zeCommandListAppendWaitOnEvents(ubers_meer_copy_handle(*c), 1, &e));
    else UbersMeerCompute<Compute>::wait(*compute(card), e);
  }
  void copy(uint32_t from, uint32_t, void* dst, const void* src, size_t row_bytes, size_t dst_pitch, size_t src_pitch,
            uint32_t count) override {
    if (count == 0) return;
    Copy* const c = lists_.at(from).copy;
    if (!c) UbersMeerCompute<Compute>::before(*compute(from));
    const ze_command_list_handle_t list =
        c ? ubers_meer_copy_handle(*c) : UbersMeerCompute<Compute>::handle(*compute(from));
    if (dst_pitch == row_bytes && src_pitch == row_bytes) {
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, dst, src, row_bytes * count, nullptr, 0, nullptr));
      return;
    }
    if (row_bytes > dst_pitch || row_bytes > src_pitch || dst_pitch > UINT32_MAX || src_pitch > UINT32_MAX)
      throw std::runtime_error("UbersMeerLists: a row is wider than its pitch, or a pitch exceeds 32 bits");
    const ze_copy_region_t region{0, 0, 0, uint32_t(row_bytes), count, 0};   // depth 0: rows at a pitch
    ZE_CHECK(zeCommandListAppendMemoryCopyRegion(list, dst, &region, uint32_t(dst_pitch), 0, src, &region,
                                                 uint32_t(src_pitch), 0, nullptr, 0, nullptr));
  }
  void copy_signal(uint32_t card, uint32_t event) override {
    Copy* const c = lists_.at(card).copy;
    if (!c) return signal(card, event);
    const ze_command_list_handle_t list = ubers_meer_copy_handle(*c);
    ZE_CHECK(zeCommandListAppendBarrier(list, signals(event), 0, nullptr));
    words(list, card, event);
  }
  // A crossing on a copy list is commands of their own, as every list has them: the waits, the copies, the barrier
  // that signals; then the word of each card that waits for it.
  void cross(uint32_t from, std::span<const uint32_t> waits, std::span<const CopyRows> copies, uint32_t sent,
             std::span<const uint32_t> waiters) override {
    Copy* const c = lists_.at(from).copy;
    if (!c) return UbersMeerFiber::Lists::cross(from, waits, copies, sent, waiters);
    for (const uint32_t w : waits) copy_wait(from, w);
    for (const CopyRows& r : copies) copy(from, r.to, r.dst, r.src, r.row_bytes, r.dst_pitch, r.src_pitch, r.count);
    const ze_command_list_handle_t list = ubers_meer_copy_handle(*c);
    ZE_CHECK(zeCommandListAppendBarrier(list, signals(sent), 0, nullptr));
    if (worded())
      for (const uint32_t card : waiters) pool_->arrive(list, card, sent);
  }
  void* copy_list(uint32_t card) override {
    Copy* const c = lists_.at(card).copy;
    return c ? ubers_meer_copy_handle(*c) : nullptr;
  }

 private:
  struct Card {
    Compute* compute = nullptr;
    Copy* copy = nullptr;
  };
  Compute* compute(uint32_t card) {
    Compute* const c = lists_.at(card).compute;
    if (!c || !pool_) throw std::logic_error("UbersMeerLists: a walk before bind() and prepare()");
    return c;
  }
  // The compute lists wait on words (the settings), a copy list's event has one on every card: every card has a
  // copy list, and the driver has the wait.
  bool worded() const {
    return waits_ == model::Wait::Word && pool_->has_arrivals() &&
           std::ranges::all_of(lists_, [](const Card& c) { return c.copy != nullptr; });
  }
  // Behind a crossing's copies on `list`: the word of every card, the ones that wait for the rows first, the
  // sender's own last. None where no compute list waits on one.
  void words(ze_command_list_handle_t list, uint32_t card, uint32_t event) {
    if (!worded()) return;
    for (uint32_t i = 1; i <= cards_.size(); ++i) pool_->arrive(list, uint32_t((card + i) % cards_.size()), event);
  }
  std::vector<l0::Context*> cards_;
  std::vector<Card> lists_;
  // An event a list signals: reset before the next walk.
  ze_event_handle_t signals(uint32_t event) {
    signalled_.push_back(event);
    return pool_->handle(event);
  }
  std::unique_ptr<l0::SyncEventPool> pool_;
  std::vector<uint32_t> signalled_;   // since the last prepare()
  bool all_signalled_ = false;        // release() signalled every event
  model::Wait waits_;
  uint32_t events_ = 0;         // the walk's: 0 .. events_ - 1 of the pool
  uint64_t timeout_ns_ = 0;
};

// The lists of a walk on immediate lists, one compute and one copy list a card: made at first use and bound.
using UbersMeerImmediateLists = UbersMeerLists<l0::CmdList, l0::CmdList>;
inline UbersMeerImmediateLists& immediate_lists(const std::vector<l0::Context*>& contexts,
                                                std::span<std::unique_ptr<l0::CmdList>> compute,
                                                std::span<std::unique_ptr<l0::CmdList>> copy,
                                                std::unique_ptr<UbersMeerImmediateLists>& lists, model::Wait waits) {
  if (!lists) lists = std::make_unique<UbersMeerImmediateLists>(contexts, waits);
  for (uint32_t r = 0; r < contexts.size(); ++r) {
    if (!compute[r]) compute[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(*contexts[r]));
    if (!copy[r]) copy[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(*contexts[r]));
    lists->bind(r, compute[r].get(), copy[r].get());
  }
  return *lists;
}

}  // namespace mqb::fiber
