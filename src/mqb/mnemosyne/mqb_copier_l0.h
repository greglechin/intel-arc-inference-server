#pragma once
// MQBCopier's lists on a Level Zero card: copies on one of the card's copy-only engines, zeros on its compute engine
// (the two never touch the same bytes: MQBCopier's pieces do not overlap), and a prompt pass's own list for the time
// of a hook.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <level_zero/ze_api.h>

#include "mqb/mnemosyne/mqb_copier.h"
#include "l0/error.h"
#include "l0/cmdlist.h"
#include "l0/context.h"

namespace mqb::mnemosyne {

namespace copier_l0 {
inline void copy_rows(ze_command_list_handle_t list, void* dst, size_t dst_pitch, const void* src, size_t src_pitch,
                      size_t width, size_t rows, ze_event_handle_t signal = nullptr) {
  const ze_copy_region_t region{0, 0, 0, uint32_t(width), uint32_t(rows), 0};   // depth 0: a 2D copy
  ZE_CHECK(zeCommandListAppendMemoryCopyRegion(list, dst, &region, uint32_t(dst_pitch), 0, src, &region,
                                               uint32_t(src_pitch), 0, signal, 0, nullptr));
}

// The marks of one in-order list: mark n is an event its n-th marked command signals at its end, so everything
// appended before has ended too. kEvents events go round: one is taken again only once its mark is reached, and
// while none is free a command goes without (kNone: the list's end stands for it).
class Marks {
 public:
  static constexpr uint32_t kEvents = 256, kNone = ~uint32_t{0};
  // `bare`: the list already holds commands
  Marks(ze_event_pool_handle_t pool, uint32_t first, bool bare) : bare_(bare) {
    for (uint32_t i = 0; i < kEvents; ++i) {
      ze_event_desc_t d{};
      d.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
      d.index = first + i;
      d.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      d.wait = ZE_EVENT_SCOPE_FLAG_HOST;
      ZE_CHECK(zeEventCreate(pool, &d, &events_[i]));
    }
  }
  ~Marks() {
    for (ze_event_handle_t e : events_)
      if (e) zeEventDestroy(e);
  }
  Marks(const Marks&) = delete("owns Level Zero handles it destroys");
  Marks& operator=(const Marks&) = delete("owns Level Zero handles it destroys");
  // The event of the next mark, for the command that carries it (null: none is free, the command goes without).
  ze_event_handle_t next() {
    const uint32_t n = issued_ + 1;
    if (n > kEvents && !reached(n - kEvents)) return nullptr;
    ZE_CHECK(zeEventHostReset(events_[n % kEvents]));
    issued_ = n;
    return events_[n % kEvents];
  }
  // The mark of the list's last command: its own where it carries one, kNone where it went without, 0 on a list
  // nothing was appended to.
  uint32_t last() const { return bare_ ? kNone : issued_; }
  void appended(bool marked) { bare_ = !marked; }
  bool reached(uint32_t mark) {
    if (mark <= reached_ || issued_ - mark >= kEvents) return true;   // its event went round: it was reached then
    const ze_result_t r = zeEventQueryStatus(events_[mark % kEvents]);
    if (r == ZE_RESULT_NOT_READY) return false;
    ZE_CHECK(r);
    reached_ = mark;
    return true;
  }
  void wait(uint32_t mark) {
    if (reached(mark)) return;
    l0::wait_to_end("zeEventHostSynchronize",
                    [&](uint64_t t) { return zeEventHostSynchronize(events_[mark % kEvents], t); });
    reached_ = std::max(reached_, mark);
  }

 private:
  std::array<ze_event_handle_t, kEvents> events_{};
  uint32_t issued_ = 0, reached_ = 0;
  bool bare_;   // the last command appended carries no mark
};
}  // namespace copier_l0

// One of the copier's own lists on a card. Restores run on another copy engine than the saves where the card has two,
// so a chat that comes back does not wait for one that leaves.
class L0CopyList final : public CopyList {
 public:
  // `slices`: the card's allocation for rows past a strided copy's reach, `slice_bytes` long (null: none)
  L0CopyList(l0::Context& ctx, MQBCopier::Kind kind, uint8_t* slices = nullptr, size_t slice_bytes = 0)
      : ctx_(ctx), copies_(l0::CmdList::immediate_copy(ctx, kind == MQBCopier::Kind::Restore ? 1 : 0)), slices_(slices),
        slice_bytes_(slices ? slice_bytes : 0) {}
  ~L0CopyList() override {
    if (pool_) {   // the events go after the commands that signal them
      try {
        wait();
      } catch (const std::exception&) {
      }
      copy_marks_.reset();
      zero_marks_.reset();
      zeEventPoolDestroy(pool_);
    }
  }
  void copy(void* dst, const void* src, size_t bytes) override {
    copied_ = true;
    put(copy_held_, copy_marks_, [this, dst, src, bytes](ze_event_handle_t e) { copies_.copy(dst, src, bytes, e); });
  }
  void copy_rows(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows) override {
    copied_ = true;
    put(copy_held_, copy_marks_, [=, this](ze_event_handle_t e) {
      copier_l0::copy_rows(copies_.handle(), dst, dst_pitch, src, src_pitch, width, rows, e);
    });
  }
  void zero(void* dst, size_t bytes) override {
    if (!zeros_) zeros_.emplace(l0::CmdList::immediate_async(ctx_));
    put(zero_held_, zero_marks_, [this, dst, bytes](ze_event_handle_t e) { zeros_->fill(dst, 0u, bytes, e); });
  }
  // Between mark_open and mark_close the last command of each of the two lists is held back, so that it is the one
  // that signals the mark: no command is added for it. The mark is both lists' (the copies' in the low half).
  void mark_open() override {
    if (!pool_) {
      ze_event_pool_desc_t d{};
      d.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
      d.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
      d.count = 2 * copier_l0::Marks::kEvents;
      ze_device_handle_t dev = ctx_.device();
      ZE_CHECK(zeEventPoolCreate(ctx_.handle(), &d, 1, &dev, &pool_));
      copy_marks_.emplace(pool_, 0, copied_);
      zero_marks_.emplace(pool_, copier_l0::Marks::kEvents, zeros_.has_value());
    }
    open_ = true;
  }
  uint64_t mark_close() override {
    open_ = false;
    const auto close = [](Cmd& held, copier_l0::Marks& m) {
      if (Cmd cmd = std::exchange(held, {})) {
        const ze_event_handle_t e = m.next();
        cmd(e);
        m.appended(e != nullptr);
      }
      return uint64_t(m.last());
    };
    const uint64_t copies = close(copy_held_, *copy_marks_);
    return close(zero_held_, *zero_marks_) << 32 | copies;
  }
  bool reached(uint64_t mark) override {
    const auto on = [](uint32_t m, copier_l0::Marks& marks, l0::CmdList* list) {
      return m == copier_l0::Marks::kNone ? !list || list->host_synchronize(0) : marks.reached(m);
    };
    if (!pool_) return done();
    return on(uint32_t(mark), *copy_marks_, &copies_) &&
           on(uint32_t(mark >> 32), *zero_marks_, zeros_ ? &*zeros_ : nullptr);
  }
  void wait_mark(uint64_t mark) override {
    if (!pool_) return wait();
    if (uint32_t(mark) == copier_l0::Marks::kNone) copies_.host_synchronize();
    else copy_marks_->wait(uint32_t(mark));
    if (uint32_t(mark >> 32) != copier_l0::Marks::kNone) zero_marks_->wait(uint32_t(mark >> 32));
    else if (zeros_) zeros_->host_synchronize();
  }
  bool done() override { return copies_.host_synchronize(0) && (!zeros_ || zeros_->host_synchronize(0)); }
  void wait() override {
    copies_.host_synchronize();
    if (zeros_) zeros_->host_synchronize();
  }
  bool wait(uint64_t timeout_ns) override {
    return copies_.host_synchronize(timeout_ns) && (!zeros_ || zeros_->host_synchronize(timeout_ns));
  }
  uint8_t* slices() override { return slices_; }
  size_t slice_bytes() override { return slice_bytes_; }

 private:
  using Cmd = std::function<void(ze_event_handle_t)>;   // appends one command, which signals the event given
  // One command for a list: appended at once, or between mark_open and mark_close held back until the next one comes.
  void put(Cmd& held, std::optional<copier_l0::Marks>& marks, Cmd cmd) {
    if (!open_) {
      cmd(nullptr);
      if (marks) marks->appended(false);
      return;
    }
    if (Cmd before = std::exchange(held, std::move(cmd))) before(nullptr);
  }
  l0::Context& ctx_;
  l0::CmdList copies_;
  std::optional<l0::CmdList> zeros_;
  ze_event_pool_handle_t pool_ = nullptr;   // made at the first mark
  std::optional<copier_l0::Marks> copy_marks_, zero_marks_;
  Cmd copy_held_, zero_held_;
  bool open_ = false;
  bool copied_ = false;   // the copies' list holds commands
  uint8_t* slices_;
  size_t slice_bytes_;
};

// A prompt pass's list, for the saves inside one of its hooks: the pass executes it and waits for it.
class L0HookList final : public CopyList {
 public:
  explicit L0HookList(ze_command_list_handle_t list) : list_(list) {}
  void copy(void* dst, const void* src, size_t bytes) override {
    ZE_CHECK(zeCommandListAppendMemoryCopy(list_, dst, src, bytes, nullptr, 0, nullptr));
  }
  void copy_rows(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows) override {
    copier_l0::copy_rows(list_, dst, dst_pitch, src, src_pitch, width, rows);
  }
  void zero(void*, size_t) override {}   // a save writes no zeros
  bool done() override { return true; }
  void wait() override {}
  using CopyList::wait;

 private:
  ze_command_list_handle_t list_;
};

// The copier of an engine on these cards (`slots` requests). `slices`: each card's allocation for rows past a strided
// copy's reach and its size (empty: no card has one).
inline std::unique_ptr<MQBCopier> l0_copier(std::vector<l0::Context*> cards, uint32_t slots,
                                            std::vector<std::pair<uint8_t*, size_t>> slices = {}) {
  const uint32_t n = uint32_t(cards.size());
  return std::make_unique<MQBCopier>(
      n, slots, [cards = std::move(cards), slices = std::move(slices)](uint32_t card, MQBCopier::Kind k) {
        const auto [via, bytes] = card < slices.size() ? slices[card] : std::pair<uint8_t*, size_t>{nullptr, 0};
        return std::unique_ptr<CopyList>(std::make_unique<L0CopyList>(*cards.at(card), k, via, bytes));
      });
}

}  // namespace mqb::mnemosyne
