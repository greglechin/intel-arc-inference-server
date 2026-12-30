#pragma once
// The conductor as XMXCaesar sees a copy: each card's prompt units with the two lists they record on, the exchange
// between the cards over those lists, a request's place and pages, the drafters' taps of a prompt's rows, and the
// join of the cards' first id.
#include <memory>
#include <span>
#include <vector>

#include "model/settings.h"
#include "l0/error.h"
#include "l0/launches.h"
#include "mqb/engine/conductor.h"
#include "mqb/fiber/ubers_meer_fiber_lists.h"
#include "mqb/prefill/xmx_caesar.h"

namespace mqb::engine {

class PromptCopy final : public mqb::prefill::Copy {
 public:
  // What the copy's settings say of a prompt call between the cards.
  struct Shape {
    uint32_t lanes = 1;                        // the chunks in flight
    bool joined = false;                       // the chunks of a walk run into each other: the host waits for each
    model::Wait waits = model::Wait::Event;    // how a compute list waits for rows that cross
    uint32_t max_len = 0;
    mqb::prefill::Embedding embedding{};
    uint64_t bound_ns = l0::kStuck;             // a call's bound
  };
  // `shares`: the model on each card, in rank order. `drafters` null: none.
  PromptCopy(Conductor& conductor, std::span<l0::Context* const> ctx, std::span<model::FamilyCard* const> shares,
             speculation::SpeculationEngine* drafters, const Shape& shape);

  // One call of `prompt` over this copy, and each run's request left where its rows ended.
  mqb::prefill::Read read(mqb::prefill::XMXCaesar& prompt, const mqb::prefill::Call& call);

  // From the next call on every launch of its compute lists signals an event of its own (`on`), or none again.
  void profile(bool on);
  // ... and what the last call launched on a card, with its times, once its first id is there. Valid until the next.
  const l0::Launches& launches(uint32_t card) const { return *cards_.at(card)->launches; }

  uint32_t cards() const override { return c_.cards(); }
  mqb::prefill::PromptUnits& units(uint32_t card) override { return *cards_.at(card)->units; }
  fiber::UbersMeerFiber::Exchange& exchange() override { return *exchange_; }
  fiber::UbersMeerFiber::Lists& lists() override { return *lists_; }
  uint32_t pos(uint32_t request) const override { return c_.pos(request); }
  uint32_t max_len() const override { return shape_.max_len; }
  mqb::prefill::Embedding embedding() const override { return shape_.embedding; }
  const media_tower::Placed* media(uint32_t request) const override { return c_.card(0).media(request); }
  void reserve(uint32_t request, uint32_t to) override;
  void flush(uint32_t request) override { c_.settle(request); }
  uint32_t window() const override;
  void reset_taps(uint32_t request) override;
  void points_over() override;
  void record_taps(uint32_t card, uint32_t request, uint32_t pos, uint32_t n, uint32_t snap,
                   const mqb::prefill::PromptUnits::Staged& staged) override;
  uint32_t joined_head(uint32_t request) override { return c_.joined_head(request); }
  void image_free(uint32_t card, void* base, size_t bytes) override;
  void storing(uint32_t request, bool image) override { c_.snapshot_in_place(request, !image); }
  void stored_wait(uint32_t request) override { c_.copier().state_wait(request); }
  void lose(uint32_t request) override { c_.lose(request); }
  uint64_t timeout_ns() const override { return shape_.bound_ns; }
  [[noreturn]] void fail(const std::string& what) override { c_.fail(what); }

 private:
  struct Card {
    Card(l0::Context& ctx, bool grouped)
        : compute(grouped ? l0::CmdList::immediate_async_grouped(ctx) : l0::CmdList::immediate_async(ctx)),
          copy(l0::CmdList::immediate_copy(ctx)) {}
    std::unique_ptr<l0::Launches> launches;   // a profile's; it goes after the list
    l0::CmdList compute, copy;
    mqb::prefill::PromptUnits* units = nullptr;
  };
  Conductor& c_;
  speculation::SpeculationEngine* drafters_;
  Shape shape_;
  std::vector<std::unique_ptr<Card>> cards_;
  std::unique_ptr<fiber::UbersMeerImmediateLists> lists_;
  std::unique_ptr<fiber::UbersMeerFiber::Exchange> exchange_;
};

}  // namespace mqb::engine
