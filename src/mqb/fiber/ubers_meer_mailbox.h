#pragma once
// UbersMeerFiber::Mailbox: the memory of the decode lists' crossings, for a copy of any number of cards.
//
// A box is a kind of crossing (UbersMeerFiber::Box). Each card holds, in its own memory, one landing a box for
// every other card of the copy (a card reads flags only in its own memory), its sender's and its reader's counters,
// its own part where the box keeps one, and one record of its first failure for all boxes. A card's engine takes
// its ends of a box while it records a list and binds them to its kernels; the kernels' layout inside a landing is
// the model's (mqb/fiber/tp_protocol.h, kernels/cards/mail.h). One card has no landing and nothing crosses.
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/engine/seat.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/fiber/ubers_meer_fiber.h"

namespace mqb::fiber {

class UbersMeerFiber::Mailbox {
 public:
  // `cards`: the copy's cards in rank order. `boxes`: copied; a box's name is a string that outlives the mailbox.
  Mailbox(std::span<l0::Context* const> cards, std::span<const Box> boxes)
      : boxes_(boxes.begin(), boxes.end()), n_(uint32_t(cards.size())) {
    if (n_ == 0) throw std::invalid_argument("UbersMeerFiber::Mailbox: no card");
    cards_.resize(n_);
    if (n_ == 1) return;
    const size_t bytes = mailbox_bytes(boxes_, n_);
    for (uint32_t r = 0; r < n_; ++r) {
      Card& c = cards_[r];
      c.imm = std::make_unique<l0::CmdList>(l0::CmdList::immediate(*cards[r]));
      c.mem = std::make_unique<l0::Mem>(*cards[r], l0::MemKind::Device, bytes, kLandingAlign);
      c.state = std::make_unique<l0::Mem>(*cards[r], l0::MemKind::Device, kStateBytes);
      c.state_host = std::make_unique<l0::Mem>(*cards[r], l0::MemKind::Host, kStateBytes);
      // the card's memory in box order: the landings (one a sending card, rank order), the two counters, the own part
      size_t at = 0;
      auto* base = c.mem->as<uint8_t>();
      for (const Box& b : boxes_) {
        Slice s;
        at = mailbox_up(at, kLandingAlign);   // a box's landings start on a page
        for (uint32_t k = 0; k + 1 < n_; ++k) {
          s.in.push_back(base + at);
          at += mailbox_up(b.landing_bytes, kLandingAlign);
        }
        s.send_ctr = b.counter_bytes ? base + at : nullptr;
        at += mailbox_up(b.counter_bytes, kMailboxAlign);
        s.take_ctr = b.counter_bytes ? base + at : nullptr;
        at += mailbox_up(b.counter_bytes, kMailboxAlign);
        s.own = b.own_bytes ? base + at : nullptr;
        at += mailbox_up(b.own_bytes, kMailboxAlign);
        c.boxes.push_back(std::move(s));
      }
    }
    // a card's sender writes the landing each other card holds for it: the other cards in rank order
    for (uint32_t r = 0; r < n_; ++r)
      for (uint32_t b = 0; b < boxes_.size(); ++b)
        for (uint32_t t = 0; t < n_; ++t)
          if (t != r) cards_[r].boxes[b].out.push_back(cards_[t].boxes[b].in[r < t ? r : r - 1]);
    zero();
  }

  uint32_t cards() const { return n_; }
  std::span<const Box> boxes() const { return boxes_; }

  // Card `card`'s ends of a box, as its kernels take them.
  struct Ends {
    std::span<void* const> out;   // the landings this card's sender writes, one in each other card, in rank order
    std::span<void* const> in;    // this card's landings, one a sending card, in rank order
    void* send_ctr = nullptr;
    void* take_ctr = nullptr;
    void* own = nullptr;
    void* state = nullptr;        // the card's failure words: one record of the first failure, every box
    engine::Seat seat;
    uint32_t limit = 0;
    bool crosses() const { return !out.empty(); }   // the one question a card's engine asks about the split
    // The rounds a wait of this kind polls before it gives up.
    uint32_t rounds(fiber::tp::Wait kind) const { return fiber::tp::spin_rounds(kind, limit); }
  };
  Ends at(uint32_t card, uint32_t box) const {
    const Card& c = cards_.at(card);
    Ends e;
    e.seat = {card, n_};
    e.limit = limit_;
    if (n_ == 1) return e;
    const Slice& s = c.boxes.at(box);
    e.out = s.out;
    e.in = s.in;
    e.send_ctr = s.send_ctr;
    e.take_ctr = s.take_ctr;
    e.own = s.own;
    e.state = c.state->ptr();
    return e;
  }

  // The failure words copied to host memory: appended by the card's engine at the end of a list that crosses.
  void report(l0::CmdList& list, uint32_t card) const {
    if (n_ == 1) return;
    const Card& c = cards_.at(card);
    list.copy(c.state_host->ptr(), c.state->ptr(), kStateBytes);
  }
  // After the lists have ended: a card's first failure, from the words its last list reported.
  struct Failure {
    uint32_t card = 0, status = 0, flag = 0, stamp = 0, want = 0, chunk = 0, failed = 0, late = 0;
    std::string what() const {
      return std::string(status == fiber::tp::kTimeout ? "a crossing's reader waited out its bound"
                                                : "a crossing's reader took a part without its data") +
             " (chunk " + std::to_string(chunk) + ", " + std::to_string(failed) + " chunks failed)";
    }
  };
  std::optional<Failure> failed(uint32_t card) const {
    if (n_ == 1) return std::nullopt;
    const auto* w = cards_.at(card).state_host->as<uint32_t>();
    if (w[fiber::tp::kStatus] == fiber::tp::kOk) return std::nullopt;
    return Failure{card,          w[fiber::tp::kStatus], w[fiber::tp::kFlag],   w[fiber::tp::kStamp],
                   w[fiber::tp::kWant],  w[fiber::tp::kChunk],  w[fiber::tp::kFailed], w[fiber::tp::kLate]};
  }
  // Every card idle: landings, counters, own parts and failure words start from zero.
  void zero() {
    for (Card& c : cards_) {
      if (!c.mem) continue;
      c.imm->fill(c.mem->ptr(), 0u, c.mem->size());
      c.imm->fill(c.state->ptr(), 0u, kStateBytes);
      std::memset(c.state_host->ptr(), 0, kStateBytes);
    }
  }
  // A test's: every wait polls this many rounds (0: the kernels' table).
  void set_rounds(uint32_t limit) { limit_ = limit; }

  static constexpr size_t kStateBytes = size_t(fiber::tp::kStateWords) * 4;

 private:
  struct Slice {   // a card's part of one box
    std::vector<void*> in, out;
    void* send_ctr = nullptr;
    void* take_ctr = nullptr;
    void* own = nullptr;
  };
  struct Card {
    std::unique_ptr<l0::CmdList> imm;   // synchronous: the fills of zero()
    std::unique_ptr<l0::Mem> mem, state, state_host;
    std::vector<Slice> boxes;
  };
  std::vector<Box> boxes_;
  uint32_t n_;
  uint32_t limit_ = 0;
  std::vector<Card> cards_;
};

}  // namespace mqb::fiber
