#pragma once
// b70-decode --dump-taps for a model of the registry: a plain greedy run that writes what the model's block drafter
// reads of it (cli/tap_dump.h's file), on one card or several. The prompt up to its last TapDump::kKeep ids is read by
// the prompt pass, every position behind that by a step of one row, whose tapped rows (mqb::speculation::Taps) the first
// card that holds them gives.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/tap_dump.h"
#include "l0/memory.h"
#include "mqb/serve/mqb_served.h"
#include "mqb/speculation/speculation_engine.h"

namespace cli {

class TapReader {
 public:
  TapReader(mqb::engine::Copy& copy, std::span<l0::Context* const> ctx) : copy_(copy) {
    for (uint32_t r = 0; r < copy.cards() && !taps_; ++r)
      if (copy.share(r).taps().here()) taps_ = &copy.share(r).taps(), card_ = r;
    if (!taps_ || taps_->rows().slots == 0) throw std::runtime_error("--dump-taps: the model gives a drafter no rows");
    host_ = std::make_unique<l0::Mem>(*ctx[card_], l0::MemKind::Host, size_t(taps_->rows().hidden) * 2);
  }
  uint32_t hidden() const { return taps_->rows().hidden; }
  // Row `row` of the dump: the tapped rows of place 0's last step, whose one row it was.
  void read(TapDump& dump, uint32_t row) {
    const mqb::speculation::TapRows t = taps_->rows();
    const mqb::engine::card::Card& c = copy_.conductor().card(card_);
    const auto* const base = static_cast<const uint8_t*>(taps_->step_taps(c.list(0)));
    if (!base) throw std::logic_error("--dump-taps: a step left no tapped rows");
    const size_t r = c.row0(0), H = t.hidden;
    for (size_t s = 0; s < dump.taps.size(); ++s) {
      const size_t at = t.block ? (r / t.block * t.slots + s) * t.block + r % t.block : r * t.slots + s;
      copy_.conductor().now(card_).copy(host_->ptr(), base + at * H * 2, H * 2);
      std::copy_n(host_->as<uint16_t>(), H, dump.taps[s].data() + row * H);
    }
  }

 private:
  mqb::engine::Copy& copy_;
  mqb::speculation::Taps* taps_ = nullptr;
  uint32_t card_ = 0;
  std::unique_ptr<l0::Mem> host_;
};

// The list of one row for a step of place 0 as it stands.
inline uint32_t one_row_list(mqb::berghain::Cards& cards) {
  const std::vector<mqb::berghain::ListFacts>& lists = cards.facts().lists;
  const uint32_t pos = cards.pos(0);
  for (uint32_t i = 0; i < lists.size(); ++i)
    if (lists[i].rows == 1 && !lists[i].trees && lists[i].from <= pos && pos < lists[i].until) return i;
  throw std::logic_error("the model has no list of one row at position " + std::to_string(pos));
}

// `read` leaves place 0 behind the ids it is given, its pages taken up to `upto`.
template <class Read>
TapDump dump_taps(mqb::engine::Copy& copy, TapReader& taps, std::span<const uint32_t> layers, uint32_t vocab_used,
                  std::span<const uint32_t> prompt, uint32_t n, Read&& read) {
  mqb::berghain::Cards& cards = copy.batch();
  const uint32_t np = uint32_t(prompt.size());
  TapDump dump(np, n, taps.hidden(), vocab_used, {layers.begin(), layers.end()});
  dump.ids.assign(prompt.begin(), prompt.end());
  read(prompt.first(dump.tap_from), np + n);
  std::vector<float> logits(cards.facts().vocab);
  uint32_t id = prompt[dump.tap_from];
  cards.set_pending(0, id);
  for (uint32_t row = 0; row < dump.rows; ++row) {
    const uint32_t p = dump.tap_from + row;
    if (p >= np) dump.ids.push_back(int32_t(id));
    const mqb::berghain::Run run{.request = 0, .ids = {&id, 1}};
    const bool head = p + 1 >= np;   // its logits are read: a list may keep them only for a request that samples
    const mqb::berghain::Request place = 0;
    const uint32_t greedy =
        cards.verify(one_row_list(cards), {&run, 1}, head ? std::span(&place, 1) : std::span<const mqb::berghain::Request>{})[0];
    taps.read(dump, row);
    if (head) {
      cards.read_row(0, logits);
      dump.head(row, logits.data());
      dump.greedy[row] = int32_t(greedy);
    }
    const uint32_t next = p + 1 < np ? prompt[p + 1] : greedy;
    const mqb::berghain::Keep keep{.request = 0, .rows = 0, .next = next};
    cards.commit({&keep, 1});
    id = next;
  }
  return dump;
}

}  // namespace cli
