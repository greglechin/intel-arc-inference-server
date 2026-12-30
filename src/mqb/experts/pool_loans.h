#pragma once
// The K/V pool of a model whose experts need not all lie on the cards: how many pages it starts with, and how many it may
// take from the experts' memory later (mnemosyne::ElasticKv, a segment of pages at a time). Host arithmetic.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "mqb/experts/tier.h"
#include "mqb/mnemosyne/kv_form.h"

namespace mqb::experts {

// The pages that come before experts kept on the cards: each of several requests' first 65,536 positions, the length a
// start without --max-len gives one request before it keeps every expert there.
inline constexpr uint32_t kFirstPositions = 65536;
inline uint32_t pages_first(uint32_t requests, uint32_t max_len) {
  return requests * mnemosyne::kv_pages(max_len < kFirstPositions ? max_len : kFirstPositions);
}

// The driver's virtual memory page for an object of `bytes`: 64 KiB below 2 MiB, 2 MiB from there, as the B70's driver
// gives them; the planner's figure (the pool asks the driver, and refuses to start when it differs).
inline size_t vm_page(size_t bytes) { return bytes >= (size_t(2) << 20) ? size_t(2) << 20 : size_t(64) << 10; }
// A loan: its pages (0: no number up to 64 fills whole pages of every tensor's virtual memory), its bytes on each card.
struct Segment {
  uint32_t pages = 0;
  std::vector<size_t> bytes{};
};
// `tensors[card]`: what a page takes of each of the pool's tensors there.
Segment segment_of(std::span<const std::vector<size_t>> tensors);

// The pages of a pool asked for `pages` that are there from the start: whole segments, since loans begin behind them. 0: it
// starts with all it was asked for and does not grow. A pool gives up pages for that only where it is short of the first
// pages or of one request at its longest.
uint32_t start_pages(uint32_t pages, uint32_t segment, uint32_t requests, uint32_t max_len);

// The segments a pool of `base` pages may borrow of the experts' room `b`: up to `most` pages in all, for `first` of them
// also where every expert would fit beside fewer, and as many as host memory takes the experts for that leave the cards
// (`holds`, of the budget that is left).
uint32_t loans(const Budget& b, const Segment& s, uint32_t base, uint32_t most, uint32_t first,
               const std::function<bool(const Budget&)>& holds);

}  // namespace mqb::experts
