#pragma once
// The units of a prompt chunk on several cards and what is true of them (mqb/prefill/order.h), in the order Units::record
// ends them.
//
// A visit of a chunk whose rows the cards split: the work in front of the attention, whose rows cross, the attention,
// whose parts of the sum do, and the same two of the experts. The attention and the experts can be cut behind their first
// products. A whole chunk has the attention and the experts, each with the work in front of it. The first visit has none
// that is split. A chunk's lane holds all its rows, so nothing is kept in scratch the chunks share. What a visit leaves
// for the next chunk is written in the unit behind its experts.
#include <cstdint>
#include <span>
#include <vector>

#include "model/inkling2/inkling2.h"
#include "mqb/prefill/order.h"

namespace model::inkling2 {

struct ChunkShape {
  uint64_t pos = 0, rows = 0, own = 0;                    // own: the rows whose work between the products a card does
  bool split = false, cut = false;                        // Chunk::split; it is cut everywhere
  uint64_t q = 0, kv = 0, inter = 0;                      // the card's widths
  uint64_t sum_bytes = 2, route_bytes = 0, tap_bytes = 0; // a value of the sums as they cross; a row's route, its taps
  bool heads = false;                                     // a prompt ends in the chunk
};
inline std::vector<mqb::prefill::Unit> unit_facts(std::span<const Inkling2Visit> visits, const ChunkShape& c) {
  using mqb::prefill::Unit;
  const uint64_t H = Inkling2Desc::hidden, m = c.rows, sum = (c.split ? m - c.own : m) * H * c.sum_bytes;
  const uint32_t count = uint32_t(visits.size());
  std::vector<Unit> facts;
  // the launches in front of the cut and behind it
  const auto block = [&](const Unit& first, const Unit& rest) {
    if (c.split && c.cut) facts.push_back(first), facts.push_back(rest);
    else facts.push_back({.macs = first.macs + rest.macs, .bytes = first.bytes + rest.bytes, .sends = rest.sends,
                          .reads = rest.reads, .leaves = rest.leaves});
  };
  for (uint32_t i = 0; i < count; ++i) {
    const Inkling2Visit& v = visits[i];
    const bool window = v.window != 0;
    // how often the work in front goes over its fp32 rows
    const auto passes = [&](uint64_t n) { return c.own * H * 4 * (v.controller ? n : n / 3); };
    const uint64_t streams = window && !v.controller ? 1 : 3, front = i == 0 ? 0 : passes(40), routed = passes(20);
    if (c.split && i > 0) facts.push_back({.bytes = front, .sends = c.own * H * 2 * streams, .reads = i, .leaves = i});
    // the products of q, gate, relative, k and v; then a row's keys at a twelfth of a product's rate, and o_proj
    const uint64_t keys = window ? uint64_t(Inkling2Desc::window) : c.pos + m;
    block({.macs = m * H * (3 * c.q + 2 * c.kv), .bytes = c.split ? 0 : front, .reads = i + 1, .leaves = i},
          {.macs = 12 * m * keys * c.q + m * c.q * H, .sends = sum, .reads = i + 1, .leaves = i});
    if (c.split) facts.push_back({.bytes = routed, .sends = c.own * (H * 2 + c.route_bytes), .reads = i + 1, .leaves = i});
    // the experts' 4-bit products run at half a bf16 one's rate
    const uint64_t experts = 2 * m * Inkling2Desc::top_k * H * c.inter;
    block({.macs = 2 * experts, .bytes = c.split ? 0 : routed, .reads = i + 1, .leaves = i},
          {.macs = experts, .bytes = 20 * m * H * 4, .sends = sum, .reads = i + 1, .leaves = i});
  }
  Unit last{.bytes = c.own * H * 4 * 10, .reads = count, .leaves = count};
  if (c.split && (c.heads || c.tap_bytes != 0)) {   // the final norm's rows cross for the head and the taps
    last.sends = c.own * (H * 2 + c.tap_bytes);
    facts.push_back(last);
    last.bytes = last.sends = 0;
  }
  facts.push_back(last);
  return facts;
}

}  // namespace model::inkling2
