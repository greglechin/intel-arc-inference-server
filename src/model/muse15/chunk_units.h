#pragma once
// The units of a prompt chunk on several cards and what is true of them (mqb/prefill/order.h): crossings.h's. Every unit but
// the last holds two products and takes longer than what it sends takes to cross, so none names a place to cut.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "mqb/prefill/order.h"

namespace model::muse {

struct ChunkShape {
  uint64_t pos = 0, rows = 0, hidden = 0;
  uint32_t layers = 0;
  uint64_t q = 0, qkvg = 0, inter = 0;   // the card's widths
  uint64_t window = 0, sum_bytes = 2;    // the keys most layers read; bytes of a value of the sums as they cross
};
inline std::vector<mqb::prefill::Unit> unit_facts(const ChunkShape& c) {
  const uint64_t C = c.rows, H = c.hidden;
  std::vector<mqb::prefill::Unit> facts = mqb::prefill::units_alike(2 * c.layers + 1, {.sends = C * H * c.sum_bytes});
  for (uint32_t u = 0; u + 1 < facts.size(); ++u)   // a row's keys at a twelfth of a product's rate
    facts[u].macs = u % 2 ? 3 * C * H * c.inter : C * H * (c.qkvg + c.q) + 12 * C * std::min(c.pos + C, c.window) * c.q;
  facts.back().sends = 0, facts.back().bytes = C * H * 2 * 4;
  return facts;
}

}  // namespace model::muse
