#pragma once
// Where each routed expert of a card lies, as the lists read it (Part::table) and as this component does: written once a
// load has put the layers' blocks where they stay.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "mqb/experts/part.h"
#include "mqb/experts/tier.h"

namespace mqb::experts {

// One layer's blocks: the experts on the card one behind the other in rising order, gate||up and down apart; the others in
// host memory alike, all their gate||up blocks in front of their down blocks.
struct Blocks {
  const void *gate_up = nullptr, *down = nullptr;
  void* host = nullptr;
  size_t gate_up_bytes = 0, down_bytes = 0;   // one expert's
};

// Layer `l` behind the layers of `part`; its part of the table, u64 [2][experts], behind `rows`.
inline void add_layer(Part& part, std::vector<uint64_t>& rows, const Tier& tier, uint32_t l, const Blocks& b) {
  const size_t E = tier.experts, up = b.gate_up_bytes, down = b.down_bytes, away = E - tier.n_vram(l), first = rows.size();
  Layer& out = part.layers.emplace_back();
  out.gate_up = up;
  out.down = down;
  if (away)
    out.host = {.base = static_cast<std::byte*>(b.host), .bytes = away * (up + down), .experts = uint32_t(away),
                .parts = {{{0, up}, {away * up, down}}}};
  rows.resize(first + 2 * E);
  const auto at = [](const void* base, size_t off) { return reinterpret_cast<uint64_t>(base) + off; };
  for (size_t e = 0, s = 0, t = 0; e < E; ++e) {
    const bool here = tier.resident(l, uint32_t(e));
    rows[first + e] = here ? at(b.gate_up, s * up) : at(b.host, t * up);
    rows[first + E + e] = here ? at(b.down, s * down) : at(b.host, away * up + t * down);
    ++(here ? s : t);
  }
}

}  // namespace mqb::experts
