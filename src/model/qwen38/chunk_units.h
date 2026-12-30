#pragma once
// The units of a prompt chunk on several cards and what is true of them (mqb/prefill/order.h). A half of a layer, its mixer
// or its MLP, is one unit in a chunk whose rows are not split between the cards. In a split one each card folds and norms
// its own rows (Fold), which cross; then come the products that read every normed row (First) and the rest (Rest), which
// finds their rows in the scratch. The first half has no Fold: every card embeds and norms every row, with the products.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "mqb/prefill/order.h"

namespace model::q38 {

struct ChunkUnit {
  enum class Part : uint8_t { Whole, Fold, First, Rest };
  uint32_t half = 0;
  Part part = Part::Whole;
};
inline std::vector<ChunkUnit> chunk_units(uint32_t halves, bool split) {
  using Part = ChunkUnit::Part;
  std::vector<ChunkUnit> all;
  for (uint32_t u = 0; u < halves; ++u) {
    if (!split) {
      all.push_back({u, Part::Whole});
      continue;
    }
    if (u > 0) all.push_back({u, Part::Fold});
    all.push_back({u, Part::First});
    all.push_back({u, Part::Rest});
  }
  return all;
}

struct ChunkShape {
  uint64_t pos = 0, rows = 0, own = 0;   // own: the rows a card folds, every row where they are not split
  uint64_t hidden = 0, sum_bytes = 2;    // of a value of the sums as they cross
};
// A half's two products on a card, inputs by outputs; `delta`: a recurrent mixer, `keys`: a mixer that reads the rows' keys.
struct HalfSize {
  uint64_t in_k = 0, in_n = 0, out_k = 0, out_n = 0;
  bool delta = false, keys = false;
};
// The facts of chunk_units(sizes.size(), chunk.own < chunk.rows), one each.
inline std::vector<mqb::prefill::Unit> unit_facts(const std::vector<HalfSize>& sizes, const ChunkShape& c) {
  using Part = ChunkUnit::Part;
  // The products' partials, their normed rows and the int8 state.
  constexpr uint32_t kProducts = 1;
  const uint64_t H = c.hidden, C = c.rows;
  const bool split = c.own < C;
  std::vector<mqb::prefill::Unit> facts;
  for (const ChunkUnit& u : chunk_units(uint32_t(sizes.size()), split)) {
    const HalfSize& s = sizes[u.half];
    const bool fold = u.part == Part::Fold, first = u.part == Part::First, whole = u.part == Part::Whole;
    mqb::prefill::Unit f;
    f.reads = fold ? 0 : u.half + 1;
    f.leaves = fold || first ? u.half : u.half + 1;
    if (fold || whole) f.bytes += c.own * H * 2 * 6;   // the residual, two halves and the normed rows
    if (fold) f.sends = c.own * H * 2;
    if (!fold) f.writes = kProducts;
    if (first) f.keeps = kProducts;
    if (first || whole) f.macs += C * s.in_k * s.in_n;
    if (u.part == Part::Rest || whole) {
      f.macs += C * s.out_k * s.out_n;
      if (s.delta) f.bytes += 10 * C * 3 * s.out_k * 2;       // the recurrent block goes over its rows about ten times
      if (s.keys) f.macs += 8 * C * (c.pos + C) * s.out_k;    // a row's keys, at an eighth of a product's rate
      f.sends = (split ? C - c.own : C) * H * c.sum_bytes;
    }
    facts.push_back(f);
  }
  return facts;
}

}  // namespace model::q38
