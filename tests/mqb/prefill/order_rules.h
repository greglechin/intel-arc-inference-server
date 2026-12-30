#pragma once
// What a model's facts (mqb/prefill/order.h) allow, written a second time for the tests: the chunks whose next unit may be
// recorded, step by step. An order is held to it, and any order it allows has to be one the model's launches run right
// in: allowed(seed) draws them.
#include <algorithm>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "mqb/experts/settings.h"
#include "mqb/prefill/order.h"

namespace mqb::prefill::test {

using Chunks = std::vector<std::vector<Unit>>;

class Rules {
 public:
  Rules(const Chunks& chunks, uint32_t lanes) : chunks_(chunks), lanes_(lanes), at_(chunks.size(), 0) {}
  bool ended(uint32_t c) const { return at_[c] == chunks_[c].size(); }
  bool all() const {
    for (uint32_t c = 0; c < chunks_.size(); ++c)
      if (!ended(c)) return false;
    return true;
  }
  // Why chunk `c`'s next unit may not be recorded now; empty: it may.
  std::string refused(uint32_t c) const {
    if (c >= chunks_.size() || ended(c)) return "the chunk has no further unit";
    if (at_[c] == 0 && c > 0 && at_[c - 1] == 0) return "the chunk before has not begun";
    if (at_[c] == 0 && c >= lanes_ && !ended(c - lanes_)) return "its lane is taken";
    // together with the units it keeps scratch for: nothing may stand in the way of the last of them
    const bool begins = at_[c] == 0 || chunks_[c][at_[c] - 1].keeps == 0;
    for (size_t u = at_[c]; u < chunks_[c].size(); ++u) {
      const Unit& unit = chunks_[c][u];
      if (c > 0 && !ended(c - 1) && left(c - 1) < unit.reads) return "the chunk before has not left the state it reads";
      for (uint32_t o = 0; o < chunks_.size(); ++o) {
        if (o == c) continue;
        if (o > c && !ended(o) && left(o) < freed(c, unit.ahead)) return "a chunk behind holds what it takes";
        if (at_[o] == 0 || chunks_[o][at_[o] - 1].keeps == 0) continue;
        if (chunks_[o][at_[o] - 1].keeps & unit.writes) return "it writes what another chunk keeps";
        for (size_t v = at_[o]; begins && v < chunks_[o].size(); ++v) {
          if (chunks_[o][v].writes & unit.keeps) return "it keeps what another chunk writes before it lets go";
          if (chunks_[o][v].keeps == 0) break;
        }
      }
      if (unit.keeps == 0) break;
    }
    return {};
  }
  void take(uint32_t c) { ++at_[c]; }

 private:
  // What a chunk has left once it is past the layer whose buffer its layer `ahead` of experts takes.
  uint32_t freed(uint32_t c, uint32_t ahead) const {
    uint32_t most = 0;
    if (lanes_ > 1 && ahead > experts::kAheadBuffers)
      for (const Unit& u : chunks_[c])
        if (u.ahead == ahead - experts::kAheadBuffers) most = std::max(most, u.leaves);
    return most;
  }
  uint32_t left(uint32_t c) const { return at_[c] == 0 ? 0 : chunks_[c][at_[c] - 1].leaves; }
  const Chunks& chunks_;
  uint32_t lanes_;
  std::vector<uint32_t> at_;
};

// What is wrong with an order; empty: nothing.
inline std::string problem(const Chunks& chunks, uint32_t lanes, std::span<const uint32_t> steps) {
  Rules rules(chunks, lanes);
  for (size_t i = 0; i < steps.size(); ++i) {
    if (const std::string why = rules.refused(steps[i]); !why.empty())
      return "step " + std::to_string(i) + ", chunk " + std::to_string(steps[i]) + ": " + why;
    rules.take(steps[i]);
  }
  return rules.all() ? "" : "a chunk is not recorded to its end";
}

// An order the facts allow, drawn; empty where they allow none to the end.
inline std::vector<uint32_t> allowed(const Chunks& chunks, uint32_t lanes, uint32_t seed) {
  std::mt19937 draw(seed);
  Rules rules(chunks, lanes);
  std::vector<uint32_t> steps;
  // a chunk goes on for a while, so that the others fall as far behind as they may
  uint32_t now = 0;
  while (!rules.all()) {
    std::vector<uint32_t> may;
    for (uint32_t c = 0; c < chunks.size(); ++c)
      if (rules.refused(c).empty()) may.push_back(c);
    if (may.empty()) return {};
    if (!std::ranges::contains(may, now) || draw() % 6 == 0) now = may[draw() % may.size()];
    steps.push_back(now);
    rules.take(now);
  }
  return steps;
}

}  // namespace mqb::prefill::test
