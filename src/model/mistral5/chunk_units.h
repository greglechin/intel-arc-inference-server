#pragma once
// The units of a prompt chunk (model/mistral5/prompt.h) and what is true of them (mqb/prefill/order.h). A card computes
// every row in each, which takes longer than what it sends takes to cross, so none names a place to cut.
#include <cstdint>
#include <vector>

#include "model/mistral5/mistral5.h"
#include "mqb/prefill/order.h"

namespace model::mistral5 {

struct ChunkUnit {
  enum class Kind : uint8_t { Mixer, Experts, Feed, End };
  Kind kind = Kind::Mixer;
  uint32_t block = 0;
  uint32_t update = 0;   // the updates that crossed before this unit's
};
inline std::vector<ChunkUnit> chunk_units(const Mistral5Desc& d) {
  using Kind = ChunkUnit::Kind;
  std::vector<ChunkUnit> u;
  uint32_t updates = 0;
  for (uint32_t b = 0; b < d.blocks.size(); ++b) {
    u.push_back({Kind::Mixer, b, updates++});
    if (d.blocks[b].feed == Feed::Experts) u.push_back({Kind::Experts, b, updates});
    if (d.blocks[b].feed != Feed::None) u.push_back({Kind::Feed, b, updates++});
  }
  u.push_back({Kind::End, uint32_t(d.blocks.size()), updates});
  return u;
}

struct ChunkShape {
  uint64_t rows = 0, cards = 1;
  bool ahead = false;   // experts lie in host memory and are copied to the card ahead
};
inline std::vector<mqb::prefill::Unit> unit_facts(const Mistral5Desc& d, const std::vector<ChunkUnit>& units, const ChunkShape& c) {
  using Kind = ChunkUnit::Kind;
  const uint64_t C = c.rows, H = d.hidden;
  std::vector<mqb::prefill::Unit> facts = mqb::prefill::units_alike(uint32_t(units.size()), {});
  uint32_t layers = 0;   // of experts
  for (uint32_t u = 0; u < units.size(); ++u) {
    mqb::prefill::Unit& f = facts[u];
    if (units[u].kind == Kind::End) continue;
    const Block& b = d.blocks[units[u].block];
    if (units[u].kind == Kind::Mixer) {   // the recurrent block goes over its rows about ten times
      const bool delta = b.mixer == Mixer::Delta;
      f.macs = C * H * (delta ? d.delta.conv_n() + d.delta.gate_n() : 3 * d.q_n()) / c.cards;
      f.bytes = C * H * 2 * d.streams * 4 + (delta ? 10 * C * d.delta.conv_n() * 2 / c.cards : 0);
      f.sends = C * H * 2;
    } else if (units[u].kind == Kind::Experts) {   // 4-bit products run at half a bf16 one's rate
      f.macs = 4 * C * d.experts.top * d.experts.hidden * d.experts.inter / c.cards;
      f.sends = C * d.experts.hidden * 2;
      if (c.ahead) f.ahead = ++layers;
    } else {
      f.macs = 2 * C * H * (b.feed == Feed::Experts ? d.experts.shared_inter : d.dense_inter) / c.cards;
      f.bytes = C * H * 2 * d.streams * 2;
      f.sends = C * H * 2;
    }
  }
  return facts;
}

}  // namespace model::mistral5
