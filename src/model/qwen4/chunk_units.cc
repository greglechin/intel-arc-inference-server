#include "model/qwen4/chunk_units.h"

#include <algorithm>
#include <array>

#include "model/qwen4/sizes.h"
#include "mqb/prefill/fp32_operands.h"

namespace model::qwen4 {

namespace {

using Part = ChunkUnit::Part;

// The scratch the chunks in flight share, as far as a First leaves rows there: the mixers' (the partials, a||b, the
// attention's queries, the indexer's rows), and the experts' (the sort's tables, the rows between the products).
constexpr uint32_t kMixerRows = 1, kExpertRows = 2;

}  // namespace

std::vector<ChunkUnit> chunk_units(const Qwen4ExpDesc& one, const ChunkShape& c) {
  using mqb::prefill::Cuts;
  const bool all = c.cuts == Cuts::All && c.overlap;
  // what the experts keep between their parts has to fit the scratch
  const bool fits = c.cuts != Cuts::None && c.overlap && pf_moe_two_parts(q4_tp_card(one, 0), c.scratch);
  // an int3 layer's launches exchange the words across the cards' cut, or a copy does
  const bool turned = fits && c.rotation && one.forms.any_int3();
  std::vector<ChunkUnit> units;
  for (uint32_t b = 0; b < 2 * one.layers; ++b) {
    const bool two = b % 2 == 0 ? all : one.forms.int3(b / 2) ? turned : all && fits;
    if (!c.split && !all && !turned) {
      units.push_back({b, Part::Whole});
      continue;
    }
    units.push_back({b, Part::Residual});
    if (two)
      units.append_range(std::array{ChunkUnit{b, Part::First}, ChunkUnit{b, Part::Rest}});
    else
      units.push_back({b, Part::Block});
  }
  return units;
}

std::vector<mqb::prefill::Unit> unit_facts(const Qwen4ExpDesc& one, const ChunkShape& c) {
  const Qwen4ExpDesc card = q4_tp_card(one, 0);
  const uint64_t C = c.rows, H = one.hidden;
  const mqb::fiber::UbersMeerFiber cut = tp_cut(one, kTpCards, c.rows);
  const uint64_t mine = c.split ? cut.own(0).count : C;   // the rows whose residuals the card computes
  const uint64_t value = tp_i8_sums(one, c.rows) ? 1 : 2;   // bytes of a value of the sums
  std::vector<mqb::prefill::Unit> facts;
  for (const ChunkUnit& u : chunk_units(one, c)) {
    const uint32_t l = u.block / 2;
    const bool mixer = u.block % 2 == 0, qsa = mixer && one.is_qsa(l), int3 = !mixer && one.forms.int3(l);
    const bool whole = u.part == Part::Whole || u.part == Part::Block;
    mqb::prefill::Unit f;
    // A block leaves its layer's state, and the experts' route rows and the n-gram layer's rings, which the next chunk's
    // residual writes over, are read by its first part. So `reads` and `leaves` count the parts of the blocks in turn.
    const uint32_t behind = 3 * u.block;
    if (u.part == Part::Residual) {
      f.leaves = behind + 1;
      f.reads = !mixer || l == one.ple_layer ? behind + 2 : 0;
    } else {
      f.leaves = u.part == Part::First ? behind + 2 : behind + 3;
      f.reads = behind + 3;
    }
    if (u.part == Part::Residual || u.part == Part::Whole) {
      f.macs += mine * one.hc_n() * (one.hc_down_rows() + 2 * one.hc_low);
      // the fold and norm and the up product's rows, and 100 us of small launches whatever the rows
      f.bytes += mine * one.hc_n() * 2 * 3 + 50'000'000;
      if (mixer && l == one.ple_layer) {   // the n-gram block's rows go through the mixers' scratch
        f.macs += mine * one.ple_e() * one.ple_kv_n();
        f.writes |= kMixerRows;
      }
      if (c.split) f.sends = mine * H * 2 + (mixer ? 0 : mine * kRouteWords * 4);
    }
    if (u.part == Part::First || whole) {
      if (mixer) {
        f.macs += C * H * (qsa ? card.qkvg_n() + card.idx_n() : card.qkvz_n());
        f.writes |= kMixerRows;
        if (u.part == Part::First && qsa && tp_split_rows(one, c.pos, c.rows)) f.sends = mine * kListPacked * 4;
      } else {
        // an int4 product runs at half a bf16 one's rate
        f.macs += one.dense() ? C * H * card.dense_inter * 2 : 2 * C * one.top_k * H * card.moe_inter * 2;
        f.writes |= kExpertRows | (int3 || one.pf_int8 ? kMixerRows : 0);
        // the words of the rotation across the cut: a copy between the parts, or through the kernels' mailbox
        if (int3) (u.part == Part::First ? f.sends : f.holds) = uint64_t(pf_routed_rows(one, c.rows)) * 64 * 4;
      }
      if (u.part == Part::First) f.keeps = mixer ? kMixerRows : kExpertRows;
    }
    if (c.ahead && !mixer && u.part != Part::Residual) f.ahead = l + 1;
    if (u.part == Part::Rest || whole) {
      if (qsa) {   // a row reads the keys it sees, as many as the selection leaves at most, at a twelfth of a product's rate
        const uint64_t keys = std::min<uint64_t>(c.pos + C, one.max_visible());
        f.macs += 12 * C * keys * card.q_n() + C * card.q_n() * H;
      } else if (mixer) {   // the recurrent block goes over its rows about ten times
        f.bytes += 10 * C * card.qkvz_n() * 2;
        f.macs += C * card.gdn_z_n() * H;
      } else if (!one.dense()) {
        f.macs += 2 * C * one.top_k * H * card.moe_inter;
      } else {
        f.macs += C * card.dense_inter * H;
      }
      f.writes |= mixer ? kMixerRows : kExpertRows;
      f.sends = (c.split ? C - mine : C) * H * value;
    }
    facts.push_back(f);
  }
  return facts;
}

}  // namespace model::qwen4
