#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "model/muse15/muse15.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/prefill/prefill_chunks.h"

// Muse Glimmer 1.5's measures that more than one of its parts reads: the rings, the global layers' key blocks and
// pages, the prompt pass's rows and the bf16 weight copies. Host only.
namespace model::muse {

inline constexpr uint32_t kRing = 8192;
inline constexpr uint32_t kRingKeep = 2047;       // sliding window 2048 includes the query -> 2047 past keys kept
inline constexpr uint32_t kSlidingTgt = 34;
inline constexpr uint32_t kFullTgt = 128;         // a global row's most key blocks (attention/step_fp32.cl's TGT) ...
inline constexpr uint32_t kFullBlockMin = 128;    // ... and its shortest block, in keys (BLK_MIN)
// The groups of a global layer's launch at one and two rows, over a card's KV heads: those past a row's key blocks return at
// once, and the launch is faster with them. On two cards at 131k keys a one-row step takes 18.4 ms and a two-row one 18.8;
// with the 128 blocks' groups alone 24.0 and 20.5. From four rows on the blocks' groups alone are the fastest.
inline constexpr uint32_t kFullGroups = 1024;
inline constexpr uint32_t kPrefillChunk = 4096;
// Whether a unit's partial sums cross between the `cards` sharing the copy as int8 rows: the model's settings for the
// pass, or B70_TP_I8_SUMS (int8 rows need the build's pack and sum of the model's rows).
inline bool tp_sums_int8(uint32_t cards, bool pf_w4a8) {
  return mqb::fiber::UbersMeerFiber::sums_int8(model::kMuse15.prompt.exchange, cards, pf_w4a8);
}
// The prompt chunks in flight on `cards` cards sharing the copy, each with a lane of buffers (the settings').
inline constexpr uint32_t prefill_lanes(uint32_t cards) {
  return cards > 1 ? model::kMuse15.prompt.exchange.at(cards).lanes : 1;
}
inline constexpr uint32_t kDflashM = 16;
inline constexpr uint32_t kDflashRing = 2048;
// The layers whose outputs its drafter reads.
inline constexpr std::span<const uint32_t> kTaps = model::kMuse15.taps(model::DrafterKind::DFlash2);

// A step's mailbox for the all-reduce of 16 rows: 2 slots x 16 rows x hidden fp32, and its (hidden / 256 x 16) counters.
inline constexpr size_t tp_mail_bytes(uint32_t hidden) { return size_t(2) * kDflashM * hidden * 4; }
inline constexpr size_t tp_ctr_bytes(uint32_t hidden) { return size_t(hidden / 256) * kDflashM * 4; }

// The most rows a prompt call reads behind a snapshot point inside it, the grid point near the prompt's end.
inline constexpr uint32_t kSnapRows = mqb::prefill::kRestoreGrid + mqb::prefill::kGridMargin;

// l0-int8 without --deterministic: a chunk of at most this many rows, 4,096 positions deep or more, reads the global
// layers' keys in spans cut from its own length and depth, so its rows round as no wider chunk's do. The settings'
// value for the number of cards (prompt.cut, the int8 pass's `whole`), which the cut holds a run together by.
inline constexpr uint32_t split_rows(uint32_t tp_world) { return model::kMuse15.prompt.cut.at(tp_world).l0_int8.whole; }
// `l0` chunks of up to this many rows (the settings' prompt.direct_rows) multiply straight from the packed weights;
// longer ones unpack each weight to bf16 first, the same bits.
inline constexpr uint32_t direct_rows(uint32_t tp_world) { return model::kMuse15.prompt.direct_rows->at(tp_world).rows; }

// A prompt chunk's post-adds (the sum of the cards' partials, the post norm, the residual add, the next norm and its
// activation) are split by rows between the cards that share the copy, by the model's settings
// (UbersMeerFiber::of): the cuts on the 256-row tiles of the products that read the output, so each card's rows
// are whole tiles of a launch of their own, from a 64-byte aligned first row. A shorter chunk takes the packed-weight
// products at up to direct_rows(): every card runs its every row.
static_assert(std::ranges::all_of(std::array{false, true}, [](bool int8_pass) {
  const model::RowRange* const on = model::kMuse15.prompt.row_split.at(2).rows(int8_pass);
  return !on || on->min_rows > direct_rows(2);
}));

inline size_t max_linear_kn(const model::Muse15Desc& d, uint32_t tp_world = 1) {
  size_t m = 0;
  for (model::MuseLinearId id : d.layer_linears()) {
    const model::MuseLinear w = d.linear(id);
    m = std::max(m, size_t(w.K) * w.N / tp_world);
  }
  return m;
}

// Under --prefill-backend l0 a pool of more pages than this starts with these and grows by segments of kPoolSeg pages
// (mqb::mnemosyne::ElasticKv): until requests need them, the segments hold bf16 copies of weights for the prompt pass.
inline constexpr uint32_t kPoolBase = 256, kPoolSeg = 32;

// --prefill-backend l0 keeps bf16 copies of whole linears where a card has room (a linear without one is unpacked again
// on every chunk): in layer order, each that still fits `budget`, which nothing else wants; of the others, each that
// still fits the pool's segments, `lent` bytes back to back.
struct CopyPlace {
  enum class In : uint32_t { None, Own, Segments };
  In in = In::None;
  size_t bytes = 0, at = 0;   // at: its offset in the segments
};
inline std::vector<CopyPlace> copy_places(const model::Muse15Desc& d, size_t budget, size_t lent = 0,
                                             uint32_t tp_world = 1) {
  std::vector<CopyPlace> r;   // [layer][linear]
  size_t at = 0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    for (model::MuseLinearId id : d.layer_linears()) {
      const model::MuseLinear w = d.linear(id);
      CopyPlace c{CopyPlace::In::None, size_t(w.K) * w.N / tp_world * 2, 0};
      if (c.bytes <= budget) {
        c.in = CopyPlace::In::Own;
        budget -= c.bytes;
      } else if (c.bytes <= lent - at) {
        c.in = CopyPlace::In::Segments;
        c.at = at;
        at += c.bytes;
      }
      r.push_back(c);
    }
  }
  return r;
}

// A page's bytes on a card: kKvPage positions of the global layers' packed K, V and scales.
inline size_t page_bytes(const model::Muse15Desc& d, uint32_t tp_world = 1) {
  const size_t kv_n_loc = d.kv_n() / tp_world;
  return size_t(d.global_before(d.layers)) * mqb::mnemosyne::kKvPage * (kv_n_loc + kv_n_loc / d.kv_group * 8);
}

}  // namespace model::muse
