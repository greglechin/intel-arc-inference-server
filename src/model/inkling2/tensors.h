#pragma once
// Inkling 2 Mini's weights on a card, a line a tensor of the release (mqb/loader/line.h). A layer's lie in one allocation,
// the model's own in another and its drafter's (mtp.safetensors) in a third, each tensor at a multiple of 64 bytes in the
// lines' order; the lists find one by its name in the release (Share::weight).
//
// Cards that share a copy cut the visits' q, gate, k, v and relative projections by rows (the card's heads), o_proj by
// inputs (those heads' outputs) and every expert by its width; the drafter's layers the same way. Everything else is
// whole on every card, and the lists offset their pointers into the per-head tensors by the card's first head.
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

#include "model/inkling2/inkling2.h"
#include "mqb/loader/table.h"

namespace model::inkling2 {

using mqb::loader::Slot;

struct Arena {
  Slot all;
  Slot coarse;   // the model's: the head in 2 bits, for the lists that scan it before they rescore
};
struct Weights {
  Arena model;
  std::array<Arena, Inkling2Desc::layers> layers;
  Arena drafter;   // empty: not loaded
};

// The drafter's recurrent output folded into the target's head (tensors.cc): int8 [head rows][rank] as an output head's
// tiles, an fp32 scale a row, an fp32 bias a row, one behind the other. By the first tensor it is made of.
inline constexpr std::string_view kFold = "mtp:markov_head.hidden_out.weight";
inline constexpr size_t kFoldScales = size_t(Inkling2Desc::head_rows) * Inkling2Desc::markov_rank;
inline constexpr size_t kFoldBias = kFoldScales + size_t(Inkling2Desc::head_rows) * 4;

// Card `at`'s lines over `w`, which stays where it is until they are loaded.
mqb::loader::Table table_of(Weights& w, const Inkling2Desc& d, bool drafter, mqb::loader::Share at,
                            std::shared_ptr<const mqb::loader::Checkpoint> checkpoint);

}  // namespace model::inkling2
