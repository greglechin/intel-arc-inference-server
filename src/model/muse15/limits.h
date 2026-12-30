#pragma once
// What Muse Glimmer 1.5's plug-in takes of its settings (model/limits.h).
#include <array>

#include "model/muse15/tower.h"
#include "model/limits.h"
#include "mqb/mnemosyne/kv_form.h"
#include "model/muse15/sizes.h"
#include "mqb/speculation/speculation_engine.h"
#include "mqb/prefill/gemm_l0.h"

namespace model::muse {

inline constexpr std::array kDrafters{mqb::speculation::kDFlash2};

inline constexpr Limits kLimits = limits_of({
    .rows = kPrefillChunk,
    .joined = true,
    .trees = true,
    .sums_l0_int8 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),   // int8 rows are lossy: not in the lossless pass
    .splits = true,
    .tile = mqb::prefill::kPfGemmTile,   // each card's rows are whole tiles of a launch of their own
    .drafters = kDrafters,
    .towers = {.image = kBuilt},
});

}  // namespace model::muse
