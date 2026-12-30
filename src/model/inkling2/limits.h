#pragma once
// What Inkling 2 Mini's plug-in takes of its settings (model/limits.h).
#include <array>

#include "model/inkling2/tower.h"
#include "model/inkling2/share.h"
#include "model/limits.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::inkling2 {

inline constexpr std::array kDrafters{mqb::speculation::kDFlash2, mqb::speculation::kDSpark};

inline constexpr Limits kLimits = limits_of({
    .rows = kPromptRowsMost,
    .joined = true,
    .trees = true,   // lists_of has them where the build holds their kernels (trees_built)
    .sums_l0 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .sums_l0_int8 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .splits = true,
    .back = kHistory,   // the convolutions' reach
    .last = kHistory,   // the rows the next call starts from
    .drafters = kDrafters,
    .towers = {.image = kBuilt},
});

}  // namespace model::inkling2
