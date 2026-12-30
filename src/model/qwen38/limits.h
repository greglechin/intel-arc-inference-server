#pragma once
// What Qwen3.8-27B's plug-in takes of its settings (model/limits.h).
#include <array>

#include "model/qwen_vision/tower.h"
#include "model/limits.h"
#include "mqb/speculation/speculation_engine.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"
#include "model/qwen38/tp_plan.h"

namespace model::q38 {

inline constexpr std::array kDrafters{mqb::speculation::kDFlash2, mqb::speculation::kDSpine, mqb::speculation::kMtp};

inline constexpr Limits kLimits = limits_of({
    .rows = PrefillScratchDims::kRowsMost,   // both passes' scratch is planned at every width up to the widest
    .lanes = kTpPrefillChunks,
    .runs = mqb::mnemosyne::kMaxPassRuns,
    .joined = false,   // a walk's ids are staged into its lanes before its first chunk (Prompt::stage_walk)
    .trees = true,
    .sums_l0 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .sums_l0_int8 = Forms<SumForm>(SumForm::Bf16, SumForm::Int8),
    .splits = true,   // the fold and the norm run a launch a row: any cut
    .drafters = kDrafters,
    .towers = {.image = qwen_vision::kBuilt},
});

}  // namespace model::q38
