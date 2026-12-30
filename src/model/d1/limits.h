#pragma once
// What d1's plug-in takes of its settings (model/limits.h): one card, one chunk a call, whole runs side by side in it.
#include "model/d1/audio.h"
#include "model/d1/card.h"
#include "model/limits.h"
#include "mqb/mnemosyne/kv_form.h"

namespace model::d1 {

inline constexpr Limits kLimits = limits_of({.most_cards = 1, .rows = kRunRows, .towers = {.audio = kBuiltSound}});

}  // namespace model::d1
