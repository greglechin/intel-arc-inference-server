#pragma once
// The two models of this family, as the registry holds them.
#include "model/model_family.h"

namespace model::qwen4 {

const ModelFamily& qwen4();        // Qwen4-35B-A3B, on one card or two
const ModelFamily& flash_next();   // Qwen3.8-Flash-Next, on two cards

}  // namespace model::qwen4
