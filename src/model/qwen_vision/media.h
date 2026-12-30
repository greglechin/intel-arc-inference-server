#pragma once
// The side of pictures (mqb/media_tower/units.h) Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B share: the image processor's
// sizes and patches (picture.h) and the vision tower (tower.h). A picture is resized into the bounds, a small one scaled
// up; its rows take the places of its grid (M-RoPE) in the prompt.
#include <memory>

#include "mqb/media_tower/settings.h"
#include "mqb/media_tower/units.h"

namespace model::qwen_vision {

// `tower`: the model's settings of it. Null: another kind of file, or a checkpoint without this tower.
std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower);

}  // namespace model::qwen_vision
