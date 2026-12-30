#pragma once
// Inkling 2 Mini's side of pictures (mqb/media_tower/units.h): its processor's tiles (picture.h) and its vision tower (tower.h).
// A picture keeps its own size: every tile of 40 x 40 pixels is one row of the prompt, and a picture of more tiles than
// the limit is refused, not resized, as the processor does not resize either.
#include <memory>

#include "mqb/media_tower/settings.h"
#include "mqb/media_tower/units.h"

namespace model::inkling2 {

// `tower`: the model's settings of it. Null: another kind of file, or a checkpoint without this tower.
std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower);

}  // namespace model::inkling2
