#pragma once
// Mistral 5's side of pictures (mqb/media_tower/units.h): its processor's sizes and patches (picture.h) and its vision tower
// (tower.h). The chat format writes one [IMG] a picture; an [IMG_BREAK] parts the rows of its grid and an [IMG_END] stands
// behind the last.
#include <memory>

#include "mqb/media_tower/settings.h"
#include "mqb/media_tower/units.h"

namespace model::mistral5 {

// `tower`: the model's settings of it. Null: another kind of file, or a checkpoint without this tower.
std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower);

}  // namespace model::mistral5
