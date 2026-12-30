#pragma once
// Muse Glimmer 1.5's side of pictures (mqb/media_tower/units.h): its processor's sizes and patches (picture.h) and its vision
// tower (tower.h). The chat format writes one <|patch|> a picture; its rows stand between <|image_start|> and
// <|image_end|>.
#include <memory>

#include "mqb/media_tower/settings.h"
#include "mqb/media_tower/units.h"

namespace model::muse {

// `tower`: the model's settings of it. Null: another kind of file, or a checkpoint without this tower.
std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower);

}  // namespace model::muse
