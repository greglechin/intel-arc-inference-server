#pragma once
// An image tower as its launches and its table read it: the settings' numbers (mqb/media_tower/settings.h) with what only
// the checkpoint says.
#include <cstdint>

#include "mqb/media_tower/settings.h"

namespace mqb::media_tower::image {

struct Desc {
  ImageTower tower;
  uint32_t out = 0;   // the width of a row it gives: the text model's
  static constexpr uint32_t kChannels = 3;
  uint32_t head() const { return tower.width / tower.heads; }
  uint32_t patch_dim() const { return kChannels * tower.temporal * tower.patch * tower.patch; }   // values of a patch
  uint32_t merged() const { return tower.width * tower.merge * tower.merge; }                     // of a row's patches
  uint32_t tile() const { return tower.patch * tower.merge; }                                     // pixels along a row
  bool operator==(const Desc&) const = default;
};

}  // namespace mqb::media_tower::image
