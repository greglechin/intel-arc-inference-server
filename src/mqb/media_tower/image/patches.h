#pragma once
// A processor's last steps, once for every processor: the pixels normalised and cut into the patches a tower reads.
#include <cstdint>
#include <vector>

#include "mqb/media_tower/image/decode.h"

namespace mqb::media_tower::image {

// (value - mean) / std of a channel's bytes as the processors compute it: the rescale folded into mean and std in
// float32, the arithmetic on the float32 pixel, the 256 results a channel rounded to bf16 once (nearest even).
class Levels {
 public:
  Levels(const float (&mean)[3], const float (&std)[3], double rescale);
  uint16_t operator()(int channel, uint8_t v) const { return at_[channel][v]; }
  uint16_t of(int channel, float v) const;   // a value that is no byte (a processor's padding)

 private:
  float mean_[3], std_[3];
  uint16_t at_[3][256];
};

// How a tower reads a still picture's patches. `frames`: the copies of the picture a patch holds.
struct PatchOrder {
  uint32_t patch = 0, frames = 1;
  uint32_t merge = 1;           // patches in blocks of merge x merge, blocks and patches in raster order; 1: raster
  bool frames_outside = false;  // a patch is [frames][3][patch][patch]; else [3][frames][patch][patch]
};
// `rgb`: the picture resized to grid.h x grid.w patches. Throws std::bad_alloc.
Patches cut_patches(const std::vector<uint8_t>& rgb, const PatchGrid& grid, const PatchOrder& order,
                    const Levels& levels);

// The host memory a height x width picture, its resize to `grid` and the cut hold at their peak, the picture included:
// the horizontal pass's rows beside the resized picture, then the resized picture beside the patches (2 bytes a value).
uint64_t resize_and_cut_bytes(uint32_t height, uint32_t width, const PatchGrid& grid, const PatchOrder& order);

}  // namespace mqb::media_tower::image
