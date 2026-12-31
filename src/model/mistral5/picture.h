#pragma once
// Host-side image preprocessing for Mistral 5's vision tower, as mistral-common's ImageEncoder does it (commit
// d4343493d620df7d4e873652bc089232b44e2bee): a picture whose longer side is over the limit is scaled to it, each side
// is then taken up to whole tiles of patch x merge pixels (28), the pixels resized to that by OpenCV's INTER_AREA on
// fp32 values, x / 255 normalised with CLIP's mean and deviation, and cut into bf16 patches [3][14][14]. A tile is an
// image token; an id parts the rows of tiles. The decoder (mqb/media_tower/image/decode.h) departs from the library
// twice: a JPEG's pixels are within 3 levels of PIL's, and a 16-bit gray PNG keeps its high byte (PIL clips at 255).
//
// The patches lie in blocks of 2 x 2, a tile each, blocks and patches in raster order: the tower attends over the whole
// picture, so their order is free, and its merger reads four rows behind one another.
#include <cstdint>
#include <string>
#include <vector>

#include "mqb/media_tower/image/decode.h"

namespace model::mistral5 {

namespace img = mqb::media_tower::image;

struct ProcessorConfig {
  uint32_t patch = 14, merge = 2;
  uint32_t most_side = 1540;   // pixels of the longer side
  uint32_t tile() const { return patch * merge; }
};

// params.json's vision_encoder: patch_size, spatial_merge_size and max_image_size. Throws std::runtime_error naming a field
// that is missing or no size.
ProcessorConfig processor_config(const std::string& snapshot_dir);
// The longest side, in whole tiles, whose square is within `pixels` (0: none asked), the processor's own at most. Throws
// std::runtime_error naming --vision-max-pixels where that is less than one tile.
uint32_t most_side(uint64_t pixels, const ProcessorConfig& cfg);

// The patches of a height x width picture whose sides may have `side` pixels. Never more than (side / tile)^2 tiles.
img::PatchGrid patch_grid(uint32_t height, uint32_t width, const ProcessorConfig& cfg, uint32_t side);

// cv2.resize(rgb as fp32, INTER_AREA): fp32 [out_h][out_w][3]. Where both sides shrink a pixel is the mean of the area it
// covers; where one grows, a blend of two neighbours a side, weighted by the area.
std::vector<float> resize_area(const img::Image& image, uint32_t out_h, uint32_t out_w);

img::Patches preprocess(const img::Image& image, const ProcessorConfig& cfg, uint32_t side);
// The host memory preprocess() holds at its peak, the picture included.
uint64_t preprocess_bytes(uint32_t height, uint32_t width, const img::PatchGrid& grid, const ProcessorConfig& cfg);

}  // namespace model::mistral5
