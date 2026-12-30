#pragma once
// The image processor of the Qwen family's vision tower: a request's picture -> the patches the tower reads, as
// transformers' Qwen2VLImageProcessor (torchvision backend) produces them from `load_image`'s picture, bit-exact
// (tests/mqb/media_tower/image, tools/oracle/qwen4_image_fixtures.py).
#include <cstdint>
#include <string>
#include <utility>

#include "mqb/media_tower/image/decode.h"
#include "mqb/media_tower/image/patches.h"

namespace model::qwen_vision {

namespace img = mqb::media_tower::image;

// preprocessor_config.json's numbers. min_pixels / max_pixels are size.shortest_edge / size.longest_edge.
struct ProcessorConfig {
  uint32_t min_pixels = 0, max_pixels = 0, patch = 0, temporal_patch = 0, merge = 0;
  float mean[3] = {}, std[3] = {};
};
// Reads <snapshot_dir>/preprocessor_config.json. Throws std::runtime_error naming the file or the field when the file is
// missing, names another image processor, or turns off a step the preprocess always runs (resize, rescale, normalise,
// RGB conversion, bicubic resampling).
ProcessorConfig processor_config(const std::string& snapshot_dir);
// ... at the sizes asked: the largest image lowered to `max_pixels`, the smallest set to `min_pixels` (a smaller one is
// scaled up to it, as transformers' min_pixels does), each 0 for the checkpoint's own. The scale-up rounds each side up
// to the patch grid, so an image may come out a little over max_pixels when the two are close. Throws
// std::runtime_error naming the flag (--vision-max-pixels, --vision-min-pixels) and the number that does not fit.
ProcessorConfig processor_config(const std::string& snapshot_dir, uint32_t max_pixels, uint32_t min_pixels);

// Every effective field of the configuration hashed, the pixel bounds and the exact float bit patterns included:
// different preprocessing cannot look identical in the sidecar's handshake.
std::string processor_identity(const ProcessorConfig& cfg);

// The tower's patch geometry and the image processor's geometry must describe the same tensors. This is checked
// before the tower is constructed, in both the in-process and daemon paths, so a snapshot with mismatched config and
// preprocessor files is refused instead of producing a different grid.
void check_tower_processor_compatibility(uint32_t tower_patch, uint32_t tower_temporal, uint32_t tower_merge,
                                         const ProcessorConfig& cfg);

// transformers' smart_resize (factor = patch * merge): {height, width}. Throws std::invalid_argument on an aspect ratio
// over 200, as it does.
std::pair<uint32_t, uint32_t> smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint32_t min_pixels,
                                           uint32_t max_pixels);

// The patch grid preprocess cuts a height x width picture into: smart_resize at factor patch * merge, in patches.
// Throws as smart_resize does.
img::PatchGrid patch_grid(uint32_t height, uint32_t width, const ProcessorConfig& cfg);

// Resizes with torch's uint8 antialiased bicubic to patch_grid's size, normalises and cuts patches: bf16 [grid_t *
// grid_h * grid_w][3 * temporal_patch * patch * patch] in the processor's flatten order (merge-block row, merge-block
// column, row in block, column in block; inside a patch channel, temporal copy, row, column). Throws
// std::invalid_argument on an aspect ratio over 200, and std::bad_alloc when the host memory the resize or the patches
// need cannot be allocated.
img::Patches preprocess(const img::Image& image, const ProcessorConfig& cfg);
// The host memory preprocess holds at its peak for a height x width picture, the picture included.
uint64_t preprocess_peak_bytes(uint32_t height, uint32_t width, const ProcessorConfig& cfg);

}  // namespace model::qwen_vision
