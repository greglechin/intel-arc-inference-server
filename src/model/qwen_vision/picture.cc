#include "model/qwen_vision/picture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "server/sha256.h"
#include "mqb/media_tower/image/processor_file.h"
#include "mqb/media_tower/image/resize.h"

namespace model::qwen_vision {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument(what); }

img::PatchOrder order(const ProcessorConfig& cfg) {
  return {.patch = cfg.patch, .frames = cfg.temporal_patch, .merge = cfg.merge};
}

void identity_u32(std::string& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(char((v >> (8 * i)) & 0xff));
}

void identity_float(std::string& out, float v) {
  static_assert(sizeof(float) == sizeof(uint32_t));
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  identity_u32(out, bits);
}

}  // namespace

ProcessorConfig processor_config(const std::string& snapshot_dir) {
  const img::ProcessorFile f(snapshot_dir, "preprocessor_config.json");
  f.type({"Qwen2VLImageProcessorFast", "Qwen2VLImageProcessor"});
  f.steps({"do_resize", "do_rescale", "do_normalize", "do_convert_rgb"});
  f.resample(3, "bicubic");
  f.rescale_255();
  ProcessorConfig cfg;
  cfg.min_pixels = f.count("shortest_edge", "size");
  cfg.max_pixels = f.count("longest_edge", "size");
  cfg.patch = f.count("patch_size");
  cfg.temporal_patch = f.count("temporal_patch_size");
  cfg.merge = f.count("merge_size");
  f.mean_std(cfg.mean, cfg.std);
  return cfg;
}

ProcessorConfig processor_config(const std::string& snapshot_dir, uint32_t max_pixels, uint32_t min_pixels) {
  ProcessorConfig c = processor_config(snapshot_dir);
  const uint32_t token = c.patch * c.merge * c.patch * c.merge;
  if (min_pixels != 0) {
    if (min_pixels < token)
      throw std::runtime_error("--vision-min-pixels " + std::to_string(min_pixels) + " is below one image token's " +
                               std::to_string(token) + " pixels; give at least that");
    c.min_pixels = min_pixels;
  }
  if (max_pixels != 0) c.max_pixels = std::min(c.max_pixels, max_pixels);
  if (c.max_pixels < c.min_pixels) {
    if (min_pixels != 0)
      throw std::runtime_error("--vision-min-pixels " + std::to_string(min_pixels) + " is above the largest image, " +
                               std::to_string(c.max_pixels) + " pixels; lower it or raise --vision-max-pixels");
    throw std::runtime_error("--vision-max-pixels " + std::to_string(max_pixels) + " is below the image " +
                             "processor's smallest image, " + std::to_string(c.min_pixels) +
                             " pixels; give at least that");
  }
  return c;
}

std::string processor_identity(const ProcessorConfig& c) {
  std::string bytes = "qwen2vl-processor-v1";
  identity_u32(bytes, c.min_pixels);
  identity_u32(bytes, c.max_pixels);
  identity_u32(bytes, c.patch);
  identity_u32(bytes, c.temporal_patch);
  identity_u32(bytes, c.merge);
  for (float v : c.mean) identity_float(bytes, v);
  for (float v : c.std) identity_float(bytes, v);
  return server::sha256_hex(bytes.data(), bytes.size());
}

void check_tower_processor_compatibility(uint32_t tower_patch, uint32_t tower_temporal, uint32_t tower_merge,
                                         const ProcessorConfig& c) {
  if (tower_patch == c.patch && tower_temporal == c.temporal_patch && tower_merge == c.merge) return;
  throw std::invalid_argument("vision tower and image processor disagree on patch/temporal patch/merge: tower " +
                              std::to_string(tower_patch) + "/" + std::to_string(tower_temporal) + "/" +
                              std::to_string(tower_merge) + ", processor " + std::to_string(c.patch) + "/" +
                              std::to_string(c.temporal_patch) + "/" + std::to_string(c.merge));
}

std::pair<uint32_t, uint32_t> smart_resize(uint32_t height, uint32_t width, uint32_t factor, uint32_t min_pixels,
                                           uint32_t max_pixels) {
  if (height == 0 || width == 0) refuse("image has no pixels");
  const double ratio = double(std::max(height, width)) / double(std::min(height, width));
  if (ratio > 200) refuse("absolute aspect ratio must be smaller than 200, got " + std::to_string(ratio));
  // Python's round() rounds halves to even, as nearbyint does in the default rounding mode.
  const double f = factor;
  uint64_t h_bar = uint64_t(std::nearbyint(height / f)) * factor;
  uint64_t w_bar = uint64_t(std::nearbyint(width / f)) * factor;
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(double(uint64_t(height) * width) / max_pixels);
    h_bar = std::max<uint64_t>(factor, uint64_t(std::floor(height / beta / f)) * factor);
    w_bar = std::max<uint64_t>(factor, uint64_t(std::floor(width / beta / f)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / double(uint64_t(height) * width));
    h_bar = uint64_t(std::ceil(height * beta / f)) * factor;
    w_bar = uint64_t(std::ceil(width * beta / f)) * factor;
  }
  if (h_bar > UINT32_MAX || w_bar > UINT32_MAX) refuse("resized image is too large");
  return {uint32_t(h_bar), uint32_t(w_bar)};
}

img::PatchGrid patch_grid(uint32_t height, uint32_t width, const ProcessorConfig& cfg) {
  const auto [h, w] = smart_resize(height, width, cfg.patch * cfg.merge, cfg.min_pixels, cfg.max_pixels);
  return {1, h / cfg.patch, w / cfg.patch};
}

img::Patches preprocess(const img::Image& image, const ProcessorConfig& cfg) {
  const img::PatchGrid grid = patch_grid(image.height, image.width, cfg);
  return img::cut_patches(img::resize_u8(image, grid.h * cfg.patch, grid.w * cfg.patch, img::Filter::Bicubic), grid, order(cfg),
                     img::Levels(cfg.mean, cfg.std, 1.0 / 255.0));
}

uint64_t preprocess_peak_bytes(uint32_t height, uint32_t width, const ProcessorConfig& cfg) {
  return img::resize_and_cut_bytes(height, width, patch_grid(height, width, cfg), order(cfg));
}

}  // namespace model::qwen_vision
