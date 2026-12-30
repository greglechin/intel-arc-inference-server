#include "model/muse15/picture.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "mqb/media_tower/image/patches.h"
#include "mqb/media_tower/image/processor_file.h"
#include "mqb/media_tower/image/resize.h"
#include "mqb/media_tower/image/units.h"

namespace model::muse {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument(what); }

img::PatchOrder order(const MuseProcessorConfig& cfg) {
  return {.patch = cfg.patch_size, .frames = cfg.temporal_patch_size, .frames_outside = true};
}

}  // namespace

MuseProcessorConfig muse_processor_config(const std::string& snapshot_dir) {
  const img::ProcessorFile f(snapshot_dir, "processor_config.json", "image_processor");
  f.type({"MuseGlimmerImageProcessor"});
  f.steps({"do_resize", "do_rescale", "do_normalize"});
  MuseProcessorConfig cfg;
  cfg.patch_size = f.count("patch_size");
  cfg.merge_size = f.count("merge_size");
  cfg.temporal_patch_size = f.count("temporal_patch_size");
  cfg.max_image_tokens = f.count("max_image_tokens");
  cfg.rescale_factor = float(f.rescale());
  f.mean_std(cfg.mean, cfg.std);
  return cfg;
}

std::pair<uint32_t, uint32_t> muse_smart_resize(uint32_t height, uint32_t width, uint32_t tile, uint32_t max_tokens) {
  if (height == 0 || width == 0) refuse("image has no pixels");
  if (tile == 0 || max_tokens == 0) refuse("invalid resize parameters");
  double ideal_h = double(height) / double(tile);
  double ideal_w = double(width) / double(tile);
  const double ratio = ideal_w / ideal_h;
  if (ideal_h * ideal_w > double(max_tokens)) {
    ideal_h = std::pow(double(max_tokens) / ratio, 0.5);   // Python's `** 0.5`
    ideal_w = ideal_h * ratio;
  }
  const uint64_t hs[2] = {uint64_t(std::floor(ideal_h)), uint64_t(std::ceil(ideal_h))};
  const uint64_t ws[2] = {uint64_t(std::floor(ideal_w)), uint64_t(std::ceil(ideal_w))};
  // The processor takes min() over list(set(product(hs, ws))): of the grids that keep the aspect ratio equally well
  // (every square between two tile counts), the first in the set's iteration order. That order is CPython's: the
  // 8-entry table of a set of up to four keys, each key at its tuple hash's low 3 bits or the next entry of that
  // hash's probe sequence, read from entry 0.
  std::pair<uint64_t, uint64_t> table[8];
  bool used[8] = {};
  for (const uint64_t h : hs)
    for (const uint64_t w : ws) {
      // the hash of the tuple (h, w): xxHash's rounds over the two ints, which hash to themselves
      uint64_t acc = 2870177450012600261ull;
      for (const uint64_t lane : {h, w}) {
        acc += lane * 14029467366897019727ull;
        acc = (acc << 31) | (acc >> 33);
        acc *= 11400714785074694791ull;
      }
      acc += 2ull ^ (2870177450012600261ull ^ 3527539ull);
      uint64_t perturb = acc, i = acc & 7;
      while (used[i] && table[i] != std::pair{h, w}) {
        perturb >>= 5;
        i = (i * 5 + 1 + perturb) & 7;
      }
      table[i] = {h, w};
      used[i] = true;
    }
  const double target_ar = double(height) / double(width);
  std::pair<uint64_t, uint64_t> best{0, 0};
  double best_err = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 8; ++i) {
    const auto [h, w] = table[i];
    if (!used[i] || h < 1 || w < 1 || h * w > max_tokens) continue;
    const double err = std::abs(double(h) / double(w) - target_ar);
    if (err < best_err) {
      best_err = err;
      best = {h, w};
    }
  }
  if (best.first == 0)   // no grid of the four is within the cap: the nearest one, as the processor takes it
    best = {uint64_t(std::max(1.0, std::nearbyint(ideal_h))), uint64_t(std::max(1.0, std::nearbyint(ideal_w)))};
  if (best.first * tile > 0xffffffffull || best.second * tile > 0xffffffffull) refuse("image is too large to resize");
  return {uint32_t(best.first * tile), uint32_t(best.second * tile)};
}

img::PatchGrid muse_patch_grid(uint32_t height, uint32_t width, const MuseProcessorConfig& cfg, uint32_t max_tokens) {
  const uint32_t cap = std::min(cfg.max_image_tokens, max_tokens);
  const auto [rh, rw] = muse_smart_resize(height, width, cfg.tile(), cap);
  // A picture so long and thin that it has no grid within the cap: the processor's nearest grid then holds more
  // tokens than the tower is sized for.
  const uint64_t rows = rh / cfg.tile(), cols = rw / cfg.tile();
  img::tiles_within(height, width, uint32_t(rows), uint32_t(cols), cfg.tile(), cap, "an image less long and thin");
  return {1, rh / cfg.patch_size, rw / cfg.patch_size};
}

img::Patches preprocess_muse(const img::Image& image, const MuseProcessorConfig& cfg, uint32_t max_tokens) {
  const img::PatchGrid grid = muse_patch_grid(image.height, image.width, cfg, max_tokens);
  return img::cut_patches(img::resize_u8(image, grid.h * cfg.patch_size, grid.w * cfg.patch_size, img::Filter::Lanczos3), grid,
                     order(cfg), img::Levels(cfg.mean, cfg.std, cfg.rescale_factor));
}

uint64_t muse_preprocess_bytes(uint32_t height, uint32_t width, const img::PatchGrid& grid, const MuseProcessorConfig& cfg) {
  return img::resize_and_cut_bytes(height, width, grid, order(cfg));
}

}  // namespace model::muse
