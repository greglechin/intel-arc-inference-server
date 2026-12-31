#include "model/mistral5/picture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "common/bf16.h"
#include "common/parallel_for.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/units.h"

namespace model::mistral5 {
namespace {

// What an output value of one axis is made of: inputs [first, first + weights) by their weights.
struct Taps {
  uint32_t first = 0;
  std::vector<float> weight;
};

// computeResizeAreaTab of OpenCV (modules/imgproc/src/resize.cpp, Apache-2.0), step for step: the part of each input an
// output covers. An overlap under a thousandth is none.
std::vector<Taps> covered(uint32_t in, uint32_t out) {
  const double scale = 1.0 / (double(out) / in);
  std::vector<Taps> taps(out);
  for (uint32_t i = 0; i < out; ++i) {
    const double from = i * scale, to = from + scale, width = std::min(scale, in - from);
    const int last = std::min(int(std::floor(to)), int(in) - 1), whole = std::min(int(std::ceil(from)), last);
    Taps& t = taps[i];
    t.first = uint32_t(whole);
    t.weight.reserve(size_t(last - whole) + 2);
    if (whole - from > 1e-3) {
      t.first = uint32_t(whole - 1);
      t.weight.push_back(float((whole - from) / width));
    }
    for (int s = whole; s < last; ++s) t.weight.push_back(float(1.0 / width));
    if (to - last > 1e-3) t.weight.push_back(float(std::min(std::min(to - last, 1.0), width) / width));
  }
  return taps;
}

// The linear weights of the area mode of OpenCV's resize() where a side grows (modules/imgproc/src/resize.cpp,
// Apache-2.0), step for step.
std::vector<Taps> blended(uint32_t in, uint32_t out) {
  const double grow = double(out) / in, scale = 1.0 / grow;
  std::vector<Taps> taps(out);
  for (uint32_t i = 0; i < out; ++i) {
    int s = int(std::floor(i * scale));
    float f = float((i + 1) - (s + 1) * grow);
    f = f <= 0 ? 0.0f : f - std::floor(f);
    if (s >= int(in) - 1) s = int(in) - 1, f = 0.0f;
    taps[i] = {uint32_t(s), f == 0.0f ? std::vector<float>{1.0f} : std::vector<float>{1.0f - f, f}};
  }
  return taps;
}

// numpy's fp32 steps: x / 255, less the mean, by the deviation.
constexpr std::array kMean{0.48145466f, 0.4578275f, 0.40821073f}, kDeviation{0.26862954f, 0.26130258f, 0.27577711f};
uint16_t level(float v, uint32_t channel) { return common::f32_to_bf16((v / 255.0f - kMean[channel]) / kDeviation[channel]); }

}  // namespace

ProcessorConfig processor_config(const std::string& snapshot_dir) {
  const auto v = mqb::media_tower::Config::of(snapshot_dir, "vision_encoder");
  const auto size = [&](const char* key) {
    if (v.find(key) == nullptr) v.refuse(key, "is missing");
    return v.width(key, 0);
  };
  const ProcessorConfig cfg{.patch = size("patch_size"), .merge = size("spatial_merge_size"), .most_side = size("max_image_size")};
  if (cfg.most_side % cfg.tile() != 0) v.refuse("max_image_size", "is not whole image tokens of " + std::to_string(cfg.tile()) + " pixels");
  return cfg;
}

uint32_t most_side(uint64_t pixels, const ProcessorConfig& cfg) {
  if (pixels == 0) return cfg.most_side;
  (void)img::most_tiles(pixels, cfg.tile());
  uint32_t tiles = 1;
  while (tiles < cfg.most_side / cfg.tile() && uint64_t(tiles + 1) * (tiles + 1) * cfg.tile() * cfg.tile() <= pixels) ++tiles;
  return tiles * cfg.tile();
}

img::PatchGrid patch_grid(uint32_t height, uint32_t width, const ProcessorConfig& cfg, uint32_t side) {
  if (height == 0 || width == 0) throw std::invalid_argument("image has no pixels");
  const double ratio = std::max(height / double(side), width / double(side));
  const auto patches = [&](uint32_t n) {
    // Python's round: half to even
    if (ratio > 1) n = std::max(uint32_t(std::nearbyint(n / ratio)), 1u);
    return ((n - 1) / cfg.tile() + 1) * cfg.merge;
  };
  return {1, patches(height), patches(width)};
}

std::vector<float> resize_area(const img::Image& image, uint32_t out_h, uint32_t out_w) {
  const size_t row = size_t(out_w) * 3;
  std::vector<float> out(out_h * row);
  if (out_h == image.height && out_w == image.width) {
    std::ranges::copy(image.rgb, out.begin());
    return out;
  }
  const bool shrinks = out_h <= image.height && out_w <= image.width;
  const std::vector<Taps> xs = (shrinks ? covered : blended)(image.width, out_w);
  const std::vector<Taps> ys = (shrinks ? covered : blended)(image.height, out_h);
  // whole pixels an output, as OpenCV finds it: it sums them, whole numbers, and scales once
  const auto factor = [](uint32_t in, uint32_t out) {
    const double scale = 1.0 / (double(out) / in);
    return std::abs(scale - std::nearbyint(scale)) < std::numeric_limits<double>::epsilon();
  };
  const bool whole = shrinks && factor(image.height, out_h) && factor(image.width, out_w);
  const float mean = float(1.0 / (double(image.height / out_h) * (image.width / out_w)));
  common::parallel_for(out_h, 0, [&](size_t y) {
    float* const to = &out[y * row];
    std::vector<float> line(row);
    for (size_t k = 0; k < ys[y].weight.size(); ++k) {
      const uint8_t* const from = &image.rgb[(size_t(ys[y].first) + k) * image.width * 3];
      const float beta = whole ? 1.0f : ys[y].weight[k];
      for (uint32_t x = 0; x < out_w; ++x) {
        const Taps& t = xs[x];
        for (uint32_t c = 0; c < 3; ++c) {
          float v = 0.0f;
          for (size_t i = 0; i < t.weight.size(); ++i) v += float(from[(t.first + i) * 3 + c]) * (whole ? 1.0f : t.weight[i]);
          line[x * 3 + c] = v;
        }
      }
      for (size_t i = 0; i < row; ++i) to[i] += beta * line[i];
    }
    if (whole)
      for (size_t i = 0; i < row; ++i) to[i] *= mean;
  }, &img::image_threads());
  return out;
}

img::Patches preprocess(const img::Image& image, const ProcessorConfig& cfg, uint32_t side) {
  const img::PatchGrid grid = patch_grid(image.height, image.width, cfg, side);
  const uint32_t p = cfg.patch, m = cfg.merge, wide = grid.w * p;
  const std::vector<float> rgb = resize_area(image, grid.h * p, wide);
  img::Patches out;
  out.grid_t = 1, out.grid_h = grid.h, out.grid_w = grid.w;
  out.bf16.resize(rgb.size());
  common::parallel_for(grid.h / m, 0, [&](size_t tiles) {
    uint16_t* to = &out.bf16[tiles * m * grid.w * p * p * 3];
    for (uint32_t tile = 0; tile < grid.w / m; ++tile)
      for (uint32_t k = 0; k < m * m; ++k) {
        const float* const from = &rgb[((tiles * m + k / m) * p * wide + (tile * m + k % m) * p) * 3];
        for (uint32_t c = 0; c < 3; ++c)
          for (uint32_t y = 0; y < p; ++y)
            for (uint32_t x = 0; x < p; ++x) *to++ = level(from[(size_t(y) * wide + x) * 3 + c], c);
      }
  }, &img::image_threads());
  out.digest = img::patches_digest(1, grid.h, grid.w, out.bf16);
  return out;
}

uint64_t preprocess_bytes(uint32_t height, uint32_t width, const img::PatchGrid& grid, const ProcessorConfig& cfg) {
  const uint64_t values = uint64_t(grid.h) * grid.w * cfg.patch * cfg.patch * 3;
  // The picture, the resized one in fp32 and the patches in bf16. Where both sides shrink, an axis has an fp32 weight
  // an input and up to two more an output: 14.3 MB on the longest side there is, the 3,571,428 pixels of a picture one
  // tile high at the decoder's limit (max_decoded_pixels). The rest, the outputs' vectors and each thread's row, is
  // under 1 MiB on resized sides of up to 1,540 pixels.
  return 3 * uint64_t(height) * width + 6 * values + 4 * (uint64_t(height) + width) + (1 << 20);
}

}  // namespace model::mistral5
