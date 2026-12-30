#include "mqb/media_tower/image/patches.h"

#include <algorithm>
#include <cstring>

#include "common/bf16.h"
#include "common/parallel_for.h"

namespace mqb::media_tower::image {

Levels::Levels(const float (&mean)[3], const float (&std)[3], double rescale) {
  const float fold = float(1.0 / rescale);
  for (int c = 0; c < 3; ++c) {
    mean_[c] = mean[c] * fold;
    std_[c] = std[c] * fold;
    for (int v = 0; v < 256; ++v) at_[c][v] = of(c, float(v));
  }
}

uint16_t Levels::of(int channel, float v) const { return common::f32_to_bf16((v - mean_[channel]) / std_[channel]); }

Patches cut_patches(const std::vector<uint8_t>& rgb, const PatchGrid& grid, const PatchOrder& order,
                    const Levels& levels) {
  const uint32_t p = order.patch, m = order.merge, t = order.frames;
  const size_t plane = size_t(p) * p, dim = 3 * t * plane, rw = size_t(grid.w) * p;
  const size_t channel = order.frames_outside ? plane : t * plane, frame = order.frames_outside ? 3 * plane : plane;
  Patches out;
  out.grid_t = grid.t;
  out.grid_h = grid.h;
  out.grid_w = grid.w;
  out.bf16.resize(size_t(grid.h) * grid.w * dim);
  const uint32_t blocks_w = grid.w / m;
  common::parallel_for(size_t(grid.h / m) * blocks_w, 0, [&](size_t block) {
    const uint32_t bh = uint32_t(block / blocks_w), bw = uint32_t(block % blocks_w);
    size_t patch = block * m * m;
    for (uint32_t mh = 0; mh < m; ++mh)
      for (uint32_t mw = 0; mw < m; ++mw, ++patch) {
        uint16_t* dst = &out.bf16[patch * dim];
        const uint8_t* src = &rgb[3 * (size_t(bh * m + mh) * p * rw + size_t(bw * m + mw) * p)];
        for (int c = 0; c < 3; ++c)
          for (uint32_t row = 0; row < p; ++row) {
            uint16_t* first = dst + c * channel + size_t(row) * p;
            const uint8_t* from = src + 3 * size_t(row) * rw + c;
            for (uint32_t col = 0; col < p; ++col) first[col] = levels(c, from[3 * col]);
            for (uint32_t tt = 1; tt < t; ++tt) std::memcpy(first + tt * frame, first, p * sizeof(uint16_t));
          }
      }
  }, &image_threads());
  out.digest = patches_digest(out.grid_t, out.grid_h, out.grid_w, out.bf16);
  return out;
}

uint64_t resize_and_cut_bytes(uint32_t height, uint32_t width, const PatchGrid& grid, const PatchOrder& order) {
  const uint64_t in = uint64_t(height) * width, out_h = uint64_t(grid.h) * order.patch;
  const uint64_t out_w = uint64_t(grid.w) * order.patch, out = out_h * out_w;
  const uint64_t mid = out_w != width ? uint64_t(height) * out_w : 0;   // the resize's horizontal pass
  const uint64_t patches = 2 * 3 * uint64_t(order.frames) * out;        // bf16 [patches][3 * frames * patch * patch]
  // and the vertical pass's accumulator rows, the axis weights and the digest's chunk hashes: under 1 MiB
  return 3 * in + std::max(3 * (mid + out), 3 * out + patches) + (1 << 20);
}

}  // namespace mqb::media_tower::image
