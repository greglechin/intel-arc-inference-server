#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

#include "common/bf16.h"

// E4M3 with a power-of-two scale for a block of values: src/kernels/fp8_round.h, step for step.
namespace common {

inline float fp8_act_scale(float amax) {
  const uint32_t bits = std::bit_cast<uint32_t>(amax * (1.0f / 448.0f)), man = bits & 0x7FFFFFu;
  uint32_t e = (bits >> 23) & 0xFFu;
  e = std::min(e + ((man != 0u && (e != 0u || man > 0x400000u)) ? 1u : 0u), 254u);
  return std::bit_cast<float>(e << 23);
}
inline float fp8_row_scale(float amax) {
  return std::bit_cast<float>((std::bit_cast<uint32_t>(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u);
}
inline float fp8_nearest(float x) {
  const uint32_t e = std::max((std::bit_cast<uint32_t>(x) >> 23) & 0xFFu, 121u);
  return std::nearbyint(x * std::bit_cast<float>((257u - e) << 23)) * std::bit_cast<float>((e - 3u) << 23);
}
inline float fp8_over(float x, float scale) {
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  return fp8_nearest(std::fmin(std::fmax(x * inv, -448.0f), 448.0f));
}

// `n` bf16 values rounded with one scale for each `group` of them, as the bf16 values the codes stand for.
inline void fp8_round_act(uint16_t* v, uint32_t n, uint32_t group = 32) {
  for (uint32_t g = 0; g < n; g += group) {
    float top = 0.0f;
    for (uint32_t i = g; i < g + group; ++i) top = std::fmax(top, std::fabs(bf16_to_f32(v[i])));
    const float scale = fp8_act_scale(top);
    for (uint32_t i = g; i < g + group; ++i) v[i] = f32_to_bf16(fp8_over(bf16_to_f32(v[i]), scale) * scale);
  }
}

}  // namespace common
