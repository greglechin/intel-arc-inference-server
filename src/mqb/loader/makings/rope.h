#pragma once
// A model's rotary table: fp32 [rows][2][dims / 2], cos at [p][0][i], sin at [p][1][i], for the positions `first` .. first + rows - 1,
// the angles as its reference computes them.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "common/bf16.h"
#include "common/parallel_for.h"

namespace mqb::loader {

enum class Angles : uint8_t {
  F32,       // 1 / powf(theta, 2i / dims) times the position, both fp32
  F32Bf16,   // the same, cos and sin rounded to bf16
  F64,       // in double throughout
};
inline size_t rope_bytes(uint32_t rows, uint32_t dims) { return size_t(rows) * dims * 4; }

inline void rope_table(std::span<std::byte> to, uint32_t dims, double theta, Angles angles, uint32_t first = 0) {
  const uint32_t half = dims / 2, rows = uint32_t(to.size() / (size_t(dims) * 4));
  auto* const t = reinterpret_cast<float*>(to.data());
  std::vector<double> step(half);
  for (uint32_t i = 0; i < half; ++i)
    step[i] = angles == Angles::F64 ? std::pow(theta, -2.0 * double(i) / double(dims))
                                    : double(1.0f / std::pow(float(theta), float(2 * i) / float(dims)));
  constexpr uint32_t kBlock = 4096;   // positions a thread takes at a time
  common::parallel_for((rows + kBlock - 1) / kBlock, 0, [&](size_t b) {
    for (uint32_t p = uint32_t(b) * kBlock; p < std::min(rows, uint32_t(b + 1) * kBlock); ++p)
      for (uint32_t i = 0; i < half; ++i) {
        const double a = angles == Angles::F64 ? double(first + p) * step[i] : double(float(first + p) * float(step[i]));
        float c = float(std::cos(a)), s = float(std::sin(a));
        if (angles == Angles::F32Bf16) c = common::bf16_to_f32(common::f32_to_bf16(c)), s = common::bf16_to_f32(common::f32_to_bf16(s));
        t[size_t(p) * dims + i] = c;
        t[size_t(p) * dims + half + i] = s;
      }
  });
}

}  // namespace mqb::loader
