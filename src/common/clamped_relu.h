#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

// relu(16 tanh(x / 16)) in the steps of src/kernels/experts/clamped_relu.h: the card's bits. Without branches, so a loop
// over it becomes vector code. A file that includes this is compiled with -ffp-contract=off.
namespace common {

inline float clamped_tanh(float x) {
  const float t = x * 0.0625f, z = t * t;
  float p = std::fma(-5.70498872745e-3f, z, 2.06390887954e-2f);
  p = std::fma(p, z, -5.37397155531e-2f);
  p = std::fma(p, z, 1.33314422036e-1f);
  p = std::fma(p, z, -3.33332819422e-1f);
  const float low = std::fma(p * z, t, t) * 16.0f;
  const float d = t < 9.0f ? 2.0f * std::fmax(t, 0.0f) : 18.0f, n = std::nearbyint(d * 1.44269504f);
  float r = std::fma(n, -0.693145752f, d);
  r = std::fma(n, -1.42860677e-6f, r);
  float e = std::fma(1.98527618e-4f, r, 1.39304355e-3f);
  e = std::fma(e, r, 8.33336078e-3f);
  e = std::fma(e, r, 4.16664854e-2f);
  e = std::fma(e, r, 0.166666672f);
  e = std::fma(e, r, 0.5f);
  e = std::fma(e, r, 1.0f);
  e = std::fma(e, r, 1.0f);
  e = e * std::bit_cast<float>(uint32_t(int32_t(n) + 127) << 23);
  const float high = (1.0f - 2.0f / (e + 1.0f)) * 16.0f;
  return !(x > 0.0f) ? 0.0f : t < 0.625f ? low : t > 9.0f ? 16.0f : high;
}

}  // namespace common
