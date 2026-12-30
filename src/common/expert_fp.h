#pragma once

#include <cmath>
#include <cstdint>

#include "common/bf16.h"

namespace common {

// Codes with a scale for a block of a row's inputs. NVFP4: E2M1, an E4M3 scale for 16 and an fp32 one for the matrix.
// MXFP8: E4M3, MXFP4: E2M1, each with a power of two for 32, its exponent as fp32 has it (E8M0).
enum class ExpertFpFormat { Nvfp4 = 1, Mxfp8 = 2, Mxfp4 = 3 };

inline float e2m1_to_f32(uint8_t code) {
  return f16_to_f32(uint16_t(((code & 8u) << 12) | ((code & 7u) << 9))) * 0x1p14f;
}

// The loader rejects the two E4M3 NaN encodings.
inline float e4m3_to_f32(uint8_t code) {
  return f16_to_f32(uint16_t(((code & 128u) << 8) | ((code & 127u) << 7))) * 0x1p8f;
}

// The E4M3 code nearest to x, ties to the even one; |x| past 448, the largest, is 448.
inline uint8_t f32_to_e4m3(float x) {
  const uint8_t sign = std::signbit(x) ? 128 : 0;
  const float a = std::fmin(std::fabs(x), 448.0f);
  if (a < 0x1p-6f) return uint8_t(sign | int(std::nearbyint(a * 0x1p9f)));
  const int e = std::ilogb(a);
  return uint8_t(sign | (((e + 7) << 3) + int(std::nearbyint(std::ldexp(a, 3 - e))) - 8));   // 16 eighths: the next exponent
}

inline float expert_fp_block_f32(ExpertFpFormat format, uint8_t code, uint8_t scale) {
  if (format == ExpertFpFormat::Nvfp4) return e2m1_to_f32(code) * e4m3_to_f32(scale);
  return std::ldexp(format == ExpertFpFormat::Mxfp4 ? e2m1_to_f32(code) : e4m3_to_f32(code), int(scale) - 127);
}

inline unsigned expert_fp_code_bits(ExpertFpFormat format) {
  return format == ExpertFpFormat::Mxfp8 ? 8 : 4;
}

inline unsigned expert_fp_group(ExpertFpFormat format) {
  return format == ExpertFpFormat::Nvfp4 ? 16 : 32;
}

inline unsigned expert_fp_tile_words(ExpertFpFormat format) {
  return 32 * expert_fp_code_bits(format) + (64 / expert_fp_group(format)) * 4;
}

}  // namespace common
