// fp8_round.h - E4M3 with a power-of-two scale for a block of values, as models trained in FP8 round their activations and
// cache rows. A scale is kept as its exponent byte (E8M0: 2^(byte - 127); 0: the block is zero).
#ifndef B70_FP8_ROUND_H
#define B70_FP8_ROUND_H

// The power of two at or above amax x fp32(1 / 448): any mantissa rounds up, a denormal one above half only.
inline float fp8_act_scale(float amax) {
  const uint bits = as_uint(amax * (1.0f / 448.0f)), man = bits & 0x7FFFFFu;
  uint e = (bits >> 23) & 0xFFu;
  e = min(e + ((man != 0u && (e != 0u || man > 0x400000u)) ? 1u : 0u), 254u);
  return as_float(e << 23);
}
// The power of two at or above amax / 448.
inline float fp8_row_scale(float amax) { return as_float((as_uint(amax / 448.0f) + 0x7FFFFFu) & 0x7F800000u); }

// |x| <= 448 to the nearest E4M3 value, ties to even.
inline float fp8_nearest(float x) {
  const uint e = max((as_uint(x) >> 23) & 0xFFu, 121u);   // 2^-6 and up: x over its quantum 2^(e - 130) is exact
  return rint(x * as_float((257u - e) << 23)) * as_float((e - 3u) << 23);
}
// x over the scale, rounded; times the scale it is what the block's reader multiplies by, exact in bf16.
inline float fp8_over(float x, float scale) {
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  return fp8_nearest(clamp(x * inv, -448.0f, 448.0f));
}
// The code of a value fp8_nearest gave.
inline uint fp8_code(float v) {
  const uint sign = (as_uint(v) >> 24) & 0x80u;
  const float a = fabs(v);
  if (a < 0x1p-6f) return sign | (uint)(a * 0x1p9f);
  const uint b = as_uint(a);
  return sign | ((((b >> 23) - 120u) << 3) | ((b >> 20) & 7u));
}
inline float fp8_value(uint code) {
  return convert_float(as_half((ushort)(((code & 128u) << 8) | ((code & 127u) << 7)))) * 0x1p8f;
}
inline float fp8_exponent(uint e) { return as_float(e << 23); }

#endif
