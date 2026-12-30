#pragma once
// The loops behind an int4 Expert (expert_q4.h), compiled for the form a model names: the one source file of that model that
// includes this says `q4_expert_of<form>`, and is compiled with -ffp-contract=off (its bits are the card's: no product
// and sum contracted into an fma behind the code's back).
#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <simd>

#include "common/bf16.h"
#include "mqb/experts/cpu/expert_phases.h"
#include "mqb/experts/cpu/expert_q4.h"

namespace mqb::experts::cpu {
namespace q4 {

inline constexpr uint32_t kTile = 136;   // u32 a (n-tile, k-group): 128 of nibbles, 8 of f16 scales

inline float rf(float f) { return common::bf16_to_f32(common::f32_to_bf16(f)); }

// experts/step_table.cl's exp_torch, step for step (tests/kernels/eager_attn_ref.h's twin).
inline float exp_torch(float d) {
  const int q = int(std::nearbyint(d * 1.442695040888963407359924681001892137426645954152985934135449406931f));
  const float qf = float(q);
  float s = std::fma(qf, -0.693145751953125f, d);
  s = std::fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = std::fma(u, s, 0.00139304355252534151077271f);
  u = std::fma(u, s, 0.00833336077630519866943359f);
  u = std::fma(u, s, 0.0416664853692054748535156f);
  u = std::fma(u, s, 0.166666671633720397949219f);
  u = std::fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + std::fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  const auto pow2i = [](int e) {
    const uint32_t b = uint32_t(e + 127) << 23;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
  };
  u = u * pow2i(q >> 1);
  return u * pow2i(q - (q >> 1));
}
inline uint16_t silu_up(float gate, float up) {
  const float g = rf(gate), u = rf(up);
  return common::f32_to_bf16(rf(g / (1.0f + exp_torch(-g))) * u);
}

using f8 = std::simd::vec<float, 8>;   // one ymm
using i8 = std::simd::vec<int32_t, 8>;
using u8 = std::simd::vec<uint32_t, 8>;

// std::simd has no fma, and -ffp-contract=off keeps a * b + c two roundings: the intrinsic, on the same ymm.
inline f8 fmadd(f8 a, f8 b, f8 c) { return _mm256_fmadd_ps(a, b, c); }

// One n-tile's 16 columns over k-groups [0, ng) from `tile` (its group g0), R rows of fp32 x (row stride ld, at
// k = 64 g0): res[r][lane]. Lanes 0..7 then 8..15, a ymm each. The first product of a word is a multiply where the
// card adds it to 0: equal except for the sign of a zero, which the group sum (from +0) absorbs.
template <int R>
inline void tile_dot(const uint32_t* tile, uint32_t ng, const float* x, size_t ld, float* res) {
  for (int h = 0; h < 2; ++h) {
    f8 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = f8(0.0f);
    const uint32_t* t = tile;
    for (uint32_t g = 0; g < ng; ++g, t += kTile) {
      // the 8 f16 scales sit in the uint32 tile: vcvtph2ps reads them where a float16_t load would alias them
      const f8 sc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t + 128 + h * 4)));
      f8 gacc[R];
      for (int r = 0; r < R; ++r) gacc[r] = f8(0.0f);
      for (int j = 0; j < 8; ++j) {
        u8 w = std::simd::unchecked_load<u8>(t + j * 16 + h * 8, 8);
        f8 c[8];
        for (int i = 0; i < 8; ++i) {
          c[i] = f8(i8(w & 0xFu) - 8);
          w >>= 4;
        }
        for (int r = 0; r < R; ++r) {
          const float* xv = x + size_t(r) * ld + size_t(g) * 64 + j * 8;
          f8 a = c[0] * f8(xv[0]);
          for (int i = 1; i < 8; ++i) a = fmadd(c[i], f8(xv[i]), a);
          gacc[r] = gacc[r] + a;
        }
      }
      for (int r = 0; r < R; ++r) acc[r] = acc[r] + gacc[r] * sc;
    }
    for (int r = 0; r < R; ++r) std::simd::unchecked_store(acc[r], res + r * 16 + h * 8, 8);
  }
}

#define B70_AVX512 __attribute__((target("avx512f")))
// Intrinsics, not std::simd: a vec takes its registers from -march, so 16 floats under this target attribute are two ymm.
// The same, the 16 lanes in one zmm: each lane's operations in the same order, so the same bits. A code becomes its
// float (c - 8) by a 16-entry table lookup (vpermps reads an index's low 4 bits: a shift, no mask, sub or convert).
// VNNI / AVX512-BF16 dot products are not used: they take int8 or bf16-pair inputs and sum in another order.
template <int R>
B70_AVX512 inline void tile_dot512(const uint32_t* tile, uint32_t ng, const float* x, size_t ld, float* res) {
  const __m512 lut = _mm512_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
  __m512 acc[R];
  for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
  const uint32_t* t = tile;
  for (uint32_t g = 0; g < ng; ++g, t += kTile) {
    const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 128)));
    __m512 gacc[R];
    for (int r = 0; r < R; ++r) gacc[r] = _mm512_setzero_ps();
    for (int j = 0; j < 8; ++j) {
      const __m512i w = _mm512_loadu_si512(t + j * 16);
      __m512 c[8];
      for (int i = 0; i < 8; ++i) c[i] = _mm512_permutexvar_ps(_mm512_srli_epi32(w, 4 * i), lut);
      for (int r = 0; r < R; ++r) {
        const float* xv = x + size_t(r) * ld + size_t(g) * 64 + j * 8;
        __m512 a = _mm512_mul_ps(c[0], _mm512_set1_ps(xv[0]));
        for (int i = 1; i < 8; ++i) a = _mm512_fmadd_ps(c[i], _mm512_set1_ps(xv[i]), a);
        gacc[r] = _mm512_add_ps(gacc[r], a);
      }
    }
    for (int r = 0; r < R; ++r) acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(gacc[r], sc));
  }
  for (int r = 0; r < R; ++r) _mm512_storeu_ps(res + r * 16, acc[r]);
}
template <int R, bool W>
inline void tile(const uint32_t* t, uint32_t ng, const float* x, size_t ld, float* res) {
  if constexpr (W) tile_dot512<R>(t, ng, x, ld, res);
  else tile_dot<R>(t, ng, x, ld, res);
}

// gate||up unit p (intermediate columns [16 p, 16 p + 16)): work-group blk = p / 2 of experts_step_table_gate_up, its gate tile
// 4 blk + 2 (p % 2) and the up tile after it; the K slices, then of four (s0 + s2) + (s1 + s3).
template <Q4Form F, int R, bool W>
void gate_up_unit(const uint32_t* gu, uint32_t p, const float* x, uint16_t* h) {
  constexpr uint32_t kUp = F.hidden / 64;   // k-groups of gate||up
  const uint32_t gt = (p / 2) * 4 + 2 * (p % 2);
  float s[2][F.up_slices][R * 16];
  for (uint32_t u = 0; u < 2; ++u)
    for (uint32_t q = 0; q < F.up_slices; ++q) {
      const uint32_t g0 = q * (kUp / F.up_slices);
      tile<R, W>(gu + (size_t(gt + u) * kUp + g0) * kTile, kUp / F.up_slices, x + size_t(g0) * 64, F.hidden, s[u][q]);
    }
  for (int r = 0; r < R; ++r)
    for (uint32_t l = 0; l < 16; ++l) {
      float v[2];
      for (uint32_t u = 0; u < 2; ++u) {
        float a[F.up_slices];
        for (uint32_t q = 0; q < F.up_slices; ++q) a[q] = s[u][q][r * 16 + l];
        for (uint32_t st = F.up_slices / 2; st > 0; st >>= 1)
          for (uint32_t q = 0; q < st; ++q) a[q] += a[q + st];
        v[u] = a[0];
      }
      h[size_t(r) * F.inter + p * 16 + l] = silu_up(v[0], v[1]);
    }
}
// down n-tile nt: the K slices, added in the same tree.
template <Q4Form F, int R, bool W>
void down_unit(const uint32_t* dn, uint32_t nt, const float* h, float* const* out) {
  constexpr uint32_t ng = F.inter / 64, ks = F.down_slices;
  float s[ks][R * 16];
  for (uint32_t q = 0; q < ks; ++q) {
    const uint32_t g0 = q * (ng / ks);
    tile<R, W>(dn + (size_t(nt) * ng + g0) * kTile, ng / ks, h + size_t(g0) * 64, F.inter, s[q]);
  }
  for (int r = 0; r < R; ++r)
    for (uint32_t l = 0; l < 16; ++l) {
      float a[ks];
      for (uint32_t q = 0; q < ks; ++q) a[q] = s[q][r * 16 + l];
      for (uint32_t st = ks / 2; st > 0; st >>= 1)
        for (uint32_t q = 0; q < st; ++q) a[q] += a[q + st];
      out[r][nt * 16 + l] = a[0];
    }
}

template <Q4Form F>
struct Loops {   // expert_phases.h
  static constexpr uint32_t hidden = F.hidden, inter = F.inter, up_columns = 16;
  template <int R, bool W>
  static void up(const uint32_t* w, uint32_t unit, const float* x, uint16_t* h) {
    gate_up_unit<F, R, W>(w, unit, x, h);
  }
  template <int R, bool W>
  static void down(const uint32_t* w, uint32_t tile, const float* h, float* const* out) {
    down_unit<F, R, W>(w, tile, h, out);
  }
};

}  // namespace q4

template <Q4Form F>
void q4_run(const Job* jobs, uint32_t count, Pool* pool, Isa isa) {
  static_assert(F.hidden % 64 == 0 && F.inter % 64 == 0 && std::has_single_bit(F.up_slices) && std::has_single_bit(F.down_slices) &&
                F.hidden / 64 % F.up_slices == 0 && F.inter / 64 % F.down_slices == 0);   // whole k-groups a slice
  run_phases<q4::Loops<F>>(jobs, count, pool, isa);
}

template <Q4Form F>
inline constexpr Expert q4_expert_of{F.hidden, F.inter, &q4_run<F>};

}  // namespace mqb::experts::cpu
