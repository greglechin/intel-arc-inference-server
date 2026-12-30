#pragma once
// The loops behind an Expert of two MXFP4 matrices around a squared ReLU (src/kernels/experts/latent.cl): bit for bit the
// card's. A column's sum: K slices of one chain of fp32 adds each (every product, a 2-bit significand times a bf16, is
// exact), added pairwise. The inner row: bf16(16 tanh(x / 16)), squared to bf16, rounded to E4M3 for 32 columns. The one
// source file of a model that includes this says `latent_expert_of<form>` and is compiled with -ffp-contract=off.
#include <immintrin.h>

#include <algorithm>

#include "common/bf16.h"
#include "common/clamped_relu.h"
#include "common/expert_fp.h"
#include "common/fp8_round.h"
#include "mqb/experts/cpu/expert_phases.h"

namespace mqb::experts::cpu {

struct LatentForm {
  uint32_t hidden = 0, inter = 0;
  uint32_t up_slices = 1, down_slices = 1;
};

namespace latent {

inline constexpr uint32_t kTile = 136;   // u32 a (16 columns, 64 inputs): 128 of codes, 8 of scale bytes, one for 32 inputs

inline constexpr float kCodes[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// The sixteen lanes' scales of block b as fp32: 2^(byte - 127), a zero byte's too.
inline void scales(const uint32_t* tile, uint32_t b, float* s) {
  const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + 128 + b * 4));
  const __m256i least = _mm256_set1_epi32(0x00400000);
  for (int h = 0; h < 2; ++h) {
    const __m256i v = _mm256_slli_epi32(_mm256_cvtepu8_epi32(h ? _mm_srli_si128(e, 8) : e), 23);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(s + h * 8), _mm256_max_epu32(v, least));
  }
}

// 16 columns over the groups [0, ng) of 64 inputs from `tile`, R rows of fp32 x: res[r][lane].
template <int R>
inline void tile_dot(const uint32_t* tile, uint32_t ng, const float* x, size_t ld, float* res) {
  const __m256 lut = _mm256_loadu_ps(kCodes);
  const __m256i sign = _mm256_set1_epi32(8);
  for (int h = 0; h < 2; ++h) {
    __m256 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm256_setzero_ps();
    const uint32_t* t = tile;
    for (uint32_t g = 0; g < ng; ++g, t += kTile) {
      float s[2][16];
      scales(t, 0, s[0]);
      scales(t, 1, s[1]);
      for (int j = 0; j < 8; ++j) {
        const __m256 sc = _mm256_loadu_ps(s[j / 4] + h * 8);
        __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + j * 16 + h * 8));
        __m256 c[8];
        for (int i = 0; i < 8; ++i) {   // the permutation reads an index's low three bits
          const __m256 v = _mm256_permutevar8x32_ps(lut, w);
          c[i] = _mm256_mul_ps(_mm256_xor_ps(v, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(w, sign), 28))), sc);
          w = _mm256_srli_epi32(w, 4);
        }
        for (int r = 0; r < R; ++r) {
          const float* xv = x + size_t(r) * ld + size_t(g) * 64 + j * 8;
          for (int i = 0; i < 8; ++i) acc[r] = _mm256_fmadd_ps(c[i], _mm256_broadcast_ss(xv + i), acc[r]);
        }
      }
    }
    for (int r = 0; r < R; ++r) _mm256_storeu_ps(res + r * 16 + h * 8, acc[r]);
  }
}

template <int R>
__attribute__((target("avx512f"))) inline void tile_dot512(const uint32_t* tile, uint32_t ng, const float* x, size_t ld,
                                                          float* res) {
  const __m512 lut = _mm512_loadu_ps(kCodes);
  __m512 acc[R];
  for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
  const uint32_t* t = tile;
  for (uint32_t g = 0; g < ng; ++g, t += kTile) {
    float s[2][16];
    scales(t, 0, s[0]);
    scales(t, 1, s[1]);
    for (int j = 0; j < 8; ++j) {
      const __m512 sc = _mm512_loadu_ps(s[j / 4]);
      const __m512i w = _mm512_loadu_si512(t + j * 16);
      __m512 c[8];
      for (int i = 0; i < 8; ++i) c[i] = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(w, 4 * i), lut), sc);
      for (int r = 0; r < R; ++r) {
        const float* xv = x + size_t(r) * ld + size_t(g) * 64 + j * 8;
        for (int i = 0; i < 8; ++i) acc[r] = _mm512_fmadd_ps(c[i], _mm512_set1_ps(xv[i]), acc[r]);
      }
    }
  }
  for (int r = 0; r < R; ++r) _mm512_storeu_ps(res + r * 16, acc[r]);
}

// Tile n0 of a matrix of K inputs in S slices: sum[r][lane].
template <uint32_t K, uint32_t S, int R, bool W>
void columns(const uint32_t* w, uint32_t n0, const float* x, float* sum) {
  constexpr uint32_t groups = K / 64;
  float s[S][R * 16];
  for (uint32_t q = 0; q < S; ++q) {
    const uint32_t g0 = groups * q / S, ng = groups * (q + 1) / S - g0;
    const uint32_t* t = w + (size_t(n0) * groups + g0) * kTile;
    if constexpr (W) tile_dot512<R>(t, ng, x + size_t(g0) * 64, K, s[q]);
    else tile_dot<R>(t, ng, x + size_t(g0) * 64, K, s[q]);
  }
  for (uint32_t n = S; n > 1; n /= 2)   // neighbours first
    for (uint32_t q = 0; q < n / 2; ++q)
      for (int i = 0; i < R * 16; ++i) s[q][i] = s[2 * q][i] + s[2 * q + 1][i];
  std::copy_n(s[0], R * 16, sum);
}

template <LatentForm F>
struct Loops {   // expert_phases.h
  static constexpr uint32_t hidden = F.hidden, inter = F.inter, up_columns = 32;   // one scale's
  template <int R, bool W>
  static void up(const uint32_t* w, uint32_t unit, const float* x, uint16_t* h) {
    float s[2][R * 16];
    columns<F.hidden, F.up_slices, R, W>(w, 2 * unit, x, s[0]);
    columns<F.hidden, F.up_slices, R, W>(w, 2 * unit + 1, x, s[1]);
    for (int r = 0; r < R; ++r) {
      uint16_t* const to = h + size_t(r) * F.inter + size_t(unit) * 32;
      for (int t = 0; t < 2; ++t)
        for (int l = 0; l < 16; ++l) {
          const float c = common::bf16_to_f32(common::f32_to_bf16(common::clamped_tanh(s[t][r * 16 + l])));
          to[t * 16 + l] = common::f32_to_bf16(c * c);
        }
      common::fp8_round_act(to, 32);
    }
  }
  template <int R, bool W>
  static void down(const uint32_t* w, uint32_t tile, const float* h, float* const* out) {
    float s[R * 16];
    columns<F.inter, F.down_slices, R, W>(w, tile, h, s);
    for (int r = 0; r < R; ++r) std::copy_n(s + r * 16, 16, out[r] + tile * 16);
  }
};

}  // namespace latent

template <LatentForm F>
void latent_run(const Job* jobs, uint32_t count, Pool* pool, Isa isa) {
  run_phases<latent::Loops<F>>(jobs, count, pool, isa);
}

template <LatentForm F>
inline constexpr Expert latent_expert_of{F.hidden, F.inter, &latent_run<F>};

}  // namespace mqb::experts::cpu
