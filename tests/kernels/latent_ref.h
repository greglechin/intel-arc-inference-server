#pragma once
// One of experts/latent.cl's experts, value by value in the kernel's order: the twin the card's launches and the CPU's
// loops are held to.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "common/bf16.h"
#include "common/clamped_relu.h"
#include "common/fp8_round.h"
#include "kernels/expert_fp_matrix.h"

namespace latent_ref {

inline constexpr unsigned kHidden = 768, kInter = 2048;

// Random codes, scales of 2^-9 .. 2^-6: rows of about 1 give sums the tanh bends.
inline ExpertFpMatrix matrix(unsigned K, unsigned N, std::mt19937& rng) {
  const auto f = common::ExpertFpFormat::Mxfp4;
  const unsigned tile = common::expert_fp_tile_words(f);
  ExpertFpMatrix m{f, K, N, std::vector<uint32_t>(size_t(N / 16) * (K / 64) * tile)};
  for (size_t t = 0; t < m.words.size(); t += tile)
    for (unsigned i = 0; i < tile; ++i)
      m.words[t + i] = i < 128 ? rng() : 0x76767676u + (rng() & 0x03030303u);
  return m;
}
// Column n of w x, in `slices` of one chain of adds each, neighbours added first.
inline float sum(const ExpertFpMatrix& w, unsigned n, const uint16_t* x, unsigned slices) {
  std::vector<float> s(slices);
  const unsigned groups = w.K / 64;
  for (unsigned q = 0; q < slices; ++q)
    for (unsigned k = groups * q / slices * 64; k < groups * (q + 1) / slices * 64; ++k)
      s[q] += w.block_f32(n, k) * common::bf16_to_f32(x[k]);   // the product is exact
  for (unsigned c = slices; c > 1; c /= 2)
    for (unsigned q = 0; q < c / 2; ++q) s[q] = s[2 * q] + s[2 * q + 1];
  return s[0];
}
inline std::vector<uint16_t> inner(const ExpertFpMatrix& up, const uint16_t* x) {
  std::vector<uint16_t> y(up.N);
  for (unsigned n = 0; n < up.N; ++n) {
    const float c = common::bf16_to_f32(common::f32_to_bf16(common::clamped_tanh(sum(up, n, x, 4))));
    y[n] = common::f32_to_bf16(c * c);
  }
  common::fp8_round_act(y.data(), up.N);
  return y;
}
inline std::vector<float> expert(const ExpertFpMatrix& up, const ExpertFpMatrix& down, const uint16_t* x) {
  const std::vector<uint16_t> y = inner(up, x);
  std::vector<float> out(down.N);
  for (unsigned n = 0; n < down.N; ++n) out[n] = sum(down, n, y.data(), 8);
  return out;
}

}  // namespace latent_ref
