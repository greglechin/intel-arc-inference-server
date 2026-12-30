// The int8 prompt pass's operands from fp32 (mqb/prefill/fp32_operands.h): host arithmetic only. rotq_ref (the CPU
// reference every fp32-form kernel is byte-checked against): on bf16-valued rows the per-row H_1024 form is
// linear_prompt_int8_quant's arithmetic (pf_int8_test's mirror, written out again here), every dequantised value lies within half a
// step of its rotated value, and H applied twice is block x the row; on fp32 rows the words differ from the bf16-rounded
// row's and the rows' quantisation error against the unrounded rotated row is not larger.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/rotq_ref.h"
#include "mqb/prefill/int8_signs.h"

namespace {

// linear_prompt_int8_quant's arithmetic on bf16 rows, as pf_int8_test.cc's quant_case mirrors it (its own loop, not rotq_ref's)
float bf16_row_form(const std::vector<float>& x, const std::vector<float>& sgn, std::vector<int8_t>& q) {
  std::vector<float> r(x.size());
  for (size_t k = 0; k < x.size(); ++k) r[k] = x[k] * sgn[k];
  for (size_t b = 0; b < r.size(); b += 1024)
    for (uint32_t h = 1; h < 1024; h <<= 1)
      for (uint32_t i = 0; i < 1024; i += 2 * h)
        for (uint32_t j = i; j < i + h; ++j) {
          const float a = r[b + j], c = r[b + j + h];
          r[b + j] = a + c;
          r[b + j + h] = a - c;
        }
  float amax = 0.0f;
  for (float& v : r) {
    v *= (1.0f / 32.0f);
    amax = std::fmax(amax, std::fabs(v));
  }
  const float scale = amax / 127.0f, iv = scale == 0.0f ? 0.0f : 1.0f / scale;
  for (size_t k = 0; k < r.size(); ++k) q[k] = rotq_ref::sat_rte(r[k] * iv);
  return scale;
}

void reference() {
  constexpr uint32_t K = 5120;
  const std::vector<float> sgn = mqb::prefill::int8_signs(K);
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  double err_f32 = 0, err_b16 = 0;
  size_t differ = 0;
  for (int row = 0; row < 16; ++row) {
    std::vector<float> f(K), b(K);
    for (uint32_t k = 0; k < K; ++k) {
      f[k] = nd(rng) * (k % 997 == 0 ? 40.0f : 1.0f);   // a few outlier channels
      b[k] = common::bf16_to_f32(common::f32_to_bf16(f[k]));
    }
    // bf16-valued rows: the reference is linear_prompt_int8_quant's bytes
    std::vector<int8_t> q0(K), q1(K);
    const float s0 = bf16_row_form(b, sgn, q0);
    const float s1 = rotq_ref::dense_row(b.data(), K, K, 1024, 1.0f / 32.0f, sgn.data(), q1.data());
    CHECK_EQ(s0, s1);
    CHECK(q0 == q1);
    // the fp32 row: within half a step of its rotated value, and the words the change makes
    std::vector<float> r(f);
    rotq_ref::rotate(r, 1024, 1.0f / 32.0f, sgn.data());
    std::vector<int8_t> qf(K);
    const float sf = rotq_ref::quant_row(r, qf.data());
    for (uint32_t k = 0; k < K; ++k) {
      CHECK(std::fabs(qf[k] * sf - r[k]) <= 0.5f * sf * (1.0f + 1e-5f));
      err_f32 += double(qf[k] * sf - r[k]) * (qf[k] * sf - r[k]);
      err_b16 += double(q1[k] * s1 - r[k]) * (q1[k] * s1 - r[k]);
      differ += qf[k] != q1[k];
    }
  }
  std::printf("rotq_ref: H_1024 rows, fp32 against bf16-rounded input: %zu of %u words differ, squared error %.4g "
              "against %.4g\n", differ, 16 * K, err_f32, err_b16);
  CHECK(differ > 0);
  CHECK(err_f32 <= err_b16);
  // H applied twice: block x the row (exact on small integers)
  for (const uint32_t block : {128u, 256u, 1024u}) {
    std::vector<float> v(2 * block), w;
    for (size_t k = 0; k < v.size(); ++k) v[k] = float(int(k % 7) - 3);
    w = v;
    rotq_ref::rotate(w, block, 1.0f, nullptr);
    rotq_ref::rotate(w, block, 1.0f, nullptr);
    for (size_t k = 0; k < v.size(); ++k) CHECK_EQ(w[k], v[k] * float(block));
  }
  // the 64-value groups: each group's own scale, its largest value at +-127
  std::vector<float> g(256);
  for (size_t k = 0; k < g.size(); ++k) g[k] = nd(rng);
  std::vector<int8_t> gq(256);
  float gs[4];
  rotq_ref::quant_g64(g, gq.data(), gs);
  for (int t = 0; t < 4; ++t) {
    int top = 0;
    for (int i = 0; i < 64; ++i) top = std::max(top, std::abs(int(gq[64 * t + i])));
    CHECK_EQ(top, 127);
  }
}
}  // namespace

int main() {
  reference();
  std::printf("fp32_operands_plan_test: OK\n");
  return 0;
}
