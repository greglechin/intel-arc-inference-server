// mistral5_vis_exact_test - the norm, the rotation and the gate of Mistral 5's vision tower on the card, each against
// the encoder's math on the host; no checkpoint, synthetic inputs, one card. The launches are the tower's own
// (mqb/media_tower/image/walk.h), over a scratch of its widths. Its attention, heads of 128, is a case of
// vis_flash_attn_test.
//
//   media_rms_norm_2048         y = x / sqrt(mean(x^2) + 1e-5) * w in fp32, rounded to bf16 once. The rows are whole
//                               multiples of one power of two, small enough that their squares add up exactly in any
//                               order, and what follows the sum is one IEEE operation after another: bit for bit
//   media_qkv_rows_first        q, k and v are the product's sums rounded to bf16. Each pair (2j, 2j + 1) of a head's
//                               128 values of q and k is then turned by an angle in fp32 and rounded again: for
//                               j < 32 the patch's row times theta^(-4j / 128), from there on its column times
//                               theta^(-(4 (j - 32) + 2) / 128). The patches lie in tiles of 2 x 2, tiles and the
//                               patches of one in raster order. v bit for bit; q and k between the roundings of the
//                               two ends of what OpenCL allows cos and sin (4 ulp of fp32, the products and their sum
//                               one more: under 2^-20 of the two terms), which is one word but for fewer than one
//                               value in a thousand
//   media_epilogue_gated_silu   bf16(bf16(silu(g)) h), g the first N sums of a row and h the next N, each rounded to
//                               bf16. The gates are drawn until silu(g) rounds alike over the whole error OpenCL
//                               allows exp, and the product of two bf16 values is exact in fp32: bit for bit, but for
//                               a zero's sign
//
// The tower has no biases: they are NaN where a kernel must not read them (the norm, the gate) and the tower's zeros
// where it adds them (the rotation). The sums behind the gate's two halves are NaN too, and the rows behind an output
// hold a fill pattern that must still be there. Exit 77 (SKIP) without a card.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "kernels/media/kernels.h"
#include "kernels/muse_kref.h"
#include "mqb/media_tower/image/walk.h"

namespace {
namespace img = mqb::media_tower::image;
using mqb::media_tower::pad_n;
using muse_kref::bf16_to_f32, muse_kref::f32_to_bf16, muse_kref::rf, muse_kref::same;

constexpr uint32_t H = 2048, kHeads = kernels::media::kHeads, HD = H / kHeads, kMlp = 6144;
constexpr float kEps = 1e-5f;
constexpr double kTheta = 10000.0;
constexpr uint8_t kFill = 0xA5;
constexpr uint16_t kFill16 = 0xA5A5, kNan16 = 0x7FC0;

void rms_norm(muse_kref::Dev& dev, img::Walk& walk, muse_kref::Tally& t) {
  std::mt19937 rng(61);
  // mean(x^2) is about 2,700 * 4^e: far above eps, beside it (e = -14) and far below. The last three rows are zeros,
  // one value and a constant, whose deviation from its mean is zero.
  const int scales[] = {0, 6, -5, -12, -14, -17, -30, 0, 0, 0};
  const uint32_t R = uint32_t(std::size(scales));
  const int most = muse_kref::grid_kmax(H);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> w(H), x, want;
  for (uint16_t& v : w) v = f32_to_bf16(nd(rng));
  const std::vector<float> gain = muse_kref::widen(w);
  bool exact = true;
  for (uint32_t r = 0; r < R; ++r) {
    std::vector<uint16_t> row = muse_kref::grid_row(rng, H, scales[r], most);
    if (r >= R - 3) std::fill(row.begin(), row.end(), f32_to_bf16(r == R - 1 ? 0.75f : 0.0f));
    if (r == R - 2) row[1234] = f32_to_bf16(-3.0f);
    const std::vector<uint16_t> y =
        muse_kref::narrow(muse_kref::norm_gain(muse_kref::widen(row), gain.data(), kEps, &exact));
    x.insert(x.end(), row.begin(), row.end());
    want.insert(want.end(), y.begin(), y.end());
  }
  CHECK(exact);   // no row's sum of squares depends on its order
  want.insert(want.end(), H, kFill16);
  void* y = dev.filled(want.size() * 2, kFill);
  walk.norm("media_rms_norm_2048", static_cast<uint16_t*>(dev.up(x)), static_cast<uint16_t*>(y),
            static_cast<uint16_t*>(dev.up(w)), static_cast<uint16_t*>(dev.up(std::vector<uint16_t>(H, kNan16))), R);
  same(t, dev.down<uint16_t>(y, want.size()), want, "media_rms_norm_2048");
  dev.release();
}

// A picture of h x w patches, `chunk` rows a launch.
void rotation(muse_kref::Dev& dev, img::Walk& walk, muse_kref::Tally& t, uint32_t h, uint32_t w, uint32_t chunk) {
  const uint32_t n = h * w, rows = walk.rows(), pairs = HD / 2, axis = pairs / 2;
  const std::string tag = "media_qkv_rows_first " + std::to_string(h) + " x " + std::to_string(w);
  std::vector<std::pair<uint32_t, uint32_t>> at;   // each patch's row and column
  for (uint32_t tile_row = 0; tile_row < h / 2; ++tile_row)
    for (uint32_t tile_col = 0; tile_col < w / 2; ++tile_col)
      for (uint32_t r = 0; r < 2; ++r)
        for (uint32_t c = 0; c < 2; ++c) at.push_back({2 * tile_row + r, 2 * tile_col + c});
  // of the head's 64 frequencies theta^(-2i / 128) the rows have the even i, the columns the odd ones
  std::vector<float> frequency(pairs);
  for (uint32_t j = 0; j < pairs; ++j)
    frequency[j] = float(std::pow(kTheta, -2.0 * (j < axis ? 2 * j : 2 * (j - axis) + 1) / HD));

  std::mt19937 rng(h * 131 + w);
  std::normal_distribution<float> nd(0.0f, 2.0f);
  std::vector<float> sums(size_t(n) * 3 * H);
  for (float& v : sums) v = nd(rng);
  const auto* const zero = static_cast<uint16_t*>(dev.up(std::vector<uint16_t>(3 * H, 0)));
  const auto* const table = static_cast<uint16_t*>(dev.up(frequency));
  const size_t values = size_t(3) * kHeads * rows * HD;
  dev.imm.fill(walk.qkv(), kFill * 0x01010101u, values * 2);
  for (uint32_t r0 = 0; r0 < n; r0 += chunk) {
    const uint32_t r = std::min(chunk, n - r0);
    dev.imm.copy(walk.sums(), &sums[size_t(r0) * 3 * H], size_t(r) * 3 * H * 4);
    walk.rotate("media_qkv_rows_first", H, zero, table, r0, r, h, w);
  }
  const std::vector<uint16_t> got = dev.down<uint16_t>(walk.qkv(), values);

  size_t outside = 0, open = 0, turned = 0;
  // the card's word lies between the roundings of exact - err and exact + err
  const auto check = [&](uint16_t word, double exact, double err) {
    const float v = bf16_to_f32(word), low = bf16_to_f32(muse_kref::bf16_of(exact - err)),
                high = bf16_to_f32(muse_kref::bf16_of(exact + err));
    ++turned;
    open += low != high;
    if (!(v >= low && v <= high) && outside++ < 4)
      std::fprintf(stderr, "%s: card %.9g, host %.12g +- %.3g\n", tag.c_str(), double(v), exact, err);
  };
  std::vector<uint16_t> v_got, v_want, behind;
  for (uint32_t which = 0; which < 3; ++which)
    for (uint32_t head = 0; head < kHeads; ++head)
      for (uint32_t p = 0; p < rows; ++p) {
        const uint16_t* const y = &got[((size_t(which) * kHeads + head) * rows + p) * HD];
        if (p >= n) {   // no patch's
          behind.insert(behind.end(), y, y + HD);
          continue;
        }
        const float* const c = &sums[size_t(p) * 3 * H + which * H + head * HD];
        if (which == 2) {
          v_got.insert(v_got.end(), y, y + HD);
          for (uint32_t d = 0; d < HD; ++d) v_want.push_back(f32_to_bf16(c[d]));
          continue;
        }
        for (uint32_t j = 0; j < pairs; ++j) {
          const float angle = float(j < axis ? at[p].first : at[p].second) * frequency[j];
          const double cs = std::cos(double(angle)), sn = std::sin(double(angle));
          const double a = rf(c[2 * j]), b = rf(c[2 * j + 1]);
          check(y[2 * j], a * cs - b * sn, muse_kref::kTransRel * (std::fabs(a * cs) + std::fabs(b * sn)));
          check(y[2 * j + 1], b * cs + a * sn, muse_kref::kTransRel * (std::fabs(b * cs) + std::fabs(a * sn)));
        }
      }
  std::printf("%s: %zu values of q and k, %zu between two words\n", tag.c_str(), turned, open);
  t.fail(tag + " q and k", outside, turned);
  same(t, v_got, v_want, tag + " v");
  same(t, behind, std::vector<uint16_t>(behind.size(), kFill16), tag + " rows past the picture");
  dev.release();
}

// silu(g) as a bf16 word; false: exp's last units decide which. Where exp(-g) is past fp32 it is infinite there, and
// the quotient zero.
bool silu(float g, uint16_t* word) {
  const double e = std::exp(-double(g));
  return muse_kref::bf16_decided(e > FLT_MAX ? 0.0 : double(g) / (1.0 + e), word);
}

void gate(muse_kref::Dev& dev, img::Walk& walk, muse_kref::Tally& t, uint32_t N) {
  std::mt19937 rng(67 + N);
  std::normal_distribution<float> gates(0.0f, 6.0f), values(0.0f, 3.0f);
  const uint32_t R = 9, columns = pad_n(kernels::media::epi_sums(img::Epi::GatedSilu, N));
  std::vector<float> sums(size_t(R) * columns, std::numeric_limits<float>::quiet_NaN());
  std::vector<uint16_t> want(size_t(R + 1) * N, kFill16);
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t c = 0; c < N; ++c) {
      float &g = sums[size_t(r) * columns + c], &h = sums[size_t(r) * columns + N + c];
      uint16_t s = 0;
      g = r == 0 && c < 3 ? 100.0f * (float(c) - 1.0f) : gates(rng);   // -100, 0 and 100: exp overflows, is 1, is lost
      while (!silu(rf(g), &s)) g = gates(rng);
      h = values(rng);
      want[size_t(r) * N + c] = f32_to_bf16(bf16_to_f32(s) * rf(h));
    }
  dev.imm.copy(walk.sums(), sums.data(), sums.size() * 4);
  void* y = dev.filled(want.size() * 2, kFill);
  walk.finish(img::Epi::GatedSilu, R, N, static_cast<uint16_t*>(dev.up(std::vector<uint16_t>(N, kNan16))),
              static_cast<uint16_t*>(y));
  muse_kref::zeros_equal(t, dev.down<uint16_t>(y, want.size()), want,
                         "media_epilogue_gated_silu width " + std::to_string(N));
  dev.release();
}
}  // namespace

int main() {
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no Level Zero driver at all
  }
  if (gpus == 0) {
    std::printf("SKIP: no Level Zero GPU\n");
    return 77;
  }
  muse_kref::Dev dev;
  muse_kref::Tally t;
  mqb::prefill::KernelCache kernels(dev.ctx);
  mqb::media_tower::Cut cut;
  const img::Scratch at = img::scratch(
      cut, {.rows = 440, .hidden = H, .heads = kHeads, .head_dim = HD, .sums = 2 * kMlp, .act = kMlp});
  std::vector<uint16_t> staged;
  img::Walk walk(dev.ctx, dev.imm, kernels, dev.alloc_kept(at.bytes), at, staged);

  rms_norm(dev, walk, t);
  // three tiles by five; the longest side a picture may have, once as its rows and once as its columns
  rotation(dev, walk, t, 6, 10, 24);
  rotation(dev, walk, t, 110, 4, 440);
  rotation(dev, walk, t, 4, 110, 256);
  // the tower's width, and one that is no multiple of a work-group and leaves columns behind both halves
  gate(dev, walk, t, kMlp);
  gate(dev, walk, t, 300);
  return muse_kref::finish(t, "mistral5_vis_exact_test");
}
