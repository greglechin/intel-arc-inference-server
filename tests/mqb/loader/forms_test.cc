// Every packer of the loader (mqb/loader/pack.h): each weight a form holds, read back as a kernel reads it, is the file's
// weight at the row and input the job names, whole and as each card of two takes it, with zero rows behind, and in
// stripes as at once. Host only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/expert_fp.h"
#include "common/repack.h"
#include "mqb/loader/forms/int8_rows.h"
#include "mqb/loader/makings/rtn.h"
#include "mqb/loader/pack.h"

using namespace mqb::loader;
using Bytes = std::vector<uint8_t>;

namespace {
constexpr uint32_t K = 512, N = 64;   // of each of two parts

struct File {   // the two parts' tensors
  Bytes data[2], scale[2], offset[2];
  Source of[2];
};
std::mt19937 rng(7);
Bytes halves(size_t n) {   // bf16 or f16 numbers about 1
  std::vector<uint16_t> v(n);
  for (uint16_t& x : v) x = common::f32_to_bf16(std::normal_distribution<float>()(rng));
  return {reinterpret_cast<uint8_t*>(v.data()), reinterpret_cast<uint8_t*>(v.data() + n)};
}
Bytes f16s(size_t n) {
  std::vector<uint16_t> v(n);
  for (uint16_t& x : v) x = uint16_t(0x1000 + rng() % 0x3000);
  return {reinterpret_cast<uint8_t*>(v.data()), reinterpret_cast<uint8_t*>(v.data() + n)};
}
Bytes any(size_t n) {
  Bytes b(n);
  for (uint8_t& x : b) x = uint8_t(rng());
  return b;
}
template <class T>
T at(const Bytes& b, size_t i) {
  T v;
  std::memcpy(&v, b.data() + i * sizeof(T), sizeof v);
  return v;
}

File file_of(const Way& w, uint32_t group) {
  File f;
  for (int p = 0; p < 2; ++p) {
    Source& s = f.of[p];
    s.K = K, s.N = N, s.group = group;
    if (w.in == Encoding::Plain) f.data[p] = halves(size_t(K) * N);
    if (w.in == Encoding::Gptq) f.data[p] = any(size_t(K) * N * w.bits / 8), f.scale[p] = f16s(size_t(K / group) * N);
    if (w.in == Encoding::Fq4) f.data[p] = any(size_t(K) * N / 2), f.scale[p] = f16s(K / 256 * N), f.offset[p] = f16s(K / 256 * N);
    if (w.in == Encoding::ExpertFp) {
      const bool nv = w.fp == common::ExpertFpFormat::Nvfp4;
      f.data[p] = any(size_t(K) * N * common::expert_fp_code_bits(w.fp) / 8);
      f.scale[p] = any(size_t(K / common::expert_fp_group(w.fp)) * N);
      if (common::expert_fp_code_bits(w.fp) == 8) for (uint8_t& c : f.data[p]) c &= 0xBF;   // no E4M3 code that is no number
      for (uint8_t& c : f.scale[p]) c = uint8_t(c % (nv ? 127 : 250));   // the largest code stays finite
      s.outer = 0.5f;
    }
    if (w.in == Encoding::Qscale) {
      s.outer = 0.5f;
      f.data[p] = halves(size_t(K) * N);
      std::vector<float> scale(size_t(K / 32) * N);   // some clamp their block's largest, some leave E4M3's subnormals
      for (float& x : scale) x = std::ldexp(1.0f, -int(rng() % 12));
      f.scale[p] = {reinterpret_cast<uint8_t*>(scale.data()), reinterpret_cast<uint8_t*>(scale.data() + scale.size())};
    }
    s.data = f.data[p].data(), s.scale = f.scale[p].data(), s.offset = f.offset[p].data();
  }
  return f;
}
// The weight of a part's row in the file, as the making leaves it.
float in_file(const Way& w, const File& f, uint32_t part, uint32_t n, uint32_t k) {
  const Source& s = f.of[part];
  if (w.in == Encoding::Plain) {
    const auto* row = reinterpret_cast<const uint16_t*>(f.data[part].data()) + size_t(n) * K;
    const float x = common::bf16_to_f32(row[k]);
    if (w.making == Making::OnePlusW) return 1.0f + x;
    if (w.making == Making::OnePlusWBf16) return common::bf16_to_f32(common::f32_to_bf16(1.0f + x));
    if (w.making == Making::NegExp) return -std::exp(x);
    if (w.making == Making::Int8Row) {
      std::vector<int8_t> q(K);
      const float scale = quantise_row_int8(row, K, q.data());
      return float(q[k]) * scale;
    }
    if (w.making == Making::RtnInt4) {
      std::vector<uint32_t> q(K / 8);
      std::vector<uint16_t> scale(K / 64);
      rtn_int4_g64(row, K, 1, q.data(), scale.data());
      return float(int((q[k / 8] >> (4 * (k % 8))) & 15) - 8) * common::f16_to_f32(scale[k / 64]);
    }
    return x;
  }
  if (w.in == Encoding::Gptq) {
    const float scale = common::f16_to_f32(at<uint16_t>(f.scale[part], size_t(k / s.group) * N + n));
    int code = 0;
    if (w.bits == 3) code = int(common::int3_code(reinterpret_cast<const uint32_t*>(f.data[part].data()), N, n, k)) - 4;
    if (w.bits == 4) code = int((at<uint32_t>(f.data[part], size_t(k / 8) * N + n) >> (4 * (k % 8))) & 15) - 8;
    if (w.bits == 8) code = int((at<uint32_t>(f.data[part], size_t(k / 4) * N + n) >> (8 * (k % 4))) & 255) - 128;
    const float v = float(code) * scale;
    return w.making == Making::Bf16OfInt4 ? common::bf16_to_f32(common::f32_to_bf16(v)) : v;
  }
  if (w.in == Encoding::Fq4) {
    const uint32_t code = (f.data[part][size_t(n) * K / 2 + k / 2] >> (4 * (k % 2))) & 15;
    const size_t g = size_t(n) * (K / 256) + k / 256;
    return (float(code) + common::f16_to_f32(at<uint16_t>(f.offset[part], g))) * common::f16_to_f32(at<uint16_t>(f.scale[part], g));
  }
  if (w.in == Encoding::Qscale) {   // the nearest of all codes, the even one of two
    const float x = common::bf16_to_f32(at<uint16_t>(f.data[part], size_t(n) * K + k));
    const float scale = at<float>(f.scale[part], size_t(n) * (K / 32) + k / 32), v = std::fabs(x / scale);
    uint8_t best = 0;
    for (uint8_t c = 1; c < 127; ++c) {
      const float d = std::fabs(common::e4m3_to_f32(c) - v), was = std::fabs(common::e4m3_to_f32(best) - v);
      if (d < was || (d == was && c % 2 == 0)) best = c;
    }
    return s.outer * std::copysign(common::e4m3_to_f32(best) * scale, x);
  }
  const uint32_t bits = common::expert_fp_code_bits(w.fp), group = common::expert_fp_group(w.fp);
  const uint8_t byte = f.data[part][(size_t(n) * K + k) * bits / 8];
  return s.outer * common::expert_fp_block_f32(w.fp, bits == 4 ? (byte >> (4 * (k % 2))) & 15 : byte,
                                               f.scale[part][size_t(n) * (K / group) + k / group]);
}
// The weight the packed buffer holds at input k and output n.
float packed(const Way& w, const std::array<Bytes, 3>& p, uint32_t Kc, uint32_t Nc, uint32_t k, uint32_t n) {
  const uint32_t lane = n % 16;
  const auto tile = [&](uint32_t words, uint32_t i) { return at<uint32_t>(p[0], (size_t(n / 16) * (Kc / 64) + k / 64) * words + i); };
  const auto tile_scale = [&](uint32_t words) {
    return common::f16_to_f32(uint16_t(tile(words, words - 8 + lane / 2) >> (16 * (lane % 2))));
  };
  const uint32_t kt = k % 64;
  switch (w.out) {
    case Form::Raw: return common::bf16_to_f32(at<uint16_t>(p[0], size_t(n) * Kc + k));
    case Form::F32: return at<float>(p[0], size_t(n) * Kc + k);
    case Form::Bf16Tiles: return common::bf16_to_f32(at<uint16_t>(p[0], (size_t(n / 16) * Kc + k) * 16 + lane));
    case Form::Bf16Turned: return common::bf16_to_f32(at<uint16_t>(p[0], size_t(k) * Nc + n));
    case Form::Columns: {
      const uint32_t per = 32 / w.bits, code = (at<uint32_t>(p[0], size_t(k / per) * Nc + n) >> (w.bits * (k % per))) & ((1u << w.bits) - 1);
      return float(int(code) - (1 << (w.bits - 1))) * common::f16_to_f32(at<uint16_t>(p[1], size_t(k / 64) * Nc + n));
    }
    case Form::Tiles: {
      if (w.bits == 3) {
        std::vector<uint32_t> t(104);
        for (uint32_t i = 0; i < 104; ++i) t[i] = tile(104, i);
        return float(int((common::int3_layout1_word(t.data(), lane, kt / 8) >> (4 * (kt % 8))) & 15) - 8) * tile_scale(104);
      }
      if (w.bits == 8) return float(int((tile(264, kt / 4 * 16 + lane) >> (8 * (kt % 4))) & 255) - 128) * tile_scale(264);
      return float(int((tile(136, kt / 8 * 16 + lane) >> (4 * (kt % 8))) & 15) - 8) * tile_scale(136);
    }
    case Form::Int8Rows: return float(int8_t(p[0][int8_tiled_index(Kc, Nc, k, n)])) * at<float>(p[1], n);
    case Form::Int8Groups:
      return float(int8_t(p[0][(size_t(n / 16) * Kc + k) * 16 + lane])) * common::f16_to_f32(at<uint16_t>(p[1], size_t(k / 32) * Nc + n));
    case Form::Fq4Columns: {
      const uint32_t code = ((at<uint32_t>(p[0], size_t(k / 8) * Nc + n) >> (4 * (k % 8))) & 15) ^ 8;
      const size_t g = size_t(k / 256) * Nc + n;
      return (float(code) + common::f16_to_f32(at<uint16_t>(p[2], g))) * common::f16_to_f32(at<uint16_t>(p[1], g));
    }
    case Form::Fq4Rows: {
      const size_t g = size_t(n) * (Kc / 256) + k / 256;
      return (float((p[0][size_t(n) * Kc / 2 + k / 2] >> (4 * (k % 2))) & 15) + common::f16_to_f32(at<uint16_t>(p[2], g))) *
             common::f16_to_f32(at<uint16_t>(p[1], g));
    }
    case Form::FpTiles: {
      const uint32_t bits = common::expert_fp_code_bits(w.fp), words = common::expert_fp_tile_words(w.fp), per = 32 / bits;
      const uint8_t code = uint8_t((tile(words, kt / per * 16 + lane) >> (bits * (k % per))) & ((1u << bits) - 1));
      const uint8_t scale = uint8_t(tile(words, 32 * bits + kt / common::expert_fp_group(w.fp) * 4 + lane / 4) >> (8 * (lane % 4)));
      const float outer = w.fp == common::ExpertFpFormat::Nvfp4 ? at<float>(p[0], p[0].size() / 4 - 1) : 0.5f;
      return outer * common::expert_fp_block_f32(w.fp, code, scale);
    }
    case Form::Coarse2: break;
  }
  return 0;
}

void check(const Way& w, uint32_t group = 64, bool cuts_inputs = true, bool pads = true) {
  const Packer& packer = packer_of(w);
  const File f = file_of(w, group);
  struct Take {
    uint32_t rank, cards;
    bool outputs;
  };
  for (const Take& t : {Take{0, 1, true}, Take{0, 2, true}, Take{1, 2, true}, Take{1, 2, false}}) {
    if (!t.outputs && !cuts_inputs) continue;
    std::vector<Row> rows;
    const uint32_t n = t.outputs ? N / t.cards : N, Kc = t.outputs ? K : K / t.cards, k0 = t.outputs ? 0 : t.rank * Kc;
    for (uint32_t a = 0; a < n; a += 16)   // in turns of 16
      for (uint32_t p = 0; p < 2; ++p)
        for (uint32_t i = 0; i < 16; ++i) rows.push_back({p, (t.outputs ? t.rank * n : 0) + a + i});
    if (pads) rows.insert(rows.end(), 16, {Row::kZero, 0});
    const Job job{.way = w, .parts = f.of, .rows = rows, .k0 = k0, .K = Kc};
    const Planes bytes = packer.bytes(w, Kc, job.N(), 2);
    const uint32_t units = packer.units(Kc, job.N());
    std::array<Bytes, 3> whole, striped;
    std::array<uint8_t*, 3> to{};
    for (size_t p = 0; p < 3; ++p) whole[p].resize(bytes[p]), striped[p].resize(bytes[p]), to[p] = whole[p].data();
    packer.pack(job, 0, units, to);
    for (uint32_t u = 0; u < units; u += 3) {
      for (size_t p = 0; p < 3; ++p) to[p] = striped[p].data() + bytes[p] / units * u;
      packer.pack(job, u, std::min(units, u + 3), to);
    }
    CHECK(whole == striped);
    const float loose = w.making == Making::Int8Group32 ? 0.02f : 0.f;   // half a step of its int8 codes
    for (uint32_t o = 0; o < job.N(); ++o)
      for (uint32_t k = 0; k < Kc; ++k) {
        const float want = rows[o].part == Row::kZero ? 0.f : in_file(w, f, rows[o].part, rows[o].row, k0 + k);
        CHECK(std::fabs(packed(w, whole, Kc, job.N(), k, o) - want) <= loose);
      }
  }
}
}  // namespace

int main() {
  using E = Encoding;
  using F = Form;
  using M = Making;
  check({.in = E::Plain, .out = F::Raw});
  for (const M m : {M::Widen, M::OnePlusW, M::OnePlusWBf16, M::NegExp}) check({.in = E::Plain, .out = F::F32, .making = m});
  check({.in = E::Plain, .out = F::Bf16Tiles});
  check({.in = E::Plain, .out = F::Bf16Turned});
  {   // inputs behind the file's are zero
    const Way w{.in = E::Plain, .out = F::Bf16Turned};
    const File f = file_of(w, 64);
    const std::vector<Row> rows{{1, 3}, {0, 5}};
    const Packer& p = packer_of(w);
    Bytes out(p.bytes(w, K + 32, 2, 2)[0]);
    p.pack({.way = w, .parts = f.of, .rows = rows, .k0 = 0, .K = K + 32}, 0, p.units(K + 32, 2), {out.data(), nullptr, nullptr});
    for (uint32_t k = 0; k < K + 32; ++k)
      for (uint32_t n = 0; n < 2; ++n)
        CHECK_EQ(at<uint16_t>(out, size_t(k) * 2 + n), k < K ? at<uint16_t>(f.data[rows[n].part], size_t(rows[n].row) * K + k) : uint16_t(0));
  }
  check({.in = E::Plain, .out = F::Int8Rows, .making = M::Int8Row});
  check({.in = E::Plain, .out = F::Int8Groups, .making = M::Int8Group32}, 64, false);
  check({.in = E::Plain, .out = F::Tiles, .making = M::RtnInt4});
  for (const uint32_t group : {64u, 128u}) {
    check({.in = E::Gptq, .out = F::Columns}, group);
    check({.in = E::Gptq, .out = F::Tiles}, group);
    check({.in = E::Gptq, .out = F::Bf16Tiles, .making = M::Bf16OfInt4}, group);
  }
  check({.in = E::Gptq, .out = F::Columns, .bits = 8});
  check({.in = E::Gptq, .out = F::Tiles, .bits = 8});
  check({.in = E::Gptq, .out = F::Tiles, .bits = 3}, 64, true, false);
  check({.in = E::Fq4, .out = F::Fq4Columns}, 64, true, false);
  check({.in = E::Fq4, .out = F::Fq4Rows}, 64, false, false);
  for (const common::ExpertFpFormat fp :
       {common::ExpertFpFormat::Nvfp4, common::ExpertFpFormat::Mxfp8, common::ExpertFpFormat::Mxfp4})
    check({.in = E::ExpertFp, .out = F::FpTiles, .fp = fp}, 64, true, false);
  check({.in = E::Qscale, .out = F::FpTiles, .making = M::RtnE4m3, .fp = common::ExpertFpFormat::Mxfp8}, 64, true, false);
  std::printf("loader_forms_test OK\n");
  return 0;
}
