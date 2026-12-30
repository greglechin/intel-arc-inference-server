#include "mqb/loader/pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "common/enum_reflect.h"
#include "common/kv8.h"
#include "common/parallel_for.h"
#include "mqb/loader/forms/int4.h"
#include "mqb/loader/forms/int8_rows.h"
#include "mqb/loader/makings/rtn.h"

namespace mqb::loader {
namespace {

using To = std::array<uint8_t*, 3>;

const uint16_t* bf16_row(const Job& j, uint32_t n) {   // the whole row in the file; null: a zero row
  const Row& r = j.rows[n];
  if (r.part == Row::kZero) return nullptr;
  const Source& s = j.parts[r.part];
  return reinterpret_cast<const uint16_t*>(s.data) + size_t(r.row) * s.step * s.K;
}
// f(n, part, row, count) for the runs of consecutive rows of [n0, n1); a run of zero rows has part Row::kZero.
template <class F>
void each_run(const Job& j, uint32_t n0, uint32_t n1, F&& f) {
  for (uint32_t n = n0; n < n1;) {
    const Row a = j.rows[n];
    uint32_t e = n + 1;
    while (e < n1 && j.rows[e].part == a.part && (a.part == Row::kZero || j.rows[e].row == a.row + (e - n))) ++e;
    f(n, a.part, a.row, e - n);
    n = e;
  }
}

// ---- rows ---------------------------------------------------------------------------------------------------------

uint32_t a_row(uint32_t, uint32_t N) { return N; }
uint32_t a_tile(uint32_t, uint32_t N) { return N / 16; }
uint32_t whole(uint32_t, uint32_t) { return 1; }

void raw(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  const size_t row = size_t(j.K) * j.parts[0].elem;
  for (uint32_t n = u0; n < u1; ++n) {
    const Row& r = j.rows[n];
    uint8_t* const out = to[0] + (n - u0) * row;
    if (r.part == Row::kZero) std::memset(out, 0, row);
    else std::memcpy(out, j.parts[r.part].data + (size_t(r.row) * j.parts[r.part].K + j.k0) * j.parts[0].elem, row);
  }
}
template <Making making>
void floats(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  auto* out = reinterpret_cast<float*>(to[0]);
  for (uint32_t n = u0; n < u1; ++n, out += j.K) {
    const uint16_t* w = bf16_row(j, n);
    if (!w) {
      std::fill_n(out, j.K, 0.f);
      continue;
    }
    w += j.k0;
    for (uint32_t k = 0; k < j.K; ++k) {
      const float x = common::bf16_to_f32(w[k]);
      if constexpr (making == Making::Widen) out[k] = x;
      if constexpr (making == Making::OnePlusW) out[k] = 1.0f + x;
      if constexpr (making == Making::OnePlusWBf16) out[k] = common::bf16_to_f32(common::f32_to_bf16(x + 1.0f));
      if constexpr (making == Making::NegExp) out[k] = -std::exp(x);
    }
  }
}

// ---- bf16 ---------------------------------------------------------------------------------------------------------

void bf16_tiles(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  for (uint32_t u = u0; u < u1; ++u) {
    auto* const tile = reinterpret_cast<uint16_t*>(to[0]) + size_t(u - u0) * j.K * 16;
    for (uint32_t l = 0; l < 16; ++l) {
      const uint16_t* w = bf16_row(j, u * 16 + l);
      for (uint32_t k = 0; k < j.K; ++k) tile[size_t(k) * 16 + l] = w ? w[j.k0 + k] : uint16_t(0);
    }
  }
}
uint32_t eight_inputs(uint32_t K, uint32_t) { return K / 8; }
void bf16_turned(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  auto* const out = reinterpret_cast<uint16_t*>(to[0]);
  const uint32_t N = j.N();
  for (uint32_t n = 0; n < N; ++n) {
    const uint16_t* w = bf16_row(j, n);
    const uint32_t has = w ? j.parts[j.rows[n].part].K - j.k0 : 0;   // zeros behind the file's inputs
    for (uint32_t k = u0 * 8; k < u1 * 8; ++k) out[size_t(k - u0 * 8) * N + n] = k < has ? w[j.k0 + k] : uint16_t(0);
  }
}

// ---- GPTQ ---------------------------------------------------------------------------------------------------------

uint32_t a_group(uint32_t K, uint32_t) { return K / 64; }
constexpr uint32_t group_words(uint32_t bits) { return 2 * bits; }   // of 64 codes
constexpr uint32_t tile_words(uint32_t bits) { return 16 * group_words(bits) + 8; }
const uint16_t* scale_row(const Source& s, uint32_t group) {   // of the file's inputs [64 group, + 64)
  return reinterpret_cast<const uint16_t*>(s.scale) + size_t(group * 64 / s.group) * s.N;
}
const uint32_t* word_row(const Source& s, uint32_t r) { return reinterpret_cast<const uint32_t*>(s.data) + size_t(r) * s.N; }
uint32_t zero_word(uint32_t bits) { return bits == 8 ? 0x80808080u : 0x88888888u; }   // eight or four weights of zero

void columns(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  const uint32_t N = j.N(), words = group_words(j.way.bits);
  auto* const codes = reinterpret_cast<uint32_t*>(to[0]);
  auto* const scales = reinterpret_cast<uint16_t*>(to[1]);
  for (uint32_t u = u0; u < u1; ++u) {
    const uint32_t g = j.k0 / 64 + u;
    for (uint32_t w = 0; w < words; ++w) {
      uint32_t* const out = codes + size_t((u - u0) * words + w) * N;
      each_run(j, 0, N, [&](uint32_t n, uint32_t part, uint32_t row, uint32_t count) {
        if (part == Row::kZero) std::fill_n(out + n, count, zero_word(j.way.bits));
        else std::memcpy(out + n, word_row(j.parts[part], g * words + w) + row, size_t(count) * 4);
      });
    }
    uint16_t* const out = scales + size_t(u - u0) * N;
    each_run(j, 0, N, [&](uint32_t n, uint32_t part, uint32_t row, uint32_t count) {
      if (part == Row::kZero) std::fill_n(out + n, count, uint16_t(0));
      else std::memcpy(out + n, scale_row(j.parts[part], g) + row, size_t(count) * 2);
    });
  }
}

// A lane's 64 codes of 3 bits (GPTQ's stream along the inputs, six words from `from` on, `stride` apart) as a tile
// holds them: a 2-bit plane of four words and a 1-bit plane of two, a word each 16 lanes apart. Codes 8 s + i of a
// word's 16 lie at bits 4 i + 2 s of the first, codes 8 t + i of 32 at bit 4 i + t of the second.
void planes3(const uint32_t* from, size_t stride, uint32_t* to) {
  uint32_t low[4]{}, high[2]{};
  for (uint32_t k = 0; k < 64; ++k) {
    const uint32_t bit = 3 * k, w = bit / 32, o = bit % 32;
    uint64_t v = uint64_t(from[w * stride]) >> o;
    if (o > 29) v |= uint64_t(from[(w + 1) * stride]) << (32 - o);
    low[k / 16] |= (uint32_t(v) & 3u) << (4 * (k % 8) + 2 * ((k % 16) / 8));
    high[k / 32] |= ((uint32_t(v) >> 2) & 1u) << (4 * (k % 8) + (k % 32) / 8);
  }
  for (uint32_t w = 0; w < 4; ++w) to[w * 16] = low[w];
  for (uint32_t w = 0; w < 2; ++w) to[(4 + w) * 16] = high[w];
}

void tiles(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  const uint32_t G = j.K / 64, words = group_words(j.way.bits), tile_u32 = tile_words(j.way.bits);
  for (uint32_t u = u0; u < u1; ++u)
    for (uint32_t g = 0; g < G; ++g) {
      uint32_t* const tile = reinterpret_cast<uint32_t*>(to[0]) + (size_t(u - u0) * G + g) * tile_u32;
      auto* const scales = reinterpret_cast<uint16_t*>(tile + 16 * words);
      const uint32_t from = j.k0 / 64 + g;
      each_run(j, u * 16, u * 16 + 16, [&](uint32_t n, uint32_t part, uint32_t row, uint32_t count) {
        const uint32_t lane = n % 16;
        if (part == Row::kZero) {
          for (uint32_t w = 0; w < words; ++w) std::fill_n(tile + w * 16 + lane, count, zero_word(j.way.bits));
          std::fill_n(scales + lane, count, uint16_t(0));
          return;
        }
        const Source& s = j.parts[part];
        std::memcpy(scales + lane, scale_row(s, from) + row, size_t(count) * 2);
        if (j.way.bits == 3) {
          for (uint32_t l = 0; l < count; ++l) planes3(word_row(s, from * words) + row + l, s.N, tile + lane + l);
          return;
        }
        for (uint32_t w = 0; w < words; ++w)
          std::memcpy(tile + w * 16 + lane, word_row(s, from * words + w) + row, size_t(count) * 4);
      });
    }
}

// Each int4 weight as the bf16 value the prompt pass's kernels make of it: (code - 8) x scale, exact in fp32, rounded once.
void bf16_of_int4(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  for (uint32_t n = u0 * 16; n < u1 * 16; ++n) {
    const Row& r = j.rows[n];
    uint16_t* const out = reinterpret_cast<uint16_t*>(to[0]) + size_t(n / 16 - u0) * j.K * 16 + n % 16;
    for (uint32_t k = 0; k < j.K; ++k) {
      uint16_t v = 0;
      if (r.part != Row::kZero) {
        const Source& s = j.parts[r.part];
        const uint32_t at = j.k0 + k, code = (word_row(s, at / 8)[r.row] >> (4 * (at % 8))) & 15u;
        v = common::f32_to_bf16(float(int(code) - 8) * common::f16_to_f32(scale_row(s, at / 64)[r.row]));
      }
      out[size_t(k) * 16] = v;
    }
  }
}

// ---- made of bf16 rows ---------------------------------------------------------------------------------------------

std::vector<uint16_t> gathered(const Job& j, uint32_t n0, uint32_t n1, uint32_t K) {   // whole rows, side by side
  std::vector<uint16_t> out(size_t(n1 - n0) * K);
  for (uint32_t n = n0; n < n1; ++n)
    if (const uint16_t* w = bf16_row(j, n)) std::memcpy(out.data() + size_t(n - n0) * K, w, size_t(K) * 2);
  return out;
}
void int8_rows(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  const uint32_t N = j.N(), whole_K = j.parts[0].K;
  const bool head = int8_k_major(N);   // its tiles lie across the whole of N: one unit, on many threads
  const size_t from = head ? 0 : size_t(u0) * 16 * j.K;
  common::parallel_for(u1 * (head ? N / 16 : 1) - u0, head ? 0 : 1, [&](size_t t) {
    std::vector<int8_t> q(whole_K);
    for (uint32_t l = 0; l < 16; ++l) {
      const uint32_t n = uint32_t(u0 + t) * 16 + l;
      const uint16_t* w = bf16_row(j, n);
      float scale = 0;
      if (w) scale = quantise_row_int8(w, whole_K, q.data());
      else std::ranges::fill(q, int8_t(0));
      reinterpret_cast<float*>(to[1])[n - u0 * 16] = scale;
      for (uint32_t k0 = 0; k0 < j.K; k0 += 16) {
        auto* const out = reinterpret_cast<int8_t*>(to[0]) + (int8_tiled_index(j.K, N, k0, n) - from);
        for (uint32_t k = 0; k < 16; ++k) out[size_t(k) * 16] = q[j.k0 + k0 + k];
      }
    }
  });
}
void int8_groups(const Job& j, uint32_t, uint32_t, const To& to) {
  const std::vector<uint16_t> rows = gathered(j, 0, j.N(), j.K);
  quantise_int8_g32_tiled(rows.data(), j.K, j.N(), reinterpret_cast<int8_t*>(to[0]), reinterpret_cast<uint16_t*>(to[1]), 1);
}
void rtn_tiles(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  const uint32_t K = j.parts[0].K, N = (u1 - u0) * 16;
  const std::vector<uint16_t> rows = gathered(j, u0 * 16, u1 * 16, K);
  std::vector<uint32_t> words(size_t(K / 8) * N);
  std::vector<uint16_t> scales(size_t(K / 64) * N);
  rtn_int4_g64(rows.data(), K, N, words.data(), scales.data());
  const Source made{.data = reinterpret_cast<const uint8_t*>(words.data()),
                    .scale = reinterpret_cast<const uint8_t*>(scales.data()), .K = K, .N = N};
  std::vector<Row> all(N);
  for (uint32_t n = 0; n < N; ++n) all[n] = {0, n};
  tiles({.way = {.in = Encoding::Gptq, .out = Form::Tiles}, .parts = {&made, 1}, .rows = all, .k0 = j.k0, .K = j.K}, 0,
        u1 - u0, to);
}

// ---- packed fractional 4-bit ----------------------------------------------------------------------------------------

// A unit is 256 inputs: 32 rows of code words, one of scales, one of offsets. The codes' sign bits are flipped (u4 as
// s4 + 8), which the kernels' DPAS takes as they are.
uint32_t a_group256(uint32_t K, uint32_t) { return K / 256; }
void fq4_columns(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  const uint32_t N = j.N();
  constexpr uint32_t kSide = 32;   // outputs at a time: both sides stay in cache
  for (uint32_t n0 = 0; n0 < N; n0 += kSide) {
    const uint32_t n1 = std::min(N, n0 + kSide);
    for (uint32_t u = u0; u < u1; ++u) {
      const uint32_t g = j.k0 / 256 + u;
      uint32_t block[32][kSide]{};
      auto* const scale = reinterpret_cast<uint16_t*>(to[1]) + size_t(u - u0) * N;
      auto* const offset = reinterpret_cast<uint16_t*>(to[2]) + size_t(u - u0) * N;
      for (uint32_t n = n0; n < n1; ++n) {
        const Row& r = j.rows[n];
        if (r.part == Row::kZero) throw std::logic_error("a packed 4-bit linear has no zero rows");
        const Source& s = j.parts[r.part];
        const uint8_t* const from = s.data + size_t(r.row) * (s.K / 2) + size_t(g) * 128;
        for (uint32_t w = 0; w < 32; ++w) {
          uint32_t v;
          std::memcpy(&v, from + size_t(w) * 4, 4);
          block[w][n - n0] = v ^ 0x88888888u;
        }
        scale[n] = reinterpret_cast<const uint16_t*>(s.scale)[size_t(r.row) * (s.K / 256) + g];
        offset[n] = reinterpret_cast<const uint16_t*>(s.offset)[size_t(r.row) * (s.K / 256) + g];
      }
      for (uint32_t w = 0; w < 32; ++w)
        std::memcpy(reinterpret_cast<uint32_t*>(to[0]) + size_t((u - u0) * 32 + w) * N + n0, block[w], size_t(n1 - n0) * 4);
    }
  }
}
void fq4_rows(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  const size_t codes = j.K / 2, groups = size_t(j.K / 256) * 2;
  each_run(j, u0, u1, [&](uint32_t n, uint32_t part, uint32_t row, uint32_t count) {
    if (part == Row::kZero || j.K != j.parts[part].K) throw std::logic_error("packed 4-bit rows are taken whole");
    const Source& s = j.parts[part];
    std::memcpy(to[0] + (n - u0) * codes, s.data + row * codes, count * codes);
    std::memcpy(to[1] + (n - u0) * groups, s.scale + row * groups, count * groups);
    std::memcpy(to[2] + (n - u0) * groups, s.offset + row * groups, count * groups);
  });
}

// ---- NVFP4, MXFP8 and MXFP4 -------------------------------------------------------------------------------------------

void fp_tiles(const Job& j, uint32_t, uint32_t, const To& to) {
  const common::ExpertFpFormat fp = j.way.fp;
  const bool nv = fp == common::ExpertFpFormat::Nvfp4;
  const uint32_t bits = common::expert_fp_code_bits(fp), blocks = 64 / common::expert_fp_group(fp), G = j.K / 64;
  const uint32_t words = common::expert_fp_tile_words(fp);
  auto* const out = reinterpret_cast<uint32_t*>(to[0]);
  std::memset(out, 0, size_t(j.N() / 16) * G * words * 4);
  for (uint32_t n = 0; n < j.N(); ++n) {
    const Source& s = j.parts[j.rows[n].part];
    const uint32_t row = j.rows[n].row * s.step, lane = n % 16;
    const uint8_t* const codes = s.data + (size_t(row) * s.K + j.k0) * bits / 8;
    const uint8_t* const scales = s.scale + size_t(row) * (s.K / 64 * blocks) + size_t(j.k0 / 64) * blocks;
    for (uint32_t g = 0; g < G; ++g) {
      uint32_t* const tile = out + (size_t(n / 16) * G + g) * words;
      for (uint32_t w = 0; w < 2 * bits; ++w) {
        uint32_t v;
        std::memcpy(&v, codes + (size_t(g) * 2 * bits + w) * 4, 4);
        if (bits == 8 && (((v & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u)) throw std::runtime_error("an E4M3 weight is no number");
        tile[w * 16 + lane] = v;
      }
      for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t v = scales[g * blocks + b];
        if (nv ? v >= 127 : v == 255) throw std::runtime_error("a block's scale is negative or no number");
        tile[32 * bits + b * 4 + lane / 4] |= uint32_t(v) << ((lane % 4) * 8);
      }
    }
  }
  if (nv) std::memcpy(out + size_t(j.N() / 16) * G * words, &j.parts[0].outer, 4);
}

// bf16 values over their blocks' scales, rounded: the tiles fp_tiles makes of a file that holds the codes.
void rounded_fp8_tiles(const Job& j, uint32_t u0, uint32_t u1, const To& to) {
  static const std::vector<uint8_t> code_of = [] {   // by the bf16 value: over a power of two a bf16 value is one again
    std::vector<uint8_t> t(65536);
    for (uint32_t v = 0; v < 65536; ++v) t[v] = common::f32_to_e4m3(common::bf16_to_f32(uint16_t(v)));
    return t;
  }();
  constexpr common::ExpertFpFormat kFp = common::ExpertFpFormat::Mxfp8;
  const uint32_t G = j.K / 64, words = common::expert_fp_tile_words(kFp);
  auto* const out = reinterpret_cast<uint8_t*>(to[0]);
  for (uint32_t n = u0 * 16; n < u1 * 16; ++n) {
    const Row& r = j.rows[n];
    const uint16_t* const w = bf16_row(j, n);
    if (!w) throw std::logic_error("an FP8 linear has no zero rows");
    const Source& s = j.parts[r.part];
    const auto* const scales = reinterpret_cast<const float*>(s.scale) + size_t(r.row) * s.step * (s.K / 32);
    for (uint32_t g = 0; g < G; ++g) {
      uint8_t* const tile = out + (size_t(n / 16 - u0) * G + g) * words * 4;
      for (uint32_t b = 0; b < 2; ++b) {
        const uint32_t from = j.k0 + g * 64 + b * 32;
        const float scale = scales[from / 32];
        int e = 0;
        if (!(scale > 0) || !std::isnormal(scale) || std::frexp(scale, &e) != 0.5f)
          throw std::runtime_error("an FP8 block's scale is no positive power of two");
        tile[32 * 8 * 4 + b * 16 + n % 16] = uint8_t(e - 1 + 127);
        for (uint32_t k = 0; k < 32; ++k) {
          const float v = common::bf16_to_f32(w[from + k]) / scale;
          if (!std::isfinite(v)) throw std::runtime_error("an FP8 weight is no number");
          tile[size_t(b * 8 + k / 4) * 64 + (n % 16) * 4 + k % 4] = code_of[common::f32_to_bf16(v)];
        }
      }
    }
  }
}

// ---- the bytes ----------------------------------------------------------------------------------------------------------

template <size_t bytes>
Planes elements(const Way&, uint32_t K, uint32_t N, uint32_t) {
  return {size_t(K) * N * bytes};
}
Planes as_file(const Way&, uint32_t K, uint32_t N, uint32_t elem) { return {size_t(K) * N * elem}; }
Planes column_bytes(const Way& w, uint32_t K, uint32_t N, uint32_t) {
  return {size_t(K / 64) * group_words(w.bits) * N * 4, size_t(K / 64) * N * 2};
}
Planes tile_bytes(const Way& w, uint32_t K, uint32_t N, uint32_t) {
  return {size_t(N / 16) * (K / 64) * tile_words(w.in == Encoding::Plain ? 4 : w.bits) * 4};
}
Planes row_bytes(const Way&, uint32_t K, uint32_t N, uint32_t) { return {size_t(K) * N, size_t(N) * 4}; }
Planes group_bytes(const Way&, uint32_t K, uint32_t N, uint32_t) { return {size_t(K) * N, size_t(K / 32) * N * 2}; }
Planes fq4_bytes(const Way&, uint32_t K, uint32_t N, uint32_t) {
  return {size_t(K) * N / 2, size_t(K / 256) * N * 2, size_t(K / 256) * N * 2};
}
Planes fp_bytes(const Way& w, uint32_t K, uint32_t N, uint32_t) {
  return {size_t(N / 16) * (K / 64) * common::expert_fp_tile_words(w.fp) * 4 + (w.fp == common::ExpertFpFormat::Nvfp4 ? 4 : 0)};
}
uint32_t int8_row_units(uint32_t K, uint32_t N) { return int8_k_major(N) ? 1 : a_tile(K, N); }

using E = Encoding;
using M = Making;
using F = Form;
constexpr Packer kPackers[] = {
    {.in = E::Plain, .out = F::Raw, .bytes = as_file, .units = a_row, .pack = raw},
    {.in = E::Plain, .making = M::Widen, .out = F::F32, .bytes = elements<4>, .units = a_row, .pack = floats<M::Widen>},
    {.in = E::Plain, .making = M::OnePlusW, .out = F::F32, .bytes = elements<4>, .units = a_row, .pack = floats<M::OnePlusW>},
    {.in = E::Plain, .making = M::OnePlusWBf16, .out = F::F32, .bytes = elements<4>, .units = a_row,
     .pack = floats<M::OnePlusWBf16>},
    {.in = E::Plain, .making = M::NegExp, .out = F::F32, .bytes = elements<4>, .units = a_row, .pack = floats<M::NegExp>},
    {.in = E::Plain, .out = F::Bf16Tiles, .bytes = elements<2>, .units = a_tile, .k_step = 8, .n_step = 16, .pack = bf16_tiles},
    {.in = E::Plain, .out = F::Bf16Turned, .bytes = elements<2>, .units = eight_inputs, .k_step = 8, .pack = bf16_turned},
    {.in = E::Plain, .making = M::Int8Row, .out = F::Int8Rows, .bytes = row_bytes, .units = int8_row_units, .k_step = 16,
     .n_step = 16, .pack = int8_rows},
    {.in = E::Plain, .making = M::Int8Group32, .out = F::Int8Groups, .bytes = group_bytes, .units = whole, .k_step = 32,
     .n_step = 16, .pack = int8_groups},
    {.in = E::Plain, .making = M::RtnInt4, .out = F::Tiles, .bytes = tile_bytes, .units = a_tile, .k_step = 64, .n_step = 16,
     .pack = rtn_tiles},
    {.in = E::Gptq, .out = F::Columns, .bytes = column_bytes, .units = a_group, .k_step = 64, .pack = columns},
    {.in = E::Gptq, .out = F::Tiles, .bytes = tile_bytes, .units = a_tile, .k_step = 64, .n_step = 16, .pack = tiles},
    {.in = E::Gptq, .making = M::Bf16OfInt4, .out = F::Bf16Tiles, .bytes = elements<2>, .units = a_tile, .k_step = 64,
     .n_step = 16, .pack = bf16_of_int4},
    {.in = E::Fq4, .out = F::Fq4Columns, .bytes = fq4_bytes, .units = a_group256, .k_step = 256, .pack = fq4_columns},
    {.in = E::Fq4, .out = F::Fq4Rows, .bytes = fq4_bytes, .units = a_row, .k_step = 256, .pack = fq4_rows},
    {.in = E::ExpertFp, .out = F::FpTiles, .bytes = fp_bytes, .units = whole, .k_step = 64, .n_step = 16, .pack = fp_tiles},
    {.in = E::Qscale, .making = M::RtnE4m3, .out = F::FpTiles, .bytes = fp_bytes, .units = a_tile, .k_step = 64, .n_step = 16,
     .pack = rounded_fp8_tiles},
};

}  // namespace

const Packer& packer_of(const Way& w) {
  for (const Packer& p : kPackers)
    if (p.in == w.in && p.making == w.making && p.out == w.out) return p;
  throw std::logic_error("no packer makes " + std::string(common::enum_name(w.out)) + " of " +
                         std::string(common::enum_name(w.in)) + " by " + std::string(common::enum_name(w.making)));
}

size_t coarse_bytes(uint32_t K, uint32_t N) { return size_t(N / 16) * (K / 64) * 72 * 4; }

// Per output and 64 inputs the scale is the largest weight / 1.5 (f16) and a code c = round(v / scale + 1.5) in 0..3,
// standing for (c - 1.5) x scale; a tile is 16 lanes of four words, inputs 16 d .. 16 d + 15 in word d, then 16 scales.
void coarse(const int8_t* tiles, const float* row_scales, uint32_t K, uint32_t N, uint32_t u0, uint32_t u1, uint8_t* to) {
  const uint32_t G = K / 64;
  for (uint32_t n = u0 * 16; n < u1 * 16; ++n)
    for (uint32_t g = 0; g < G; ++g) {
      float v[64], most = 0;
      for (uint32_t k = 0; k < 64; ++k) {
        v[k] = float(tiles[int8_tiled_index(K, N, g * 64 + k, n)]) * row_scales[n];
        most = std::fmax(most, std::fabs(v[k]));
      }
      const uint16_t half = common::kv8::f32_to_f16_rne(most / 1.5f);
      const float scale = common::f16_to_f32(half);
      uint32_t* const tile = reinterpret_cast<uint32_t*>(to) + (size_t(n / 16 - u0) * G + g) * 72;
      for (uint32_t d = 0; d < 4; ++d) {
        uint32_t word = 0;
        for (uint32_t t = 0; t < 16; ++t) {
          const float c = scale > 0 ? std::rint(v[16 * d + t] / scale + 1.5f) : 1.0f;
          word |= uint32_t(std::fmin(std::fmax(c, 0.0f), 3.0f)) << (2 * t);
        }
        tile[d * 16 + n % 16] = word;
      }
      reinterpret_cast<uint16_t*>(tile + 64)[n % 16] = half;
    }
}

}  // namespace mqb::loader
