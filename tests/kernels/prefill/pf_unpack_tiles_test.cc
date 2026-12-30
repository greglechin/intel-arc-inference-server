// linear_unpack_tiles_1024 (linear/unpack_int4_1024.cl, INK_PREFILL): columns [n0, n0 + width) of a weight in the steps'
// tiles, [N / 16][K][16], as the rows [K][width] of bf16 a prompt's products read: bf16 words as they are, int8 codes as
// their bf16 value. Every word against the tiles', and none written past the K rows. linear_unpack_tail_1024: rows
// `width` wide copied into rows `pitch` wide.
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "pf_harness.h"

namespace {
using pf_harness::Dev;
using pf_harness::download;
using pf_harness::upload;
constexpr uint16_t kFill = 0x7FC1u;

void slab(Dev& d, l0::Module& mod, uint32_t K, uint32_t N, uint32_t n0, uint32_t width, bool int8) {
  std::mt19937 rng(17 + K + N + n0 + width);
  std::vector<uint16_t> words(size_t(K) * N);
  std::vector<int8_t> codes(words.size());
  for (size_t i = 0; i < words.size(); ++i) words[i] = uint16_t(rng()), codes[i] = int8_t(uint8_t(rng()));
  l0::Mem raw = int8 ? upload(d.ctx, d.imm, codes) : upload(d.ctx, d.imm, words);
  std::vector<uint16_t> got(size_t(K + 1) * width, kFill), want = got;
  l0::Mem out = upload(d.ctx, d.imm, got);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t j = 0; j < width; ++j) {
      const uint32_t n = n0 + j;
      const size_t at = size_t(n / 16) * K * 16 + size_t(k) * 16 + n % 16;
      want[size_t(k) * width + j] = int8 ? common::f32_to_bf16(float(codes[at])) : words[at];
    }
  l0::Kernel k = mod.kernel("linear_unpack_tiles_1024");
  k.group_size(64);
  k.arg_ptr(0, raw.ptr());
  k.arg_ptr(1, out.ptr());
  k.arg<uint32_t>(2, K);
  k.arg<uint32_t>(3, n0);
  k.arg<uint32_t>(4, width);
  k.arg<uint32_t>(5, int8);
  d.run(k, width / 64, K / 8);
  download(d.imm, got, out);
  CHECK(got == want);
  std::printf("linear_unpack_tiles_1024 K=%u columns [%u, %u) of %u, %s: bit-exact\n", K, n0, n0 + width, N, int8 ? "int8" : "bf16");
}

void tail(Dev& d, l0::Module& mod, uint32_t rows, uint32_t width, uint32_t pitch) {
  std::vector<uint32_t> from(size_t(rows) * width);
  for (size_t i = 0; i < from.size(); ++i) from[i] = 0x3F800000u + uint32_t(i);
  std::vector<uint32_t> got(size_t(rows) * pitch, 0x7FC00001u), want = got;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t n = 0; n < width; ++n) want[size_t(r) * pitch + n] = from[size_t(r) * width + n];
  l0::Mem src = upload(d.ctx, d.imm, from), out = upload(d.ctx, d.imm, got);
  l0::Kernel k = mod.kernel("linear_unpack_tail_1024");
  k.group_size(64);
  k.arg_ptr(0, src.ptr());
  k.arg_ptr(1, out.ptr());
  k.arg<uint32_t>(2, width);
  k.arg<uint32_t>(3, pitch);
  d.run(k, width / 64, rows);
  download(d.imm, got, out);
  CHECK(got == want);
  std::printf("linear_unpack_tail_1024 %u rows, %u of %u columns: bit-exact\n", rows, width, pitch);
}
}  // namespace

int main() {
  Dev d;
  l0::Module mod(d.ctx, kernels::path("linear_unpack_tiles_1024"));
  for (const bool int8 : {false, true})
    for (const uint32_t K : {2304u, 3072u, 6912u}) {
      slab(d, mod, K, 2304, 0, 1024, int8);      // a slab of a linear, its second and its narrow last one
      slab(d, mod, K, 2304, 1024, 1024, int8);
      slab(d, mod, K, 2304, 2048, 256, int8);
      slab(d, mod, K, 2304, 0, 2304, int8);      // the whole of it
    }
  tail(d, mod, 7, 1024, 2304);
  std::puts("pf_unpack_tiles_test OK");
  return 0;
}
