#pragma once
// CPU references for the shared prefill slab kernels, each with a twin on the device; edit the two together.
//   dequant_slab()   src/kernels/linear/unpack_int4.cl (entry linear_unpack_int4, binaries linear_unpack_int4_K*_N*):
//                    a layout-0 int4 linear's [K][ns] bf16 slab from column n0, the columns past N zero
//   bf16_slab()      src/kernels/linear/unpack_bf16.cl (entry linear_unpack_bf16): a linear_step_bf16-tiled bf16 linear's
//                    [K][ns] slab from column n0, the columns past N zero
// Used by the Flash-Next prefill kernel tests.
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/bf16.h"
#include "kernels/moe_ref.h"   // rne

namespace slab_ref {

using moe_ref::rne;

// linear_unpack_int4: columns [n0, n0 + ns) of a layout-0 K x N int4 linear (words
// [K/8][N] u32, scales [K/64][N] f16 bits) as bf16 [K][ns]; columns >= N are zero.
inline std::vector<uint16_t> dequant_slab(const uint32_t* words, const uint16_t* scales, uint32_t K,
                                          uint32_t N, uint32_t n0, uint32_t ns) {
  std::vector<uint16_t> out(size_t(K) * ns, 0);
  for (uint32_t c = 0; c < ns; ++c) {
    const uint32_t n = n0 + c;
    if (n >= N) continue;
    for (uint32_t g = 0; g < K / 64; ++g) {
      const float scale = common::f16_to_f32(scales[size_t(g) * N + n]);
      for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t word = words[size_t(g * 8 + j) * N + n];
        for (uint32_t i = 0; i < 8; ++i) {
          const int q = int((word >> (4 * i)) & 0xFu) - 8;
          out[size_t(g * 64 + j * 8 + i) * ns + c] = rne(float(q) * scale);
        }
      }
    }
  }
  return out;
}

// linear_unpack_bf16: columns [n0, n0 + ns) of a linear_step_bf16-tiled K x N linear as bf16 [K][ns]; c with
// n0 + c >= N exact zeros (the slab / tail contract of linear_unpack_int4).
inline std::vector<uint16_t> bf16_slab(const uint16_t* tiles, uint32_t K, uint32_t N, uint32_t n0, uint32_t ns) {
  std::vector<uint16_t> out(size_t(K) * ns, 0);
  const uint32_t K8 = K / 8;
  for (uint32_t c = 0; c < ns; ++c) {
    const uint32_t n = n0 + c;
    if (n >= N) continue;
    for (uint32_t k = 0; k < K; ++k) out[size_t(k) * ns + c] = tiles[((size_t(n / 16) * K8 + k / 8) * 8 + k % 8) * 16 + n % 16];
  }
  return out;
}

}  // namespace slab_ref
