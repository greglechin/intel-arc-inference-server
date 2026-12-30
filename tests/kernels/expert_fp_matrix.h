#pragma once
// One expert's matrix in NVFP4 or MXFP8 as the kernels read it, tiles [N/16][K/64], read back on the host. In a tile
// consecutive words hold one K word a lane, then the scale bytes [K group][lane]; NVFP4 has one fp32 outer scale behind
// the matrix. The block's value is the GEMM's bf16 operand, the outer scale the fp32 epilogue's.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/bf16.h"
#include "common/expert_fp.h"

struct ExpertFpMatrix {
  common::ExpertFpFormat format;
  unsigned K, N;
  std::vector<uint32_t> words;

  float outer_scale() const { return format == common::ExpertFpFormat::Nvfp4 ? std::bit_cast<float>(words.back()) : 1.f; }
  float block_f32(unsigned n, unsigned k) const {
    const unsigned bits = common::expert_fp_code_bits(format);
    const unsigned group = common::expert_fp_group(format);
    const unsigned lane = n % 16, k_in_tile = k % 64, per_word = 32 / bits;
    const auto* tile = words.data() + (size_t(n / 16) * (K / 64) + k / 64) * common::expert_fp_tile_words(format);
    const unsigned code = (tile[(k_in_tile / per_word) * 16 + lane] >> ((k % per_word) * bits)) & ((1u << bits) - 1);
    const unsigned scale = (tile[32 * bits + (k_in_tile / group) * 4 + lane / 4] >> ((lane % 4) * 8)) & 255u;
    return common::expert_fp_block_f32(format, uint8_t(code), uint8_t(scale));
  }
  uint16_t block_bf16(unsigned n, unsigned k) const { return common::f32_to_bf16(block_f32(n, k)); }
  float f32(unsigned n, unsigned k) const { return block_f32(n, k) * outer_scale(); }
  uint16_t bf16(unsigned n, unsigned k) const { return common::f32_to_bf16(f32(n, k)); }
};
