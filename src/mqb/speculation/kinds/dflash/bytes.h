#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

#include "mqb/speculation/kinds/dflash/dflash.h"

// The card bytes of a block drafter's weights, as the plan counts them before a checkpoint is read; the loaded tables are
// held to the same count.
//
// The linears (outputs x inputs): the taps' fc; a layer's q||k||v, o, gate||up and down; DFlash 2's two kernel projections
// a layer and the selector's projection. They lie as bf16, as int8 with an fp32 scale an output, or as int4 with an f16
// scale for 64 inputs of an output. fp32: the norms, the convolutions' bases, the mask's row. bf16 in every format: the
// selector's codebooks, DSpine's bridge and its serial tables.
namespace mqb::speculation::dflash {

enum class DraftFormat { Bf16, Int8, Int4G64 };
inline const char* draft_format_name(DraftFormat f) {
  return f == DraftFormat::Int8 ? "int8" : f == DraftFormat::Int4G64 ? "int4" : "bf16";
}

// One linear's device bytes: bf16 K N x 2; int8 K N + 4 N (the scales); int4 g64 layout 1 (N / 16) x
// (K / 64) tiles of 136 u32 (K / 2 N + K / 32 N: the nibbles and the f16 scales, 4.25 bits a weight).
inline size_t dflash_linear_bytes(uint32_t K, uint32_t N, DraftFormat f) {
  if (f == DraftFormat::Int4G64) return size_t(N / 16) * (K / 64) * 136 * 4;
  return f == DraftFormat::Bf16 ? size_t(K) * N * 2 : size_t(K) * N + size_t(N) * 4;
}

struct DFlashBytes {
  size_t linears = 0;      // every linear above
  size_t small = 0;        // norms, q/k norms, conv bases, the mask row
  size_t codebooks = 0;    // v2: pred + succ
  size_t total() const { return linears + small + codebooks; }
};

inline DFlashBytes dflash_weight_bytes(const mqb::speculation::dflash::DFlashDesc& d, uint32_t target_hidden, DraftFormat f) {
  DFlashBytes b;
  const uint32_t H = d.hidden;
  b.linears += dflash_linear_bytes(d.fc_k(target_hidden), H, f);
  size_t per_layer = dflash_linear_bytes(H, d.qkv_n(), f) + dflash_linear_bytes(d.q_n(), H, f) +
                     dflash_linear_bytes(H, d.gate_up_n(), f) + dflash_linear_bytes(d.inter, H, f);
  if (d.v2()) per_layer += 2 * dflash_linear_bytes(H, d.kproj_n(), f);
  b.linears += per_layer * d.layers;
  if (d.v2()) b.linears += dflash_linear_bytes(H, d.sel_rank, f);
  b.small = size_t(H) * 4 * 2                                   // hidden_norm, final norm
            + size_t(d.layers) * 2 * H * 4                      // input / post norms
            + size_t(d.layers) * 2 * d.head_dim * 4             // q_norm || k_norm
            + size_t(H) * 4;                                    // the mask row
  if (d.v2()) b.small += size_t(d.layers) * 2 * 2 * d.conv_taps * H * 4;   // conv bases
  if (d.v2()) b.codebooks = size_t(2) * d.vocab * d.sel_rank * 2;
  if (d.dspine()) {
    b.linears += size_t(d.layers) * (dflash_linear_bytes(H, d.code_size, DraftFormat::Bf16) +
                                     dflash_linear_bytes(d.sel_rank, H, DraftFormat::Bf16)) +
                 dflash_linear_bytes(d.code_size, 3 * d.sel_rank, DraftFormat::Bf16);
    b.small += size_t(d.sel_rank) * 4;
    b.codebooks = size_t(3) * d.vocab * d.sel_rank * 2;
  }
  return b;
}

}  // namespace mqb::speculation::dflash
