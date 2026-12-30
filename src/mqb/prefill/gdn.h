#pragma once
#include <cstdint>
#include <string>

#include "kernels/kernels.h"

namespace mqb::prefill {

// The intra-chunk launch's binary (delta_prompt_intra) at these heads, in the kernel folder `dir`: with `own` the int8 pass's own,
// delta_prompt_intra.._I8, where the build holds one.
std::string gdn_intra_variant(const std::string& dir, uint32_t k_heads, uint32_t v_heads, bool own);
// The same for a card's descriptor (the dense or the MoE descriptor): its own in the int8 pass (`i8`: the head writes out_proj's
// int8 rows) of a model that takes it (gdn_intra_i8). The names' lists hold the plain one: the bf16 pass, the dense hybrid's short
// chunks in the int8 pass and every build without the other launch it.
template <class Desc>
std::string gdn_intra_variant(const Desc& card, bool i8, const std::string& dir = kernels::kernel_dir()) {
  return gdn_intra_variant(dir, card.gdn_k_heads, card.gdn_v_heads, i8 && card.gdn_intra_i8);
}

// The qkv||z partials at a chunk of more than kPfSmallMaxRows rows (linear_prompt_bf16, linear_prompt_int8): stored as the bf16 words
// delta_prompt_front and delta_prompt_head round them to (a linear's `bf16_out`) - bitwise, half the
// bytes. Shorter chunks keep fp32 (linear_prompt_int4 / linear_prompt_bf16_short have no bf16 C).
bool qkvz_bf16(uint32_t C);

// The scan's entry in its binaries.
const char* gdn_scan_entry_name();

}  // namespace mqb::prefill
