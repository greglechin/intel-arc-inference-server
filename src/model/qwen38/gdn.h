#pragma once
// Qwen3.8's recurrent layer in the prompt pass, over its prompt scratch (buffers.h).
#include <cstdint>
#include <span>

#include "model/qwen38/desc.h"
#include "model/qwen38/buffers.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"

namespace model::q38 {

// One recurrent layer over consecutive rows of a prompt, on the block (mqb/blocks/gated_delta.h, PromptDelta) at the dense hybrid's
// heads: 16 / 48 on one card, 8 / 24 on a card of two. It reads and writes the `gdn_state` and `conv_ring` a step uses,
// in place and in a step's layouts, so a step goes on from the last row.
//
//   calls          each its own rows, one after the other over one scratch, state and ring; a row's bits do not depend
//                  on the call it is in
//     qkvz         fp32 [n][qkv||z], or with `partials_bf16` the bf16 words the front and the head round them to
//     ab           fp32 [n], rows at the dense GEMM's pitch (pf_route_slab_pitch): a at [0, v heads), then b
//     y            bf16 [n][v heads x 128], the gated rows: out_proj's input
//     values       the int8 pass (`had_sgn`, the rotation's signs over the v heads x 128): the same rows rotated and
//                  quantised as out_proj reads them - the words and scales linear_prompt_int8_quant makes of y - in place of y
//   gdn_state      fp32 [v heads][128][128], this layer's
//   conv_ring      bf16 [16][conv channels], this layer's
//   small          the layer's block of small weights (mqb/blocks/delta_block.h)
void gdn_calls(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, PrefillScratch& s, std::span<const mqb::blocks::PromptDelta::Call> calls,
               float* gdn_state, uint16_t* conv_ring, const void* small, bool partials_bf16, const float* had_sgn);
// The prompt pass's rows go to gdn_calls in calls of at most this many. The six launches against one call at C 2048 /
// 4096 (gdn_chunk_test --slices): one card 256 rows, x0.933 / 0.958; a card of two 1024, x0.990 / 0.975.
uint32_t gdn_call_rows(const model::ModelDesc& d);

// The dense hybrid on one card and on a tp card (prefill_ab_on_gemm): the a||b runs as the dense GEMM (tiled_gemm on its
// B slab, made once by the model - still one launch) into ab_out at pitch pf_route_slab_pitch(N), which
// delta_prompt_gate reads (judged, not bitwise the GEMV), on both backends.
bool ab_on_gemm(const model::ModelDesc& d);

// The dense GEMM's slab of the bf16 weight `w` [N][K], unpacked at its first use and kept in the scratch.
const uint16_t* tiled_slab(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, PrefillScratch& s, const void* w,
                           uint32_t N, uint32_t K);

}  // namespace model::q38
