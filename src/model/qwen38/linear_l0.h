#pragma once
#include <cstddef>
#include <cstdint>

#include "mqb/blocks/linear.h"
#include "model/qwen38/qwen35.h"
#include "model/qwen38/weights.h"
#include "model/qwen38/buffers.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"

namespace model::q38 {

// One int4 linear on the L0 backend, probe P-B's slab walk in production: for
// n0 = 0, 1024, ... < N, linear_unpack_int4_1024 writes columns [n0, n0 + 1024) into the slab buffer
// and linear_prompt_bf16 multiplies x [M][K] by it into partials[:, n0 .. n0 + 1024), both on cx's
// in-order list with NO host wait -- between the two, between slabs, or before the consumer.
// M is padded to 256 by gemm_l0; rows [M, pad256(M)) of x are read and of partials written,
// and both buffers have chunk_cap() rows (a multiple of 256), so every padded row exists.
// A chunk of at most kPfQ4MaxRows rows skips the slab - linear_prompt_int4 reads the int4
// words over the whole N in one launch (gemm_l0.h's pf_q4_tile), bit-identical to the walk.
// `out`: the fp32 [pad256(M)][N] it writes in place of `partials` - tensor parallel's row-parallel
// linears write each sub-chunk's half into its own buffer, which must outlive the next linear. Null is partials.
// `bf16_out`: `partials` gets bf16 [pad256(M)][N] instead (gemm_l0's bf16 C) - M above kPfSmallMaxRows only.
void linear_l0(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const mqb::blocks::Matrix& w,
               const uint16_t* x, uint32_t M, float* out = nullptr, bool bf16_out = false);

// The SAME walk for gate||up, with `residual_prompt_silu_mul` fused
// into each slab GEMM's epilogue. `out` is the bf16 x it writes -- [pad256(M)]
// [N/2] at row pitch `ldx` -- and `partials` is not touched at all, which is the
// whole saving: the fp32 [M][34816] rectangle is neither written nor read back.
//
// **`out` must not alias `x`.** The unfused pair could overlap them because the
// GEMM had fully retired before `residual_prompt_silu_mul` ran; one kernel that reads row m
// of `x` at pitch K and writes row m of `out` at pitch N/2 cannot. `step.cc`
// gives the MLP's normed activations their own buffer for exactly this reason.
void linear_l0_silu(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s,
                    const mqb::blocks::Matrix& w, const uint16_t* x, uint32_t M, uint16_t* out,
                    uint32_t ldx);

// Every slab of `w` dequantised once into s.make_resident_slabs' memory (the walk's own dequant, slab n0 at element
// n0 x K): linear_l0 reads them instead of dequantising each chunk - the same bf16 values, the same GEMM.
void make_resident_l0(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const mqb::blocks::Matrix& w);

// the a||b B slabs of the GDN layers in [first, last) (tiled_slab), made on cx's list before the first chunk, so no
// chunk makes one. `m` is the walk's model (a stage's on two cards). Nothing where ab_on_gemm is false.
void make_route_slabs(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                      uint32_t first, uint32_t last);

}  // namespace model::q38
