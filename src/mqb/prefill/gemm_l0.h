#pragma once
#include <cstdint>

#include "kernels/linear/kernels.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/gemm.h"     // GemmBatch
#include "mqb/prefill/kernels.h"

namespace mqb::prefill {

inline constexpr uint32_t kPfGemmTile = 256;
inline uint32_t pad256(uint32_t v) { return (v + kPfGemmTile - 1) / kPfGemmTile * kPfGemmTile; }
using kernels::linear::kPfQ4MaxRows, kernels::linear::kPfQ4SiluMaxRows, kernels::linear::kPfSmallMaxRows,
    kernels::linear::pf_q4_tile,
    kernels::linear::pf_small_tile, kernels::linear::PfSmallTile;

// One int4 linear through linear_prompt_int4 at tile `t`: C [pad(M, 8 NA)][N] (fp32 at pitch ldc, or
// with `silu` bf16 x [..][N / 2] at pitch ldc = ldx) = A [M][K] (pitch lda) x the weight
// (`qw` / `scales` in loader layout `layout`: 0 GPTQ-native with its f16 scales, 1 tiled with
// them inside). Rows [M, pad(M, 8 NA)) are computed and never read - the caller's buffers hold
// them. With SiLU and NB1, adjacent gate/up sub-groups exchange gate bf16 through SLM in one
// launch (A8, S2/S4, layout 0), then up writes the same final bf16 x as the paired epilogue.
// N % t.cols(), K % 64 and the 2D block-IO rules are its contract: callers pass shapes from the model's descriptor
// and buffers from the scratch planner, so a violation is a bug, not an input.
void gemm_q4(Context& cx, KernelCache& kc, const PfSmallTile& t, uint32_t layout, bool silu, uint32_t M,
             uint32_t K, uint32_t N, const uint16_t* A, uint32_t lda, const void* qw, const void* scales,
             void* C, uint32_t ldc)
  pre(M > 0 && N > 0)
  pre(layout == 0 || layout == 1)
  pre(layout == 1 || scales != nullptr)   // a layout-0 weight carries its scales
  pre(K % 64 == 0)
  pre(N % t.cols() == 0)
  pre(lda >= K && ldc >= (silu ? N / 2 : N))
  pre((lda * 2) % 16 == 0 && (size_t(ldc) * (silu ? 2 : 4)) % 16 == 0 && (N * 4) % 16 == 0);   // 16-byte pitches

// Launch linear_prompt_bf16 (src/kernels/linear/prompt_bf16.cl) on cx's list for the LOGICAL problem `b`.
// M is padded to 256 here; so is N when transB (the untransposed shapes, a 1024-column slab
// and P·V's N = 256, are already multiples). The padded rows and columns are computed and
// never read -- the CALLER guarantees they lie inside its buffers.
// Its contract is every 2D block-IO rule the kernel header states: K % 32, 64-byte bases (per batch),
// 16-byte pitches, leading dimensions that cover the matrix. An untransposed L = 1 problem whose
// M has a pf_small_tile runs linear_prompt_bf16_short instead, over pad(M, 8 NA) rows only.
// `raster` (untransposed only): linear_prompt_bf16_T0_R, the work-groups numbered N-fastest -
// the same tiles, bit-identical; linear_l0's walk takes it for chunks wider than 2048 rows.
// `bf16_c`: C holds bf16 (rne of each fp32 sum; `ldc` in bf16 elements) - linear_prompt_bf16_T0_B16, an untransposed
// L = 1 problem of more than kPfSmallMaxRows rows only (the dense hybrid's qkv||z, linear_l0's `bf16_out`).
// `small_max`: pf_small_tile's `max_rows`.
void gemm_l0(Context& cx, KernelCache& kc, const GemmBatch& b, const uint16_t* A,
             const uint16_t* B, float* C, bool transB, bool raster = false, bool bf16_c = false,
             uint32_t small_max = kPfSmallMaxRows)
  pre(b.M > 0 && b.N > 0 && b.L > 0)
  pre(!bf16_c || (!transB && b.L == 1 && b.M > kPfSmallMaxRows))
  pre(!(raster && transB))   // the N-fastest order is built untransposed only
  pre(b.K >= 32 && b.K % 32 == 0)
  pre(b.lda >= b.K)
  pre((b.lda * 2) % 16 == 0 && (b.ldb * 2) % 16 == 0 && (b.ldc * (bf16_c ? 2 : 4)) % 16 == 0);   // 16-byte pitches

// The same GEMM with `residual_prompt_silu_mul`'s chain fused into the
// epilogue. `b` describes ONE 1024-column slab of gate||up (L = 1, B is [K][N]),
// `X` is the x row base for that slab -- x + n0/2, since a 32-column gate||up
// block becomes 16 x columns -- and `ldx` is the whole x row pitch (17408), NOT
// the slab's. `b.ldc` is ignored: no fp32 C exists. The slab's GLOBAL column
// base must be a multiple of 32 or the gate/up parity the kernel assumes flips;
// `linear_l0_silu` walks 1024-column slabs; the one-pass model passes gate||up's whole N in one. `raster` and `small_max` as
// gemm_l0's.
void gemm_l0_silu(Context& cx, KernelCache& kc, const GemmBatch& b, const uint16_t* A,
                  const uint16_t* B, uint16_t* X, uint32_t ldx, bool raster = false,
                  uint32_t small_max = kPfSmallMaxRows)
  pre(b.M > 0 && b.N > 0)
  pre(b.L == 1)   // one gate||up slab
  pre(b.K >= 32 && b.K % 32 == 0)
  pre(b.N % kPfGemmTile == 0)
  pre(b.lda >= b.K && b.ldb >= b.N)
  // Two columns of C collapse into one of x, so the slab covers N/2 x columns
  // and the row pitch must reach past them; the caller passes the WHOLE row.
  pre(ldx >= b.N / 2)
  pre((b.lda * 2) % 16 == 0 && (b.ldb * 2) % 16 == 0 && (size_t(ldx) * 2) % 16 == 0);   // 16-byte pitches

// a bf16 GEMV weight in linear_step_bf16's tiled layout, N rows of K (a MoE router, the
// GDN a||b), as a dense GEMM. route_slab launches linear_prompt_rows_bf16_wide_slab: the weight re-laid into `slab`, bf16 [K][P],
// P = kernels::linear::pf_route_slab_pitch(N), columns past N zero. tiled_gemm runs C rows of A [C][K] against a
// slab into out fp32 [rows][P] at pitch P - rows pad256(C), or the short-chunk tile's: the caller's buffers hold
// them; rows >= C and columns >= N are computed and never read.
void route_slab(Context& cx, KernelCache& kc, const void* w, uint32_t N, uint32_t K, uint16_t* slab)
  pre(K % 8 == 0);   // whole 8-k groups
void tiled_gemm(Context& cx, KernelCache& kc, const uint16_t* slab, uint32_t N, uint32_t K, const uint16_t* A,
                uint32_t C, float* out);

}  // namespace mqb::prefill
