#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/weights.h"
#include "mqb/prefill/int8_sizes.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/fp32_operands.h"
#include "mqb/prefill/kernels.h"

// int8 prefill linears, the h8 path (stages T1-T2): x' = x R_K per token in int8,
// W' = per-channel int8 of (W R_K) built per 1024-column slab, i8 x i8 GEMM,
// y = acc * xs[m] * ws[n]. The kernels are src/kernels/linear/prompt_int8.cl.
namespace mqb::prefill {

// Everything the int8 path owns beyond a model's prompt scratch: per-K signs, per-linear
// column scales (built on first use of a weight, one GPU pass), int8 scratch.
class Int8State {
 public:
  // `max_k`: the largest int4 linear K the scratch must hold - the model's MLP
  // intermediate (down's K), rounded to 1024: 17408 on one card, 9216 under TP.
  // `chunk_cap`: the rows of xq / xs - the session's prefill chunk cap, 2048 or 4096 (the host-expert MoE: up to 16384).
  // `f32_rows`: also the fp32 SwiGLU rows down's quantiser reads (int8_f32_rows_bytes; the dense hybrid under
  // fp32_down()).
  Int8State(l0::Context& ctx, uint32_t max_k, uint32_t chunk_cap, bool f32_rows = false);
  // ws/inv for this weight, computed on first call (linear_prompt_int8_colmax + host
  // finish), cached by the weight's device address. The first call waits on
  // cx, so it must run outside any recorded chunk (every
  // linear is asked for before the first one).
  const std::pair<l0::Mem, l0::Mem>& scales(Context& cx, KernelCache& kc,
                                            const mqb::blocks::Matrix& w);
  const l0::Mem& signs_f32(uint32_t K);    // [K] +-1
  const l0::Mem& sign_bits(uint32_t K);    // [K/32]
  l0::Mem& xq();                           // int8 [chunk_cap][max_k]
  l0::Mem& xs();                           // fp32 [chunk_cap]
  // Where a `quantised` linear reads its rows: xq / xs, or rows the caller holds elsewhere, int8 at the linear's K a
  // row and a scale a row (two cards: a chunk's normed rows, a part of them written by the other card). Null: xq / xs.
  void read_rows(const void* rows, const void* scales) { rows_ = rows, row_scales_ = scales; }
  const void* rows() { return rows_ ? rows_ : xq_.ptr(); }
  const void* row_scales() { return row_scales_ ? row_scales_ : xs_.ptr(); }
  l0::Mem& w8_slab();                      // u32 [max_k/4][1024]
  float* f32_rows();                       // fp32 [chunk_cap][max_k], null without them
  size_t bytes() const;
  // A weight's int8 slabs held for the session in the device memory the plan leaves free: make_resident requantises
  // every slab of the walk once (its own linear_prompt_int8_requant, slab n0 at byte Kq x n0, [Kq / 4][slab width] u32 as
  // w8_slab), and the walk reads them instead of requantising each chunk. resident(w): null when none was made.
  void make_resident(Context& cx, KernelCache& kc, const mqb::blocks::Matrix& w);
  const l0::Mem* resident(const void* w) const;
  static size_t resident_bytes(uint32_t K, uint32_t N);   // Kq x N
  size_t resident_bytes() const;                               // all made

  uint32_t max_k() const { return max_k_; }
  uint32_t chunk_cap() const { return chunk_cap_; }

 private:
  l0::Context& ctx_;
  uint32_t max_k_;
  uint32_t chunk_cap_;
  l0::CmdList imm_;
  l0::Mem xq_, xs_, w8_;
  const void *rows_ = nullptr, *row_scales_ = nullptr;
  std::unique_ptr<l0::Mem> f32_;
  std::map<uint32_t, l0::Mem> signs_, bits_;
  std::map<const void*, std::pair<l0::Mem, l0::Mem>> scales_;
  std::map<const void*, l0::Mem> resident_;
};

// What a linear reads of its model's scratch: the rows a chunk may have, and where the partials go.
struct LinearRows {
  uint32_t rows = 0;
  float* partials = nullptr;
  size_t partial_bytes = 0;
};

// linear_l0's contract (fp32 [pad256(M)][N]) on the h8 path; null out selects partials. `resid`: linear_l0's
// residual fold (any M; linear_prompt_int8_RES). `bf16_out`: partials get bf16 [pad256(M)][N], rne of each fp32 value
// (linear_prompt_int8_B16), as linear_l0's `bf16_out`. `quantised`: no quantiser - x's rows are in q.xq() / q.xs() already
// (the GDN head's delta_prompt_head_quant), K whole rotation blocks. `xf`: x's rows are fp32 there (fp32_operands(): the
// SwiGLU rows linear_i8_silu's `out_f32` holds), quantised by linear_prompt_int8_quant's fp32 form; x is not read.
void linear_i8(Context& cx, KernelCache& kc, const LinearRows& s, Int8State& q,
               const mqb::blocks::Matrix& w, const uint16_t* x, uint32_t M, float* out = nullptr,
               uint16_t* resid = nullptr, bool bf16_out = false, bool quantised = false, const float* xf = nullptr);
// linear_l0_silu's contract (bf16 out [pad256(M)][N/2] at pitch ldx, partials untouched). `quantised`: as
// linear_i8's (the post-attention norm's residual_prompt_fold_norm_quant wrote the rows).
// `out_f32`: the epilogue writes fp32 rows there instead (fp32_operands(), pitch ldx floats); `out` is not written.
void linear_i8_silu(Context& cx, KernelCache& kc, const LinearRows& s, Int8State& q,
                    const mqb::blocks::Matrix& w, const uint16_t* x, uint32_t M,
                    uint16_t* out, uint32_t ldx, bool quantised = false, float* out_f32 = nullptr);
// 1 + 2 x the walk's slabs: as many 1024-column slabs a launch pair as the [max_k / 4][1024] w8 slab holds at K.
size_t linear_i8_launches(const blocks::GemvShape& sh, uint32_t max_k);

}  // namespace mqb::prefill
