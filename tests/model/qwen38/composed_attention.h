#pragma once
// The composed prompt attention, the reference that the flash attention is graded against (attn_chunk_test,
// probe_flash_attn): two GEMMs and one softmax for each kv head and the q heads that share it.
//
//   S = Q K^T      linear_prompt_bf16, the kv head's cache rows read by all its q heads (transB, strideB 0)
//   P = softmax(S) attention_prompt_composed_softmax
//   O = P V        linear_prompt_bf16
//
// It writes `s.pf_o` as the flash attention does: fp32 [q heads][rows][256] with rows = attn_rows(C). bf16 cache rows in
// order, no table of pages.
#include <algorithm>
#include <cstdint>
#include <stdckdint.h>
#include <stdexcept>
#include <string>

#include "kernels/attention/kernels.h"
#include "model/qwen38/attn.h"
#include "model/qwen38/buffers.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/gemm.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/profile.h"

namespace composed {

// QK^T is issued in blocks of this many rows, each over the columns its last row can reach.
inline uint32_t row_blocks(uint32_t C) { return model::q38::attn_rows(C) / mqb::prefill::kPfGemmTile; }
// a kv head's GEMMs over the row blocks, the softmax and P V
inline size_t launches(const model::ModelDesc& d, uint32_t C) { return size_t(d.fa_kv_heads) * (2 + size_t(row_blocks(C))); }

inline void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("composed::attn_chunk: " + what);
}

inline void attn_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s,
                       uint32_t pos, uint32_t C, const uint16_t* q, const uint16_t* kv_k, const uint16_t* kv_v) {
  using namespace mqb::prefill;
  constexpr uint32_t kHeadDim = model::q38::attn::kHeadDim;
  require(C > 0 && C <= s.chunk_cap(), "C = " + std::to_string(C) + " is outside the scratch's chunk cap");
  const uint32_t q_heads = s.desc().fa_q_heads, kv_heads = s.desc().fa_kv_heads, group = s.s_heads();
  const size_t q_row = size_t(q_heads) * kHeadDim, kv_row = size_t(kv_heads) * kHeadDim;
  const uint32_t depth = pos + C;
  // The depth pads to linear_prompt_bf16's 256 tile; the rounded-up width is what both GEMMs use. `attention_prompt_composed_softmax` writes an
  // exact +0.0 in columns [depth, npad) and never reads a score there, so unwritten cache rows cannot reach a number.
  const uint32_t rows = model::q38::attn_rows(C);
  const uint32_t npad = pad256(depth);
  require(npad <= s.max_len, "the padding of depth " + std::to_string(depth) + " exceeds max_len " +
                                 std::to_string(s.max_len));
  require(s.max_len % 256 == 0, "the L0 backend needs max_len % 256 == 0");
  const uint32_t ld = s.max_len;                       // pf_s / pf_p row pitch
  const size_t stride_l = size_t(rows) * ld;           // one head slot of pf_s / pf_p
  // attention_prompt_composed_softmax takes the head-slot stride as a uint32 argument (below): a chunk of
  // `rows` rows at this max_len must keep it under 2^32 elements, or the softmax would
  // index a wrapped stride. The composed path is diagnostic only; refuse, don't wrap.
  uint32_t stride_arg = 0;
  require(!ckd_mul(&stride_arg, rows, ld), "the pf_s / pf_p head stride rows x max_len = " + std::to_string(rows) +
                                      " x " + std::to_string(ld) + " = " + std::to_string(stride_l) +
                                      " exceeds the softmax's uint32 argument; use a smaller chunk or max_len");
  const size_t stride_h = size_t(rows) * kHeadDim;     // one q-head of pf_o
  // the score scratch is lazy -- allocated here, on the first composed call.
  l0::Mem& pf_s = s.pf_s_buffer();
  l0::Mem& pf_p = s.pf_p_buffer();
  contract_assert(pf_s.size() >= size_t(group) * stride_l * sizeof(float));
  contract_assert(pf_p.size() >= size_t(group) * stride_l * sizeof(uint16_t));
  contract_assert(s.pf_o.size() >= size_t(q_heads) * stride_h * sizeof(float));
  float* S = pf_s.as<float>();
  uint16_t* P = pf_p.as<uint16_t>();
  float* O = s.pf_o.as<float>();

  // Row `m`
  // is the query at absolute position `pos + m`, so the causal bound puts every
  // score it can use in columns [0, pos + m]. One GEMM of N = `npad` therefore
  // computes, on the second chunk, roughly half its columns for the mask to
  // discard. The rows are issued in blocks of `kPfGemmTile` instead, block b
  // covering [r0, r1) with `N_b = pad256(pos + r1)` -- the causal limit of its
  // LAST row, rounded up to the tile linear_prompt_bf16 already works in.
  //
  // **QK^T only; P·V stays whole.** P·V's N axis is ONE
  // 256-wide tile (`kHeadDim`), so its whole grid is (M/256, 1, 6) = 48
  // workgroups; blocking M to 256 would leave (1, 1, 6) = 6 workgroups per launch and
  // most of the card idle.
  // QK^T's N axis is `npad`/256 = 8..16 tiles, so a blocked launch still carries
  // 48-96 workgroups.
  //
  // **Bitwise identity, and where it comes from.** Each QK^T output column is an
  // independent dot product, so dropping columns changes no surviving one, and
  // the dropped ones are never READ: `attention_prompt_composed_softmax`'s pass 1 (max) and pass
  // 2 (sum) both scan `j < nvalid = pos + m + 1` and nothing past it, and its
  // pass 3 stores an exact +0.0 in [nvalid, npad) without reading `s` there.
  // Every row of block b has `nvalid <= pos + r1 <= N_b`, so the columns the
  // block does not compute are exactly the columns no pass touches -- they
  // hold a stale `pf_s` value, which is not reachable. `p` is still written over all of [0, npad),
  // so P·V below contracts the same operands as an unblocked walk.
  const uint32_t blocks = row_blocks(C);
  for (uint32_t j = 0; j < kv_heads; ++j) {
    // S[l][m][n] = q_l[m] . k[n], the `group` q-heads of kv group j against its K cache rows,
    // read in place (transB). N is the padded causal depth; the softmax reads only [0, pos+m].
    const uint16_t* qj = q + size_t(j) * group * kHeadDim;
    const uint16_t* kj = kv_k + size_t(j) * kHeadDim;
    for (uint32_t b = 0; b < blocks; ++b) {
      const uint32_t r0 = b * kPfGemmTile, r1 = std::min(r0 + kPfGemmTile, C);
      GemmBatch qk{};
      qk.M = r1 - r0;  qk.K = kHeadDim;  qk.N = std::min(npad, pad256(pos + r1));
      qk.L = group;
      qk.lda = q_row;  qk.ldb = kv_row;  qk.ldc = ld;
      qk.strideA = kHeadDim;  qk.strideB = 0;  qk.strideC = stride_l;
      gemm_l0(cx, kc, qk, qj + size_t(r0) * q_row, kj, S + size_t(r0) * ld, /*transB=*/true);
    }
    // Diagnostic only; the timed path has no wait here. One wait for the whole
    // block loop, so the phase keeps its meaning and gains no perturbation:
    // `take_launch_metrics` drains every block's GPU time into this row.
    profile_wait(cx, Phase::kAttnQk);

    // Unchanged, and deliberately so: the softmax sees the whole chunk at once,
    // reads only the causal prefix of each row, and zero-fills to `npad`.
    cx.launch(kc(kernels::attention::pf_attn_variant(q_heads, kv_heads), "attention_prompt_composed_softmax"), C, group, 1,
              {PtrArg(S), PtrArg(P), arg_val(pos), arg_val(npad), arg_val(ld),
               arg_val(stride_arg)});
    profile_wait(cx, Phase::kAttnSm);

    // O[l][m][d] = sum_n P[l][m][n] . v[n][j][d]; K is the padded depth, whose extra P columns
    // the softmax wrote as exact +0.0 (invariant on the KV rows they multiply).
    // ONE launch -- see the occupancy measurement above.
    GemmBatch pv{};
    pv.M = C;  pv.K = npad;  pv.N = kHeadDim;  pv.L = group;
    pv.lda = ld;  pv.ldb = kv_row;  pv.ldc = kHeadDim;
    pv.strideA = stride_l;  pv.strideB = 0;  pv.strideC = stride_h;
    const uint16_t* vj = kv_v + size_t(j) * kHeadDim;
    float* oj = O + size_t(j) * group * stride_h;
    gemm_l0(cx, kc, pv, P, vj, oj, /*transB=*/false);
    profile_wait(cx, Phase::kAttnPv);
  }
}

}  // namespace composed
