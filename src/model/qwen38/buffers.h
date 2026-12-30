#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <vector>
#include "l0/context.h"
#include "l0/memory.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/prefill/int8.h"

namespace l0 {
class CmdList;
}

namespace model::q38 {

// The allocations, by how long they live:
//
//   PersistentBuffers  everything that survives a token boundary, shared by the decode lists and the prompt pass
//   DecodeScratch      a step's scratch
//   PrefillScratch     a prompt chunk's scratch, allocated at the first prompt
//   MtpBuffers         the drafting head's
//
// The sizes come from model/qwen38/buffer_sizes.h: each struct inherits its constants and a static `sizes(max_len, desc)`
// from a `*Dims` base there, and its constructor allocates exactly what `sizes()` returns, the one formula the memory plan
// adds up before anything is allocated.

// Everything that survives a token boundary. Layouts are decode's, unchanged.
// kConvRing = 32 (ring depth >= M + 3; 32 now): PersistentDims.
struct PersistentBuffers : PersistentDims {
  // per-layer state is sized from the model descriptor (gdn_layers,
  // fa_layers); there is no default - a caller has to say which model.
  // `kv` is the KV cache's form (`--kv-cache`); kv_k / kv_v are laid out by
  // `kv_lay` (model/qwen38/buffer_sizes.h KvLayout).
  // `control_kind`: the Control's memory (shared; tensor parallel: device memory with a host copy)
  PersistentBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                    mqb::mnemosyne::KvCache kv = mqb::mnemosyne::default_kv_cache(), l0::MemKind control_kind = l0::MemKind::Shared);

  l0::Mem control;        // shared (tp: device), sizeof(Control)
  // the widths are the descriptor's; the brackets give the dense hybrid's.
  l0::Mem gdn_state;      // fp32 [gdn_layers][v-heads 48][128 k][128 v] = 150.99 MB (the dense hybrid: 48)
  l0::Mem conv_ring;      // bf16 [gdn_layers][16][conv dim 10240]       = 15.73 MB (the dense hybrid)
  l0::Mem kv_k, kv_v;     // bf16 [fa_layers][max_len][kv-heads 4][256] each = 536.87 MB each @16384 (the dense hybrid: 16)
                          // int8: [fa_layers][max_len][4][256] int8 + [fa_layers][max_len][4] fp16
  uint32_t max_len;
  KvLayout kv_lay;        // the form and the layout of kv_k / kv_v (fa_layers layers)

  size_t bytes() const;
  // The five fills of a reset, in the order the constructor does
  // them. It is one place, so "reset writes exactly what construction wrote"
  // is a property of the code rather than of two lists agreeing.
  // the KV only at positions [0, kv_end) of every layer (and at int8 their
  // scales) - a reset passes the positions written since the last zero; the
  // rest is still zero, so the bytes match a whole fill.
  void zero(l0::CmdList& imm, uint32_t kv_end = UINT32_MAX);
};

// Decode's per-step scratch. Field names, sizes and allocation order unchanged.
struct DecodeScratch : DecodeScratchDims {
  // kM, kAttnBlock, kAttnV2Blocks and kNormGroups - each with the measurement that
  // chose it - are DecodeScratchDims's (model/qwen38/buffer_sizes.h).
  DecodeScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, uint32_t rows = kWideM);

  // hidden, head counts and widths are the descriptor's (the dense hybrid in brackets).
  l0::Mem resid;          // bf16 [M][hidden 5120]
  l0::Mem x;              // bf16 [M][max(intermediate, 2 x hidden)]  (prep output; the dense hybrid 17408)
  l0::Mem partials;       // fp32 [max S][M][max N] (the dense hybrid [8][M][34816]) = 8.91 MB
  l0::Mem ab_out;         // fp32 [M][128]    (a||b GEMV output, S=1)
  l0::Mem norm_sumsq;     // fp32 [kNormGroups][M] (residual_step_fold -> residual_step_norm)
  l0::Mem gdn_o;          // fp32 [M][48][128] (delta_step output, pre gated-norm)
  l0::Mem attn_q;         // fp32 [M][24][256] (post norm+rope)
  l0::Mem attn_gate;      // fp32 [M][24][256]
  l0::Mem attn_part;      // fp32 [24][max_len/kAttnBlock][M][258] (m, l, acc[256]) = 50.72 MB @16384
  l0::Mem attn_out;       // bf16 [M][6144]
  l0::Mem logits;         // fp32 [M][248320] = 7.95 MB
  l0::Mem argmax_part;    // fp32+idx pairs, stage-1 output: [M][243][2]

  size_t bytes() const;
};

// The prefill path's per-chunk scratch. Every size is derived from
// the family's constants, the model descriptor, the chunk cap and `max_len`; the totals are
// pinned by tests/model/qwen38/buffers_test.cc with the arithmetic spelled out there.
//
// **the chunk cap (`kC` below, `chunk_cap()`) is a session value**, PrefillScratchDims::rows of the width the start settled
// (the settings' prompt.cut, mqb/serve/family_copy.h).
//
// The composed attention path (QKᵀ GEMM + causal softmax + PV GEMM) has six fields: `pf_q`, `attention_prompt_composed`,
// `pf_s`, `pf_p`, `pf_o`, `pf_rowsum`.
struct PrefillScratch : PrefillScratchDims {
  // kRowsLeast, kRowsMost, kGdnChunk = 64 and kNormGroups: PrefillScratchDims. `kC` in the comments below is this scratch's chunk_cap().

  // `kv8_len`: the most positions one
  // sequence holds - the pool's per-request cap; 0 = max_len (one sequence, and the two-card pipeline).
  PrefillScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, uint32_t chunk_cap,
                 uint32_t kv8_len = 0);

  l0::Mem ids;          // uint32 [kC], Host  - embedding_prompt's input
  l0::Mem resid;        // bf16 [kC][5120]
  l0::Mem x;            // bf16 [kC][max(intermediate, 2 x hidden)]  (the dense hybrid 17408)
  l0::Mem partials;     // fp32 [kC][max int4 N]    (R1: one S = 1 rectangle; the dense hybrid 34816)
  l0::Mem ab_out;       // fp32 [kC][128]
  l0::Mem norm_sumsq;   // fp32 [kNormGroups][kC]
  l0::Mem gdn_o;        // fp32 [kC][48][128]
  l0::Mem mixer_out;    // bf16 [kC][6144]    (out_proj / o_proj input, R2)
  l0::Mem logits;       // fp32 [1][248320]   (last position only)
  l0::Mem argmax_part;  // fp32 [1][243][2]
  // the recurrent layer's own scratch (mqb::blocks::PromptDelta)
  l0::Mem gdn_xb;       // bf16 [kC][10240]  conv+SiLU, then l2normed in place
  l0::Mem gdn_seed;     // bf16 [3][10240]   the ring's last 3 positions
  l0::Mem gdn_g;        // fp32 [kC][48]     the intra-chunk cumulative gate
  l0::Mem gdn_beta;     // fp32 [kC][48]
  l0::Mem gdn_A2;       // fp32 [kC/kGdnChunk][48][64][64] in size; holds the packed hi / lo
                        // bf16 words (2,560 uints per tile, mqb/prefill/gdn_a2_pack.h)
  l0::Mem gdn_w, gdn_u; // bf16 [kC][48][128] each
  // composed attention (fields, allocated here)
  l0::Mem pf_q;         // bf16 [kC][24][256]  RoPE'd queries
  l0::Mem pf_attn;      // bf16 [kC][24][256]  attn_chunk's output, pre-gate
  // pf_s / pf_p (the composed path's S and P, [s_heads()][kC][max_len]) are lazy since
  // pf_s_buffer() / pf_p_buffer() below.
  l0::Mem pf_o;         // fp32 [24][kC][256]           O = PV, all heads
  l0::Mem pf_rowsum;    // fp32 [24][kC]
  uint32_t max_len;
  // The positions kv8_raw_buffer() holds, K's then V's at k + kv8_len x kv-heads x 256, and the depth pf_split_buffer()
  // holds the spans of. One sequence prefills at a time and its rows are slot-relative (kv_base apart), so with several
  // sequences it is the per-request cap, not max_len (the pool's positions).
  uint32_t kv8_len;
  // l0-int8: the int8 linears in chunks of every size, so that a row rounds alike whatever chunk it lies in
  // (prefill/step.h dense_mlp_backend).
  bool int8_every_chunk = false;

  // The most rows a chunk may have in this scratch: every per-chunk buffer above
  // has this many. Every site that bounds a chunk asks it.
  uint32_t chunk_cap() const { return chunk_cap_; }
  // ... as the int8 linears take it (mqb/prefill/int8.h).
  mqb::prefill::LinearRows linear_rows() const { return {chunk_cap_, partials.as<float>(), partials.size()}; }
  size_t bytes() const;
  // The model this scratch was sized for (its widths are the descriptor's).
  const model::ModelDesc& desc() const { return *desc_; }
  // Heads that share one QKᵀ / softmax launch on the composed attention path:
  // one GQA group (6 on the dense hybrid: ModelDesc::fa_gqa). A tile spanning
  // a group boundary would need two B pointers in one batched launch, which is
  // why it is the group and not A14's illustrative 4 ("The
  // head tile Lh").
  uint32_t s_heads() const { return desc_->fa_gqa(); }
  // What `attn_chunk` divides by to pick its head tile at the actual depth
  // One accessor, so the rule reads the
  // allocation instead of a second copy of the constant.
  // 0 until the composed path has run.
  size_t pf_s_bytes() const { return pf_s ? pf_s->size() : 0; }

  // the l0 backend's expansion, allocated on first use (pattern one
  // level down) so a session pays only for the backend it runs.
  l0::Mem& slab_buffer();      // L0: bf16 [widest int4 K][1024] (the dense hybrid 35,651,584 B = 17408*1024*2)
  // the composed attention's score scratch, allocated on the first
  // composed `attn_chunk` (tests/model/qwen38/composed_attention.h, the tests' reference). The
  // flash path never touches them; int8 flash uses its smaller kv8_raw_buffer instead.
  l0::Mem& pf_s_buffer();      // fp32 [s_heads()][kC][max_len]  S = QK^T
  l0::Mem& pf_p_buffer();      // bf16 [s_heads()][kC][max_len]  P = softmax(S)
  l0::Mem& kv8_raw_buffer();   // bf16 [2][kv8_len][4][256], exact int8 values, scales applied by flash
                               // (a tp card's l0-int8 split chunk, its own rows as their rotated bf16)
  // the split flash's span partials (prefill/attn.cc spans_of): every span of a chunk of at most kSplitMaxRows rows
  // at most kv8_len deep, so the split never turns off for room.
  l0::Mem& pf_split_buffer();
  // weight `w`'s linear_prompt_bf16 B slab, `bytes` long, allocated on the first call (`fresh` true:
  // the caller fills it - prefill::tiled_slab) and kept for the session; route_slab_bytes counts them.
  l0::Mem& gemm_slab(const void* w, size_t bytes, bool& fresh);
  size_t lazy_bytes() const;
  // weight `w`'s bf16 slabs held for the session in the device memory the plan leaves free (linear_l0's walk,
  // [N / 1024][K][1024]: it reads them in place of each chunk's dequant), null when none was made.
  // make_resident_slabs allocates them (prefill::make_resident_l0 fills them).
  const l0::Mem* resident_slabs(const void* w) const;
  l0::Mem& make_resident_slabs(const void* w, size_t bytes);
  size_t resident_bytes() const;
  // The lazy allocations (PrefillLazySizes' names), null until their accessor above makes them. Public so the
  // reflected walks reach them; the accessors are the way in.
  std::unique_ptr<l0::Mem> slab, pf_s, pf_p, kv8_raw, pf_split;

 private:
  l0::Context* ctx_;
  const model::ModelDesc* desc_;
  uint32_t chunk_cap_;
  [[=mqb::blocks::gpu_state::Outside("one slab per weight, made on first use: route_slab_bytes counts them")]]
  std::map<const void*, l0::Mem> gemm_slabs_;
  [[=mqb::blocks::gpu_state::Outside("the plan's spare memory, made by the engine after the plan: resident_bytes counts them")]]
  std::map<const void*, l0::Mem> resident_;
};

// the MTP head's state, allocated ONLY when the model carries the
// head (model::q38::Weights::step_head); an engine without it allocates none of this.
//
//   hctl       the head's own `Control` block (shared): its embedding_step, attention and
//              argmax kernels read pos / n_active / cur_token from here, so the head runs
//              at its own position (t for the pair (h_t, x[t+1])) and its argmax chains
//              the drafts (cur_token <- draft, pos += 1) with the main kernels unchanged.
//   kv_k/kv_v  the head's own KV cache, bf16 [max_len][4][256] each (the 17th KV layer).
//   hh         bf16 [kM + 1][5120]: row 0 = h_{pos-1}, the main model's post-final-norm
//              hidden at the last consumed position; rows 1..M = the verify rows' hidden.
//   dh         bf16 [5120]: the draft chain's hidden (the head's own post-mtp.norm output).
//   logits     fp32 [kMaxK][kVocab]: draft i's logits (q_i for the host sampler).
struct MtpBuffers : MtpDims {
  // `kv`: the head's KV is in the main cache's form - one layer of KvLayout.
  // `seqs`, `shared`: the requests and the rows of their shared lists, which hh holds too (MtpDims::sizes).
  MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, mqb::mnemosyne::KvCache kv = mqb::mnemosyne::default_kv_cache(),
             uint32_t seqs = 1, uint32_t shared = 0);
  // a tensor-parallel card's (MtpDims::tp_sizes): the head's KV layer at the whole head's; `seqs` and `shared` as
  // above.
  MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& card, const model::ModelDesc& head,
             mqb::mnemosyne::KvCache kv, uint32_t seqs = 1, uint32_t shared = 0);

  l0::Mem hctl;
  l0::Mem kv_k, kv_v;
  l0::Mem hh;
  l0::Mem dh;
  l0::Mem logits;
  uint32_t max_len;
  KvLayout kv_lay;   // the head's kv_k / kv_v: one layer, the engine's form

  size_t bytes() const;
  // What a reset zeroes when MTP is on (all of it: the head's KV rows are
  // only ever read after being written, but a reset session must not depend on it).
  // kv_end as PersistentBuffers::zero's.
  void zero(l0::CmdList& imm, uint32_t kv_end = UINT32_MAX);

 private:
  MtpBuffers(l0::Context& ctx, uint32_t max_len, const MtpSizes& s,
             const KvLayout& kv);   // the delegate
};

// each group holds exactly one allocation of each of its sizes struct's members (by name), so bytes() and
// zero() walk the annotations (mqb/blocks/gpu_state.h) and a buffer outside the plan does not compile.
static_assert(mqb::blocks::gpu_state::buffers_problem<l0::Mem, PersistentBuffers, PersistentSizes>().empty(),
              mqb::blocks::gpu_state::buffers_problem<l0::Mem, PersistentBuffers, PersistentSizes>());
static_assert(mqb::blocks::gpu_state::buffers_problem<l0::Mem, DecodeScratch, DecodeScratchSizes>().empty(),
              mqb::blocks::gpu_state::buffers_problem<l0::Mem, DecodeScratch, DecodeScratchSizes>());
static_assert(mqb::blocks::gpu_state::buffers_problem<l0::Mem, MtpBuffers, MtpSizes>().empty(),
              mqb::blocks::gpu_state::buffers_problem<l0::Mem, MtpBuffers, MtpSizes>());
static_assert(mqb::blocks::gpu_state::buffers_problem<l0::Mem, PrefillScratch, PrefillLazySizes, PrefillScratchSizes>().empty(),
              mqb::blocks::gpu_state::buffers_problem<l0::Mem, PrefillScratch, PrefillLazySizes, PrefillScratchSizes>());

}  // namespace model::q38
