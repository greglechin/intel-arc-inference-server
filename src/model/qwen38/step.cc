#include "model/qwen38/step.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/cards/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "l0/launches.h"
#include "mqb/blocks/delta_block.h"
#include "model/qwen38/qwen35.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/blocks/embedding.h"
#include "mqb/blocks/linear.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"
#include "model/qwen38/attn.h"
#include "mqb/prefill/block_calls.h"
#include "model/qwen38/gdn.h"
#include "mqb/prefill/gdn.h"
#include "mqb/prefill/gemm.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/int8.h"
#include "model/qwen38/linear_l0.h"
#include "mqb/prefill/profile.h"

// The per-chunk walk: a step's order (`record.cc`), at runtime `M` and S = 1, with the int4 GEMVs replaced by the slab
// walk of `linear_l0` or the h8 walk; the embedding, the attention and the recurrent layer are the shared blocks'
// (blocks/). Every launch is on the one in-order Level Zero list; the timed path has no host wait inside a chunk.
namespace model::q38 {
namespace {

using model::q38::matrix;
using model::q38::Weights;
using mqb::blocks::LinearId;
using model::Qwen35;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("model::q38::Step: " + what);
}

const void* at_const(const l0::Mem& m, size_t off) {
  return static_cast<const uint8_t*>(m.ptr()) + off;
}

// One int4 linear on the prefill path -- THE seam. The l0 side is S2's
// slab walk; the l0-int8 side is h8 walk (quantiser, then requant + i8 GEMM per slab).
// `out`: the row-parallel linears' output buffer under tensor parallel (linear_l0's); null is partials.
// The mixer linears run on h8 like the MLP.
// `resid`: the linear folds its sums into the residual in the GEMM's store (resid_in_gemm says when).
// `quantised`: x's rows are the h8 walk's xq / xs already (the GDN head's delta_prompt_head_quant).
void pf_linear(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, uint32_t l, mqb::blocks::LinearId id,
               const uint16_t* x, uint32_t M, mqb::prefill::PrefillBackend backend, mqb::prefill::Int8State* q, float* out = nullptr,
               bool bf16_out = false, uint16_t* resid = nullptr, bool quantised = false, const float* xf = nullptr) {
  const mqb::blocks::Matrix w = m.linear(l, id);
  if (backend == mqb::prefill::PrefillBackend::L0Int8) {
    mqb::prefill::linear_i8(cx, kc, s.linear_rows(), *q, w, x, M, out, resid, bf16_out, quantised, xf);
    return;
  }
  contract_assert(!quantised && !xf);
  contract_assert(resid == nullptr);   // the slab walk keeps partials (resid_in_gemm)
  linear_l0(cx, kc, s, w, x, M, out, bf16_out);
}

// whether row-parallel linear `id` folds its sums into the residual in its GEMM's store - linear_prompt_int8 on the
// h8 path. The slab walk's linear_prompt_bf16 keeps partials: the same fold in its store costs its 64-work-group launches more
// than it saves the norm.
bool resid_in_gemm(const model::ModelDesc&, mqb::blocks::LinearId, mqb::prefill::PrefillBackend backend) {
  return backend == mqb::prefill::PrefillBackend::L0Int8;
}
// whether the attention gate writes o_proj's int8 rows on the h8 path (attention_prompt_gate_quant: whole 1024-k rotation blocks,
// four heads of 256 a block); the GDN head always writes out_proj's there
bool gate_had(const model::ModelDesc& d, mqb::prefill::PrefillBackend backend) {
  return backend == mqb::prefill::PrefillBackend::L0Int8 && d.fa_q_heads % 4 == 0;
}

// The res_norm pair at `M` rows. `s_prev` is 0 for layer 0's leading norm --
// nothing has been written into `partials` yet -- and 1 everywhere else, because
// every producer on this path is S = 1.
//
// its two halves are also launched apart: residual_prompt_fold (resid += partials and the norm sums), then
// residual_prompt_norm over the resid and those sums.
void pf_res_fold(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t s_prev,
                 const void* partials, void* resid, uint32_t M) {
  const uint32_t g = model::q38::PrefillScratch::kNormGroups;
  cx.launch(kc(kernels::residual::pf_res_fold_variant(s.desc().hidden, s_prev, g), "residual_prompt_fold"), g, M, 1,
            {mqb::prefill::PtrArg(partials), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(s.norm_sumsq.ptr()), mqb::prefill::arg_val(M)});
}
void pf_norm_finish(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const void* norm_w,
                    void* resid, void* x, uint32_t M) {
  const uint32_t g = model::q38::PrefillScratch::kNormGroups;
  cx.launch(kc(kernels::residual::pf_norm_finish_variant(s.desc().hidden, g, g), "residual_prompt_norm"), g, M, 1,
            {mqb::prefill::PtrArg(s.norm_sumsq.ptr()), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(norm_w), mqb::prefill::PtrArg(x), mqb::prefill::arg_val(M)});
}
// `fused` false: the two launches whatever the model (step_head's one row and step_mtp_kv keep their counts).
void pf_res_norm(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t s_prev,
                 const void* norm_w, const void* partials, void* resid, void* x, uint32_t M,
                 bool fused = true) {
  if (fused) {
    // the pair in one launch (residual/prompt_fused.cl), bitwise; no norm sums written.
    cx.launch(kc(kernels::residual::pf_res_norm_variant(s.desc().hidden, s_prev,
        model::q38::PrefillScratch::kNormGroups), "residual_prompt_fold_norm"),
              1, M, 1, {mqb::prefill::PtrArg(partials), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(norm_w), mqb::prefill::PtrArg(x), mqb::prefill::arg_val(M)});
    mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kNorm);
    return;
  }
  pf_res_fold(cx, kc, s, s_prev, partials, resid, M);
  pf_norm_finish(cx, kc, s, norm_w, resid, x, M);
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kNorm);
}
// residual_prompt_fold_norm on l0-int8 where an int8 linear is the normed rows' only reader (the post-attention norm before
// gate||up): residual_prompt_fold_norm_quant writes the rows' int8 words and scales into q's xq / xs - the bytes linear_prompt_int8_quant makes
// of residual_prompt_fold_norm's x - and no bf16 x. `f32`: its fp32 form rotates and quantises the norm's fp32 value (the input
// norm under fp32_fused_operands(), the post-attention norm under fp32_operands()); `x` (that form only: the input norm
// of a GDN layer, whose a||b reads bf16 rows) also gets residual_prompt_fold_norm's x.
void pf_res_norm_i8(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, mqb::prefill::Int8State& q, uint32_t s_prev,
                    const void* norm_w, uint32_t M, bool f32, void* x = nullptr) {
  const uint32_t H = s.desc().hidden;
  const std::string v = kernels::residual::pf_res_norm_quant_variant(H, s_prev, model::q38::PrefillScratch::kNormGroups);
  if (x) {
    contract_assert(mqb::prefill::fp32_fused_operands());
    cx.launch(kc(kernels::fp32_x_form(v), "residual_prompt_fold_norm_quant"), 1, M, 1,
              {mqb::prefill::PtrArg(s.partials.ptr()), mqb::prefill::PtrArg(s.resid.ptr()), mqb::prefill::PtrArg(norm_w), mqb::prefill::PtrArg(q.signs_f32(H).ptr()),
               mqb::prefill::PtrArg(q.xq().ptr()), mqb::prefill::PtrArg(q.xs().ptr()), mqb::prefill::PtrArg(x), mqb::prefill::arg_val(M)});
  } else {
    cx.launch(kc(kernels::fp32_form(v, f32), "residual_prompt_fold_norm_quant"), 1, M, 1,
              {mqb::prefill::PtrArg(s.partials.ptr()), mqb::prefill::PtrArg(s.resid.ptr()), mqb::prefill::PtrArg(norm_w), mqb::prefill::PtrArg(q.signs_f32(H).ptr()),
               mqb::prefill::PtrArg(q.xq().ptr()), mqb::prefill::PtrArg(q.xs().ptr()), mqb::prefill::arg_val(M)});
  }
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kNorm);
}

// One run of the walk (step_pass's PassRun), its state, ring and KV range resolved: a sequence slot's (step.h,
// PrefillSlot), the buffers' own otherwise; a paged slot's layers are the whole cache, its rows found through its page
// table (kv_base moves no pointer then).
struct WalkRun {
  uint32_t row0, rows, pos;
  void* ctrl;
  uint8_t* gdn_base;
  uint8_t* ring_base;
  uint32_t kv_base;
  const void* pages;
  const PrefillTaps* taps;
  const uint32_t* rpos;   // the run's rotary positions (qwen_vision::ChunkRows::pos3), or null
  const std::function<void(uint32_t)>* state_at;   // PassRun::state_at
};
WalkRun walk_run(const PassRun& r, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem) {
  const PrefillSlot* slot = r.slot;
  const void* const pages = slot ? slot->pages : nullptr;
  return {r.row0,
          r.rows,
          r.pos,
          r.ctrl,
          static_cast<uint8_t*>(slot && slot->gdn_state ? slot->gdn_state : gdn_state_mem.ptr()),
          static_cast<uint8_t*>(slot && slot->conv_ring ? slot->conv_ring : conv_ring_mem.ptr()),
          slot && !pages ? slot->kv_base : 0,
          pages,
          r.taps,
          r.media ? r.media->pos3 : nullptr,
          r.state_at};
}

// The embedding's rows of C ids, bf16 [C][hidden].
void embed_rows(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, const Weights& m, const uint32_t* ids, void* to,
                uint32_t C) {
  mqb::blocks::Embedding::prompt(mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx),
      kernels::embedding::pf_embed_gather_variant(m.desc->hidden), ids,
                            m.embed.ptr(), to, C);
}

// After the embedding gather: the rows of every run's media over the pass's residual rows (row0 + chunk row) - the
// image tokens' embeddings, copied from the staged bf16 rows on the in-order list.
void inject_media_rows(mqb::prefill::Context& cx, void* resid, uint32_t hidden, std::span<const PassRun> runs) {
  for (const PassRun& r : runs)
    if (r.media) r.media->over(cx, static_cast<uint8_t*>(resid) + size_t(r.row0) * hidden * 2, hidden);
}

// A layer's mixer after its input norm (x holds the normed rows of every run): qkv||z, a||b, then each run's
// recurrent rows on its row slice, and out_proj (GDN), or q||k||v, each run's attention, and o_proj (FA) - the linears over
// the pass's C rows, the row-parallel linear writing `out` (null: partials - TP unit passes its sub-chunk's own
// buffer). `gdn` / `fa` count the walk's GDN / FA layers and index their state slices.
void mixer_body(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, std::span<const WalkRun> runs,
                uint32_t C, const mqb::blocks::LayerDesc& L, const model::q38::Layer& small, l0::Mem& kv_k_mem,
                l0::Mem& kv_v_mem, const model::q38::KvLayout& kv, mqb::prefill::PrefillBackend backend, mqb::prefill::Int8State* q, uint32_t& gdn,
                uint32_t& fa, float* out = nullptr, uint16_t* resid = nullptr,
                bool x_quantised = false, bool out_bf16 = false, TpPart part = TpPart::Whole,
                const uint16_t* x_in = nullptr) {
  // `part`: the products that read the normed rows (First), or everything behind them (Rest). `x_in`: the normed
  // rows where they are not the scratch's x.
  const uint16_t* const x = x_in ? x_in : s.x.as<uint16_t>();
  // `x_quantised`: the input norm wrote qkv||z's / q||k||v's int8 rows (fp32_fused_operands()), x is read by a||b only
  const model::ModelDesc& d = *m.desc;
  const uint32_t l = L.index;
  const bool kv8 = kv.form == mqb::mnemosyne::KvCache::Int8;
  const size_t gdn_state_stride =
      size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * 4;
  const size_t conv_ring_stride = size_t(model::q38::PersistentBuffers::kConvRing) * d.gdn_conv_dim() * 2;
  if (L.kind == mqb::blocks::LayerKind::GDN) {
    const bool zb = mqb::prefill::qkvz_bf16(C);   // the partials as the bf16 words the recurrent block's readers round them to
    if (part != TpPart::Rest)
      pf_linear(cx, kc, s, m, l, mqb::blocks::LinearId::QkvZ, x, C, backend, q, nullptr, zb, nullptr, x_quantised);
    float* ab = s.ab_out.as<float>();
    // a||b by the dense GEMM. The bf16 weight: the checkpoint's own, or an int4 a||b's copy, made at the load with the
    // arithmetic the other linears are unpacked by.
    const mqb::blocks::Matrix abw = m.prompt_ab(l);
    const size_t ab_pitch = kernels::linear::pf_route_slab_pitch(abw.N);
    if (part != TpPart::Rest) {
      mqb::prefill::tiled_gemm(cx, kc, model::q38::tiled_slab(cx, kc, s, abw.data, abw.N, d.hidden), abw.N, d.hidden, x, C, ab);
      mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kAbGdn);
    }
    if (part == TpPart::First) return;
    // each run's rows of the three row-major operands: qkv||z's partials, a||b's rows and y (v-heads x 128 wide)
    const size_t zrow = size_t(m.linear(l, mqb::blocks::LinearId::QkvZ).N) * (zb ? 2 : 4);
    const size_t yrow = size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim;
    // each run in calls of at most gdn_call_rows rows. l0-int8: the head writes out_proj's int8 rows
    const uint32_t w = model::q38::gdn_call_rows(d);
    const bool had = backend == mqb::prefill::PrefillBackend::L0Int8;
    const float* sgn = had ? q->signs_f32(uint32_t(yrow)).as<float>() : nullptr;
    std::vector<mqb::blocks::PromptDelta::Call> calls;
    for (const WalkRun& r : runs) {
      calls.clear();
      for (uint32_t p = 0; p < r.rows; p += w)
        calls.push_back({.pos = r.pos + p,
                         .n = std::min(w, r.rows - p),
                         .qkvz = static_cast<const uint8_t*>(s.partials.ptr()) + (r.row0 + p) * zrow,
                         .ab = ab + (r.row0 + p) * ab_pitch,
                         .y = s.mixer_out.as<uint16_t>() + (r.row0 + p) * yrow,
                         .values = had ? at(q->xq(), (r.row0 + p) * yrow) : nullptr,
                         .scales = had ? q->xs().as<float>() + r.row0 + p : nullptr});
      model::q38::gdn_calls(cx, kc, s, calls, reinterpret_cast<float*>(r.gdn_base + size_t(gdn) * gdn_state_stride),
                reinterpret_cast<uint16_t*>(r.ring_base + size_t(gdn) * conv_ring_stride), small.block.ptr(), zb, sgn);
      if (r.state_at) (*r.state_at)(gdn);
    }
    ++gdn;
    pf_linear(cx, kc, s, m, l, mqb::blocks::LinearId::OutProj, s.mixer_out.as<uint16_t>(), C, backend, q, out, out_bf16, resid, had);
    return;
  }
  if (part != TpPart::Rest)
    pf_linear(cx, kc, s, m, l, mqb::blocks::LinearId::Qkv, x, C, backend, q, nullptr, false, nullptr, x_quantised);
  if (part == TpPart::First) return;
  const size_t qrow = m.linear(l, mqb::blocks::LinearId::Qkv).N;    // q||k||v's partials, fp32
  const size_t orow = size_t(d.fa_q_heads) * attn::kHeadDim;       // the gated output, bf16
  // l0-int8: the gate writes o_proj's int8 rows (gate_had)
  const bool had = gate_had(d, backend);
  const float* sgn = had ? q->signs_f32(uint32_t(orow)).as<float>() : nullptr;
  // `Control::{pos, n_active}` were set by the caller before this pass, one Control a run, and are what
  // `attention_prompt_prep` reads; a run's rows are one attention pass, so nothing here re-writes them.
  for (const WalkRun& r : runs) {
    const model::q38::KvLayer lay = kv.at_base(kv.layer(kv_k_mem.ptr(), kv_v_mem.ptr(), fa), r.kv_base);
    const float* qkv = s.partials.as<float>() + r.row0 * qrow;
    attn_prep_chunk(cx, kc, s, d, r.rows, r.ctrl, qkv, small.block.as<float>(), m.rope.as<float>(), lay, r.pages,
                    /*kv_only=*/false, kv8 && kv8_int8_scores(d, backend, r.pos, r.rows), r.rpos);
    mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kAttnPrep);
    attn_chunk(cx, kc, s, r.pos, r.rows, s.pf_q.as<uint16_t>(), lay, backend, r.pages);
    attn_gate_chunk(cx, kc, s, r.rows, kv8, qkv, s.mixer_out.as<uint16_t>() + r.row0 * orow, sgn,
                    had ? at(q->xq(), r.row0 * orow) : nullptr, had ? q->xs().as<float>() + r.row0 : nullptr);
    mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kAttnGate);
  }
  ++fa;
  pf_linear(cx, kc, s, m, l, mqb::blocks::LinearId::OProj, s.mixer_out.as<uint16_t>(), C, backend, q, out, out_bf16, resid, had);
}

// The MLP half after its post-attention norm (`mixer_out` holds the normed rows), identical in both layer kinds:
// gate||up with residual_prompt_silu_mul fused into its epilogue into x, then down into `out` (null: partials; as above).
//
// **The normed activations go to `mixer_out`, not `x`.** The fused gate||up GEMM reads its A
// operand row m at pitch 5120 and writes x row m at pitch I (17408 / 19456) in the SAME kernel, so the two cannot
// share a buffer: work-group 0's x rows would overwrite A rows the later work-groups have not read yet. (The unfused
// pair could share it, because the GEMM had fully retired before `residual_prompt_silu_mul` ran.) `mixer_out` is bf16
// [chunk_cap][6144] and its last reader -- out_proj / o_proj -- is three launches back, so it is free and large
// enough for [pad256(C)][5120]. pf_gemm_test holds it bitwise equal to the
// unfused pair. One launch pair per slab and NO `residual_prompt_silu_mul`: the
// epilogue writes x directly, so the fp32 [C][2 x I] `partials` rectangle -- the largest on the walk -- is neither
// written nor read back.
// `quantised`: the norm was pf_res_norm_i8, gate||up's int8 rows are in q's xq / xs already.
void mlp_body(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, uint32_t l, uint32_t C,
              mqb::prefill::PrefillBackend backend, mqb::prefill::Int8State* q, float* out = nullptr, uint16_t* resid = nullptr,
              bool quantised = false, bool out_bf16 = false, TpPart part = TpPart::Whole,
              const uint16_t* x_in = nullptr) {
  // `part`: gate||up (First) or down (Rest). `x_in`: the normed rows where they are not the scratch's mixer_out.
  const model::ModelDesc& d = *m.desc;
  const void* const mlp_x = x_in ? static_cast<const void*>(x_in) : s.mixer_out.ptr();
  // fp32_down(): the SwiGLU's fp32 rows in Int8State, down's quantiser reads them (their row spans gate||up's
  // work-groups, so the rotation and quantisation cannot sit in its epilogue)
  float* const hf = backend == mqb::prefill::PrefillBackend::L0Int8 && mqb::prefill::fp32_down() ? q->f32_rows() : nullptr;
  if (part != TpPart::Rest) {
    if (backend == mqb::prefill::PrefillBackend::L0Int8)
      mqb::prefill::linear_i8_silu(cx, kc, s.linear_rows(), *q, m.linear(l, mqb::blocks::LinearId::GateUp),
                     static_cast<const uint16_t*>(mlp_x), C, s.x.as<uint16_t>(),
                     d.intermediate, quantised, hf);
    else
      linear_l0_silu(cx, kc, s, m.linear(l, mqb::blocks::LinearId::GateUp),
                     static_cast<const uint16_t*>(mlp_x), C, s.x.as<uint16_t>(),
                     d.intermediate);
  }
  if (part == TpPart::First) return;
  pf_linear(cx, kc, s, m, l, mqb::blocks::LinearId::Down, s.x.as<uint16_t>(), C, backend, q, out, out_bf16, resid, false, hf);
}

// Every layer of one chunk (step_pass's walk). GDN / FA state slices count from 0 in `gdn_state_mem` / `kv`.
void walk_layers(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                 std::span<const PassRun> pass, l0::Mem& gdn_state_mem,
                 l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem, l0::Mem& kv_v_mem, const model::q38::KvLayout& kv,
                 mqb::prefill::PrefillBackend backend, mqb::prefill::Int8State* q, uint32_t& gdn, uint32_t& fa) {
  const model::ModelDesc& d = *m.desc;
  // every run's state, ring and KV range (step.h, PrefillSlot; the buffers' own for a run without a slot).
  std::vector<WalkRun> runs;
  runs.reserve(pass.size());
  for (const PassRun& r : pass) runs.push_back(walk_run(r, gdn_state_mem, conv_ring_mem));
  const uint32_t C = pass.back().row0 + pass.back().rows;   // the pass's rows
  // the previous layer's down folded its sums into resid in its store, so this layer's norm has nothing to
  // fold. The walk's last down keeps partials: the final norm and the MTP head read them as before.
  bool folded = false;
  for (const mqb::blocks::LayerDesc& L : d.layer_descs()) {
    const uint32_t l = L.index;
    cx.layer(l);
    const model::q38::Layer& small = m.layers[l];
    const void* const in_norm = m.norm(small.norms, 0);
    // the mixer linears follow the MLP's short-chunk rule - a short chunk's whole layer is l0's.
    const mqb::prefill::PrefillBackend mixer_b = dense_mlp_backend(backend, C, 1, s.int8_every_chunk);
    // S_PREV: nothing to fold before layer 0, or after a layer whose down folded into resid in its GEMM.
    // fp32_fused_operands(): the norm writes qkv||z's / q||k||v's int8 rows from its fp32 value (and GDN's bf16 x for
    // a||b)
    const bool in_q = mixer_b == mqb::prefill::PrefillBackend::L0Int8 && mqb::prefill::fp32_fused_operands();
    if (in_q)
      pf_res_norm_i8(cx, kc, s, *q, l == 0 || folded ? 0u : 1u, in_norm, C, true,
                     L.kind == mqb::blocks::LayerKind::GDN ? s.x.ptr() : nullptr);
    else
      pf_res_norm(cx, kc, s, l == 0 || folded ? 0u : 1u, in_norm, s.partials.ptr(),
                  s.resid.ptr(), s.x.ptr(), C);                     // x stride hidden
    // a drafter's taps of layer l - 1's output - each run's rows r0.. into its staging, one 2D copy
    // per tap (step.h, PrefillTaps).
    for (const WalkRun& r : runs) {
      const PrefillTaps* const taps = r.taps;
      if (!taps || taps->r0 >= r.rows) continue;
      const size_t row = size_t(d.hidden) * 2;
      for (uint32_t t : taps->sites->at(l))
        cx.copy_2d(static_cast<uint8_t*>(taps->dst) + t * row, size_t(taps->n_taps) * row,
                   at_const(s.resid, size_t(r.row0 + taps->r0) * row), row, row, r.rows - taps->r0);
    }

    const bool mix_fold =
        resid_in_gemm(d, L.kind == mqb::blocks::LayerKind::GDN ? mqb::blocks::LinearId::OutProj : mqb::blocks::LinearId::OProj, mixer_b);
    mixer_body(cx, kc, s, m, runs, C, L, small, kv_k_mem, kv_v_mem, kv, mixer_b, q, gdn, fa, nullptr,
               mix_fold ? s.resid.as<uint16_t>() : nullptr, in_q);

    // The MLP half (mlp_body has why its normed rows go to `mixer_out`). A short chunk's MLP on the bf16 walk
    // (step_tp_unit binds it the same way); on l0-int8 gate||up's int8 rows straight from the norm (its only reader).
    const mqb::prefill::PrefillBackend mlp_b = dense_mlp_backend(backend, C, 1, s.int8_every_chunk);
    const void* const post_norm = m.norm(small.norms, 1);
    const bool quantised = mlp_b == mqb::prefill::PrefillBackend::L0Int8;
    if (quantised)
      pf_res_norm_i8(cx, kc, s, *q, mix_fold ? 0u : 1u, post_norm, C, mqb::prefill::fp32_operands());
    else
      pf_res_norm(cx, kc, s, mix_fold ? 0u : 1u, post_norm, s.partials.ptr(), s.resid.ptr(), s.mixer_out.ptr(),
                  C);   // stride hidden
    folded = l + 1 < d.layers && resid_in_gemm(d, mqb::blocks::LinearId::Down, mlp_b);
    mlp_body(cx, kc, s, m, l, C, mlp_b, q, nullptr, folded ? s.resid.as<uint16_t>() : nullptr, quantised);
  }
  cx.layer(l0::Launches::kNone);
}

}  // namespace

void step_pass(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, uint32_t max_len,
               std::span<const PassRun> runs, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem,
               l0::Mem& kv_v_mem, const model::q38::KvLayout& kv, mqb::prefill::PrefillBackend backend, mqb::prefill::Int8State* q) {
  // The per-layer slice strides, re-derived from the descriptor here rather
  // than shared with buffers.cc: a divergence is then a contract violation below, not a
  // wrong KV slot at position 3000. The layer COUNTS and the head
  // counts and widths are the descriptor's.
  const model::ModelDesc& d = *m.desc;
  contract_assert(&s.desc() == &d);   // the prefill scratch sized for this model
  // One layer's rows: bf16, or int8 with the scales after every layer's rows.
  const bool kv8 = kv.form == mqb::mnemosyne::KvCache::Int8;
  const size_t kv_stride = size_t(max_len) * d.fa_kv_heads * Qwen35::kFaHeadDim * (kv8 ? 1 : 2);
  const size_t gdn_state_stride =
      size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * 4;
  // The conv channels (Qwen3.8: 10240 = (2 x 16 k-heads + 48 v-heads) x 128).
  const size_t conv_ring_stride = size_t(model::q38::PersistentBuffers::kConvRing) * d.gdn_conv_dim() * 2;
  contract_assert(kv.max_len == max_len && kv.layers == d.fa_layers && kv.layer_rows() == kv_stride);
  contract_assert(kv.bytes() == kv_k_mem.size());   // kv_k: stride x FA layers
  contract_assert(kv.bytes() == kv_v_mem.size());   // kv_v: stride x FA layers
  contract_assert(gdn_state_stride * d.gdn_layers == gdn_state_mem.size());
  contract_assert(conv_ring_stride * d.gdn_layers == conv_ring_mem.size());
  if (const char* const why = pass_error(runs, max_len, d.layers)) require(false, why);
  const uint32_t C = runs.back().row0 + runs.back().rows;

  // embed: ids -> resid, bf16 [C][hidden].
  embed_rows(cx, kc, m, s.ids.as<uint32_t>(), s.resid.ptr(), C);
  inject_media_rows(cx, s.resid.ptr(), d.hidden, runs);

  uint32_t gdn = 0, fa = 0;
  walk_layers(cx, kc, s, m, runs, gdn_state_mem, conv_ring_mem, kv_k_mem, kv_v_mem, kv, backend, q,
              gdn, fa);
  contract_assert(gdn == d.gdn_layers && fa == d.fa_layers);   // the layer table's GDN and FA layers
}

// --- tensor parallel, one card's chunk as units (step.h) ---------------------------------------------

namespace {
void require_tp(const model::q38::PrefillScratch& s, const Weights& m, const model::q38::KvLayout& kv, uint32_t max_len,
                l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem, l0::Mem& kv_v_mem) {
  const model::ModelDesc& d = *m.desc;
  require(&s.desc() == &d, "the prefill scratch was sized for another model");
  require(kv.max_len == max_len && kv.layers == d.fa_layers && kv.bytes() == kv_k_mem.size() &&
              kv.bytes() == kv_v_mem.size(),
          "the KV layout is not the card's " + std::to_string(d.fa_layers) + " FA layers at this max_len");
  const size_t gdn_state_stride = size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * 4;
  const size_t conv_ring_stride = size_t(model::q38::PersistentBuffers::kConvRing) * d.gdn_conv_dim() * 2;
  require(gdn_state_stride * d.gdn_layers == gdn_state_mem.size() &&
              conv_ring_stride * d.gdn_layers == conv_ring_mem.size(),
          "the GDN state / conv ring are not the card's " + std::to_string(d.gdn_layers) + " GDN layers");
}

// int8 halves: their fp32 sum into the partials (idle between two units), then the one-slice fold - the same chain.
void tp_fold(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const TpHalves& h, void* resid, uint32_t M) {
  const uint32_t g = model::q38::PrefillScratch::kNormGroups;
  if (h.int8()) {
    require(s.partials.size() >= size_t(M) * s.desc().hidden * 4, "the partials do not hold the halves' sum");
    cx.launch(kc(kernels::cards::pf_tp_i8_variant(s.desc().hidden, false, true), "cards_prompt_int8_rows_sum"),
              (M + kernels::cards::kPfTpI8Rows - 1) / kernels::cards::kPfTpI8Rows, 1, 1,
              {mqb::prefill::PtrArg(h.p[0]), mqb::prefill::PtrArg(h.s[0]), mqb::prefill::PtrArg(h.p[1]), mqb::prefill::PtrArg(h.s[1]), mqb::prefill::PtrArg(s.partials.ptr()), mqb::prefill::arg_val(M)});
    pf_res_fold(cx, kc, s, 1u, s.partials.ptr(), resid, M);
    return;
  }
  cx.launch(kc(kernels::cards::pf_tp_res_fold_variant(s.desc().hidden, g), "cards_prompt_fold"), g, M, 1,
            {mqb::prefill::PtrArg(h.p[0]), mqb::prefill::PtrArg(h.p[1]), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(s.norm_sumsq.ptr()), mqb::prefill::arg_val(M)});
}
}  // namespace

// The unit's norm over `rows` rows whose fold left the sums in the scratch: `resid` and the outputs at the launch's
// first row - bf16 `normed`, or the int8 rows `xq` with their scales `xs` (and with them `normed` for a GDN layer's
// a||b). `quantised` / `in_q`: tp_normed's int8, of an MLP unit / of a mixer unit.
static void tp_norm(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::ModelDesc& d, const void* norm_w,
                    void* resid, void* normed, void* xq, void* xs, uint32_t rows, bool quantised, bool in_q,
                    bool gdn_unit, mqb::prefill::Int8State* q) {
  if (quantised || in_q) {
    const uint32_t H = d.hidden, G = model::q38::PrefillScratch::kNormGroups;
    const std::string v = kernels::residual::pf_norm_finish_quant_variant(H, G);
    if (in_q && gdn_unit)
      cx.launch(kc(kernels::fp32_x_form(v), "residual_prompt_norm_quant"), 1, rows, 1,
                {mqb::prefill::PtrArg(s.norm_sumsq.ptr()), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(norm_w), mqb::prefill::PtrArg(q->signs_f32(H).ptr()),
                 mqb::prefill::PtrArg(xq), mqb::prefill::PtrArg(xs), mqb::prefill::PtrArg(normed), mqb::prefill::arg_val(rows)});
    else
      cx.launch(kc(kernels::fp32_form(v, in_q || mqb::prefill::fp32_operands()), "residual_prompt_norm_quant"), 1, rows, 1,
                {mqb::prefill::PtrArg(s.norm_sumsq.ptr()), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(norm_w), mqb::prefill::PtrArg(q->signs_f32(H).ptr()),
                 mqb::prefill::PtrArg(xq), mqb::prefill::PtrArg(xs), mqb::prefill::arg_val(rows)});
  } else {
    pf_norm_finish(cx, kc, s, norm_w, resid, normed, rows);
  }
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kNorm);
}

// What the unit binds by its number, its chunk's rows and the backend (walk_layers' rules).
namespace {
struct TpUnitKind {
  uint32_t l;
  bool mixer, gdn_unit;
  mqb::prefill::PrefillBackend unit_b;   // a short chunk's unit on the bf16 walk, as walk_layers binds it
  // on l0-int8 the MLP's norm writes gate||up's int8 rows (its only reader), as walk_layers' pf_res_norm_i8
  bool quantised;
  // fp32_fused_operands(): the mixer's norm writes qkv||z's / q||k||v's int8 rows too (and a GDN layer's bf16 x for
  // a||b)
  bool in_q;
};
TpUnitKind tp_unit_kind(const model::ModelDesc& d, uint32_t unit, uint32_t C, mqb::prefill::PrefillBackend backend,
                        bool every_chunk) {
  TpUnitKind k{};
  k.l = unit / 2;
  k.mixer = unit % 2 == 0;
  k.unit_b = dense_mlp_backend(backend, C, 2, every_chunk);   // a unit is the walk of two cards
  k.quantised = !k.mixer && k.unit_b == mqb::prefill::PrefillBackend::L0Int8;
  k.in_q = k.mixer && k.unit_b == mqb::prefill::PrefillBackend::L0Int8 && mqb::prefill::fp32_fused_operands();
  k.gdn_unit = k.mixer && !d.is_fa(k.l);
  return k;
}
}  // namespace

TpNormed tp_normed(const model::ModelDesc& d, uint32_t unit, uint32_t C, mqb::prefill::PrefillBackend backend, bool every_chunk) {
  const TpUnitKind k = tp_unit_kind(d, unit, C, backend, every_chunk);
  const bool int8 = k.quantised || k.in_q;
  return {!int8 || (k.in_q && k.gdn_unit), int8};
}

void step_tp_glue(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, uint32_t C, uint32_t unit,
                  uint32_t row0, uint32_t rows, const TpUnitIo& io, mqb::prefill::PrefillBackend backend,
                      mqb::prefill::Int8State* q) {
  require((q != nullptr) == (backend == mqb::prefill::PrefillBackend::L0Int8),
          "the int8 state must be given iff the backend is l0-int8");
  const model::ModelDesc& d = *m.desc;
  require(unit > 0 && unit < 2 * d.layers && rows > 0 && row0 + rows <= C && C <= s.chunk_cap(),
          "the fold and norm of rows [" + std::to_string(row0) + ", " + std::to_string(row0 + rows) + ") of unit " +
              std::to_string(unit));
  const TpUnitKind k = tp_unit_kind(d, unit, C, backend, s.int8_every_chunk);
  const TpNormed out = tp_normed(d, unit, C, backend, s.int8_every_chunk);
  require(io.resid && bool(io.halves) && !io.halves.int8() && (!out.bf16 || io.normed) &&
              (!out.int8 || (io.normed_q && io.normed_s)),
          "the fold's two bf16 parts, the residual and the normed rows' place");
  const void* const norm_w = m.norm(m.layers[k.l].norms, k.mixer ? 0 : 1);
  void* const resid = static_cast<uint8_t*>(io.resid) + size_t(row0) * d.hidden * 2;
  tp_fold(cx, kc, s, io.halves.from(row0, d.hidden), resid, rows);
  tp_norm(cx, kc, s, d, norm_w, resid, io.normed ? io.normed + size_t(row0) * d.hidden : nullptr,
          io.normed_q ? io.normed_q + size_t(row0) * d.hidden : nullptr, io.normed_s ? io.normed_s + row0 : nullptr,
          rows, k.quantised, k.in_q, k.gdn_unit, q);
}

void step_tp_unit(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, uint32_t max_len,
                  std::span<const PassRun> runs, uint32_t unit, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem,
                  l0::Mem& kv_k_mem, l0::Mem& kv_v_mem, const model::q38::KvLayout& kv, const TpUnitIo& io,
                  mqb::prefill::PrefillBackend backend, mqb::prefill::Int8State* q, TpPart part) {
  require((q != nullptr) == (backend == mqb::prefill::PrefillBackend::L0Int8),
          "the int8 state must be given iff the backend is l0-int8");
  const model::ModelDesc& d = *m.desc;
  require(!runs.empty() && runs.front().row0 == 0, "a unit without runs");
  const uint32_t C = runs.back().row0 + runs.back().rows;
  require(C > 0 && C <= s.chunk_cap(),
          "C = " + std::to_string(C) + " is outside (0, " + std::to_string(s.chunk_cap()) + "], the scratch's chunk cap");
  for (size_t i = 0; i < runs.size(); ++i) {
    const PassRun& r = runs[i];
    require(r.rows > 0 && (i == 0 || r.row0 == runs[i - 1].row0 + runs[i - 1].rows), "the runs are not contiguous");
    // a slot's positions: its page table's with a KV page pool (PrefillSlot::positions), else max_len
    require(size_t(r.pos) + r.rows + (r.slot ? r.slot->kv_base : 0) <=
                size_t(r.slot && r.slot->positions ? r.slot->positions : max_len),
            "pos + C exceeds the slot's positions");
  }
  require(unit < 2 * d.layers, "unit " + std::to_string(unit) + " is not one of the " + std::to_string(2 * d.layers));
  // a unit in parts behind step_tp_glue: its fold and norm are recorded, its normed rows are io.normed*
  const bool glued = part != TpPart::Whole && unit > 0;
  require(io.resid && io.own && io.own_b && (unit == 0 ? io.ids != nullptr : glued || bool(io.halves)),
          "a unit needs its residual and output rows, unit 0 its ids, every other unit the fold's two parts");
  if (unit == 0 && part != TpPart::Rest) require_tp(s, m, kv, max_len, gdn_state_mem, conv_ring_mem, kv_k_mem, kv_v_mem);
  const TpUnitKind k = tp_unit_kind(d, unit, C, backend, s.int8_every_chunk);
  const uint32_t l = k.l;
  const bool mixer = k.mixer;
  const model::q38::Layer& small = m.layers[l];
  void* const normed = mixer ? s.x.ptr() : s.mixer_out.ptr();   // walk_layers' destinations, pitch hidden
  const void* const norm_w = m.norm(small.norms, mixer ? 0 : 1);
  if (!glued && part != TpPart::Rest) {
    if (unit == 0) {
      embed_rows(cx, kc, m, static_cast<const uint32_t*>(io.ids), io.resid, C);
      inject_media_rows(cx, io.resid, d.hidden, runs);
      pf_res_fold(cx, kc, s, 0u, nullptr, io.resid, C);   // layer 0's leading norm: nothing to fold
    } else {
      tp_fold(cx, kc, s, io.halves, io.resid, C);
    }
    tp_norm(cx, kc, s, d, norm_w, io.resid, normed, q ? q->xq().ptr() : nullptr, q ? q->xs().ptr() : nullptr, C,
            k.quantised, k.in_q, k.gdn_unit, q);
  }
  // the row-parallel linear's output: the crossing's bf16 words from its own store, or fp32 for the caller's tp_pack
  const bool half_b = tp_half_bf16(C);
  float* const half = half_b ? reinterpret_cast<float*>(io.own_b) : io.own;
  const mqb::prefill::PrefillBackend unit_b = k.unit_b;
  const bool quantised = k.quantised, in_q = k.in_q;
  // the normed rows the first products read: the scratch's, or behind step_tp_glue the chunk's own
  const uint16_t* const x_in = glued ? io.normed : nullptr;
  if (glued && q && part == TpPart::First) q->read_rows(io.normed_q, io.normed_s);
  if (!mixer) {
    mlp_body(cx, kc, s, m, l, C, unit_b, q, half, nullptr, quantised, half_b, part, x_in);
    if (q) q->read_rows(nullptr, nullptr);
    return;
  }
  // The layer's GDN / FA ordinal: its state slice.
  uint32_t gdn = 0, fa = 0;
  for (uint32_t i = 0; i < l; ++i) (d.is_fa(i) ? fa : gdn) += 1;
  const mqb::blocks::LayerDesc L{l, d.is_fa(l) ? mqb::blocks::LayerKind::FA : mqb::blocks::LayerKind::GDN, {}};
  // each run's slot state, ring and KV pages (PrefillSlot); the buffers' own otherwise.
  std::vector<WalkRun> wr;
  wr.reserve(runs.size());
  for (const PassRun& r : runs) wr.push_back(walk_run(r, gdn_state_mem, conv_ring_mem));
  mixer_body(cx, kc, s, m, wr, C, L, small, kv_k_mem, kv_v_mem, kv, unit_b, q, gdn, fa, half, nullptr, in_q,
             half_b, part, x_in);
  if (q) q->read_rows(nullptr, nullptr);
}

bool tp_half_bf16(uint32_t C) { return C > mqb::prefill::kPfSmallMaxRows; }

void tp_pack(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const float* own, uint16_t* out, uint32_t C) {
  const uint32_t H = s.desc().hidden;
  require(H % 256 == 0, "the hidden width is whole 256-wide work-groups");
  cx.launch(kc(kernels::cards::pf_tp_res_fold_variant(H, model::q38::PrefillScratch::kNormGroups),
      "cards_prompt_fold_pack"), H / 256, C, 1,
            {mqb::prefill::PtrArg(own), mqb::prefill::PtrArg(out)});
}

// One normed row through the output head `lm` into `logits`, in the head's own form, and its best id into `ctrl`.
static void head_row(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const mqb::blocks::Matrix& lm, const void* x,
                     const mqb::blocks::BestId& best, void* ctrl) {
  const auto kernel = mqb::prefill::block_kernels(kc);
  const auto launch = mqb::prefill::block_launches(cx);
  const mqb::blocks::StepLinear head{.w = lm, .rule = mqb::blocks::StepLinear::Rule::OneRow};
  head.record(kernel, launch, 1, x, s.logits.ptr());
  best.parts(kernel, launch, s.logits.ptr(), s.argmax_part.ptr(), 1);
  best.pick(kernel, launch, ctrl, s.argmax_part.ptr());
}

void step_tp_head(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                  void* ctrl,
                  const TpHalves& halves, void* resid_row, uint32_t vocab_used, uint32_t id_base,
                  const void* normed_row) {
  const mqb::blocks::Matrix lm = m.linear(model::q38::kTopLevel, mqb::blocks::LinearId::LmHead);
  require(lm.form == mqb::blocks::Matrix::Form::Int8,
          "a TP card's head is the int8 vocabulary half ");
  if (!normed_row) {   // with the MTP head step_tp_final already folded and normed every row
    tp_fold(cx, kc, s, halves, resid_row, 1u);
    pf_norm_finish(cx, kc, s, m.final_norm.ptr(), resid_row, s.x.ptr(), 1u);
  }
  // cards/step.cl's argmax over the card's half: the winner's global id and its value into ctrl, pos += n_active; the caller
  // merges the two cards' winners.
  const std::string v = kernels::cards::tp_argmax_variant(1, lm.N, vocab_used, id_base);
  head_row(cx, kc, s, lm, normed_row ? normed_row : s.x.ptr(), {v, v, lm.N, true}, ctrl);
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kHead);
}

static void step_head_norm(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, uint32_t row,
                    void* out) {
  // The final norm, ONE row. `sumsq[g * 1 + 0] == sumsq[g]`, which is exactly
  // what the M = 1 pair reads.
  pf_res_norm(cx, kc, s, 1u, m.final_norm.ptr(),
              at(s.partials, size_t(row) * s.desc().hidden * 4), at(s.resid, size_t(row) * s.desc().hidden * 2), out,
              1u, /*fused=*/false);
}

void step_head(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, void* ctrl,
               uint32_t last_row, const void* normed_row) {
  // (skipped when step_mtp_kv already wrote it.)
  if (!normed_row) step_head_norm(cx, kc, s, m, last_row, at(s.x, size_t(last_row) * s.desc().hidden * 2));

  // lm_head at M = 1 through the EXISTING decode binary, chosen off the loaded
  // weight's kind exactly as a step chooses it. It writes straight
  // into `logits`: `linear/step_int4.cl`'s `out[(s*M + m)*N + n]` at S = 1, M = 1 IS the
  // [1][N] row `head_argmax_stage1` reads. **Not `dequant_to_bf16` + `gemm_bf16`**:
  // the lm_head's [5120][248320] bf16 expansion is 2.54 GB, seven times the
  // dequant scratch, for one row of output.
  const mqb::blocks::Matrix lm = m.linear(model::q38::kTopLevel, mqb::blocks::LinearId::LmHead);
  const void* xrow = normed_row ? normed_row : at(s.x, size_t(last_row) * s.desc().hidden * 2);
  // The sampler, byte for byte decode's. `head_argmax_stage2` is the ONLY writer of
  // `pos` and `cur_token` and is therefore the last launch of the step: the
  // caller has set pos = base + L - 1 and n_active = 1, so stage 2 leaves
  // pos = base + L and the first generated id in cur_token[0] -- exactly what
  // the last ingest-by-decode replay would have left.
  head_row(cx, kc, s, lm, xrow,
           {kernels::head::argmax_stage1_variant(1, m.desc->vocab_used), kernels::head::argmax_stage2_variant(),
               Qwen35::kVocab}, ctrl);
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kHead);
}

// --- the MTP head's K/V during prefill --------------

namespace {
// One bf16 linear (the MTP head's; linear_step_bf16's tiled layout) on linear_prompt_bf16: for each
// 1024-column slab in [n_begin, n_end), linear_unpack_bf16_1024 untiles it into the slab buffer and
// linear_prompt_bf16 multiplies x [M][K] (pitch K) by it into out + n0 (pitch ldc). linear_l0's
// walk with the dequant replaced by a copy.
void linear_bf16(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s,
                 const mqb::blocks::Matrix& w,
                 const uint16_t* x, uint32_t M, uint32_t n_begin, uint32_t n_end, float* out,
                 uint32_t ldc, l0::Mem* slab_override = nullptr) {
  constexpr uint32_t kNs = kernels::linear::kPfSlabWidth;
  require(w.form == mqb::blocks::Matrix::Form::Bf16, "linear_bf16 on an int4 weight");
  require(n_begin % kNs == 0 && n_end % kNs == 0 && n_end <= w.N, "slab range is not whole slabs");
  require(M > 0 && mqb::prefill::pad256(M) <= s.chunk_cap(), "M padded to 256 exceeds the scratch's chunk cap");
  l0::Mem& slab = slab_override ? *slab_override : s.slab_buffer();   // a TP card's head slab
  require(slab.size() >= size_t(w.K) * kNs * 2, "the slab buffer is smaller than [K][1024]");
  l0::Kernel& un = kc(kernels::linear::pf_bf16_slab_variant(w.K), "linear_unpack_bf16_1024");
  for (uint32_t n0 = n_begin; n0 < n_end; n0 += kNs) {
    cx.launch(un, kNs / 16, w.K / 8, 1, {mqb::prefill::PtrArg(w.data), mqb::prefill::PtrArg(slab.ptr()), mqb::prefill::arg_val(n0)});
    const mqb::prefill::GemmBatch b{M, w.K, kNs, 1, w.K, kNs, ldc, 0, 0, 0};
    mqb::prefill::gemm_l0(cx, kc, b, x, slab.as<uint16_t>(), out + n0, /*transB=*/false);
  }
}
}  // namespace

void step_mtp_norm(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, uint32_t row0,
                   uint32_t C, uint16_t* hid) {
  // the pair's one-launch form, bitwise.
  pf_res_norm(cx, kc, s, m.desc->ffn_fold_s() == 0 ? 0u : 1u, m.final_norm.ptr(),
              at(s.partials, size_t(row0) * m.desc->hidden * 4), at(s.resid, size_t(row0) * m.desc->hidden * 2),
              hid + m.desc->hidden, C);
}

void step_mtp_kv(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                 void* hctl, uint32_t pos, uint32_t C, uint16_t* hid, const model::q38::KvLayer& kv, const void* pages,
                 const uint32_t* ids, bool normed) {
  require(bool(m.step_head.fc), "step_mtp_kv without the MTP head");
  require(C > 0 && C <= s.chunk_cap(), "C is outside (0, the scratch's chunk cap]");
  const model::q38::StepHead& h = m.step_head;
  const uint32_t H = m.desc->hidden, G = model::q38::PrefillScratch::kNormGroups;
  // q||gate is [0, q_proj) and k||v [q_proj, qkv) (Qwen3.8 12288 / 14336); the
  // slab walk below starts at q_proj, a whole number of 1024-column slabs.
  const uint32_t kv_n0 = m.desc->fa_q_proj_n();
  require(kv_n0 % kernels::linear::kPfSlabWidth == 0, "q_proj is not a whole number of slabs");
  // 1. The main model's final norm on every row (what decode's b.x holds after a
  //    step), into hid rows 1..C. step_head's own single-row norm is then skipped.
  if (!normed) step_mtp_norm(cx, kc, s, m, 0, C, hid);
  const uint32_t rows = mtp_kv_rows(pos, C);
  if (rows == 0) return;
  const uint32_t r0 = C - rows;   // 1 at pos 0 (no h_{-1}), else 0
  // 2-3. embed(ids[r0 + r]) and the two pre-fc norms into one [rows][2 x hidden] row of x, embed first, hidden
  //    second - one launch (residual_prompt_fused_front), bitwise the gather and the two fold + finish pairs.
  cx.launch(kc(kernels::residual::pf_mtp_front_variant(H, G), "residual_prompt_fused_front"), 1, rows, 2,
            {mqb::prefill::PtrArg((ids ? ids : s.ids.as<uint32_t>()) + r0), mqb::prefill::PtrArg(m.embed.ptr()), mqb::prefill::PtrArg(hid + size_t(r0) * H),
             mqb::prefill::PtrArg(m.norm(h.norms, model::q38::StepHead::kEmbedding)),
             mqb::prefill::PtrArg(m.norm(h.norms, model::q38::StepHead::kHidden)), mqb::prefill::PtrArg(s.x.ptr()),
             mqb::prefill::arg_val(rows)});
  // 4. fc -> partials [rows][hidden]; the head's residual starts at fc's output
  //    (ZERO_RESID), input_layernorm -> x (pitch hidden) - fold + finish in one launch, bitwise.
  linear_bf16(cx, kc, s, matrix(h.fc), s.x.as<uint16_t>(), rows, 0, H, s.partials.as<float>(), H);
  cx.launch(kc(kernels::residual::pf_res_norm_zero_variant(H, G), "residual_prompt_fold_norm"), 1, rows, 1,
            {mqb::prefill::PtrArg(s.partials.ptr()), mqb::prefill::PtrArg(s.resid.ptr()),
             mqb::prefill::PtrArg(m.norm(h.norms, model::q38::StepHead::kInput)), mqb::prefill::PtrArg(s.x.ptr()),
             mqb::prefill::arg_val(rows)});
  // 5. Only the k||v columns of q||k||v, then attention_step_prep writes K/V at hctl.pos + r - over the kv heads
  //    only (the q heads' rows would land in pf_q, which nothing reads).
  linear_bf16(cx, kc, s, matrix(h.qkv), s.x.as<uint16_t>(), rows, kv_n0, h.qkv.N,
              s.partials.as<float>(), h.qkv.N);
  attn_prep_chunk(cx, kc, s, *m.desc, rows, hctl, s.partials.as<float>(), h.qk_norms.as<float>(), m.rope.as<float>(), kv, pages,
                  /*kv_only=*/!kv.int8(), /*int8_q=*/false, nullptr);
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kMtpKv);
}

void step_tp_final(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m, const TpHalves& halves,
                   void* resid, uint16_t* hid, uint32_t C) {
  require(m.desc->ffn_fold_s() != 0, "a TP card's last unit ends in down's halves (a dense model)");
  require(C > 0 && C <= s.chunk_cap(), "C is outside (0, the scratch's chunk cap]");
  tp_fold(cx, kc, s, halves, resid, C);
  pf_norm_finish(cx, kc, s, m.final_norm.ptr(), resid, hid + m.desc->hidden, C);
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kNorm);
}

void step_tp_mtp_kv(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                    const model::ModelDesc& head, void* const* hctl, l0::Mem& slab, const uint32_t* ids, uint32_t pos,
                    uint32_t C, uint16_t* hid, const model::q38::KvLayer& kv, const void* pages) {
  require(m.step_head.fc && head.hidden == m.desc->hidden,
          "step_tp_mtp_kv: a dense MTP head at the card's hidden");
  require(C > 0 && C <= s.chunk_cap(), "C is outside (0, the scratch's chunk cap]");
  const model::q38::StepHead& h = m.step_head;
  const uint32_t H = head.hidden, G = model::q38::PrefillScratch::kNormGroups;
  const uint32_t kv_n0 = head.fa_q_proj_n();
  require(kv_n0 % kernels::linear::kPfSlabWidth == 0, "q_proj is not a whole number of slabs");
  require(slab.size() >= size_t(h.fc.K) * kernels::linear::kPfSlabWidth * 2 &&
              slab.size() >= size_t(h.qkv.K) * kernels::linear::kPfSlabWidth * 2,
          "the head's slab is smaller than [K][1024] for fc / q||k||v");
  const uint32_t rows = mtp_kv_rows(pos, C), P = tp_mtp_kv_pass(s);
  if (rows == 0) return;
  // A pass's rows: pf_q holds pad(C) x the card's q heads x 256 bf16, the head writes 2x the card's heads a row.
  require(size_t(P) * head.fa_value_dim() <= size_t(s.chunk_cap()) * s.desc().fa_value_dim() &&
              size_t(P) * h.qkv.N * 4 <= s.partials.size() &&
              size_t(P) * 2 * H * 2 <= s.x.size(),
          "a pass of the head does not fit the card's prefill scratch");
  const uint32_t r0 = C - rows;
  const std::string fold0 = kernels::residual::pf_res_fold_variant(H, 0, G);
  const std::string cat = kernels::residual::pf_norm_finish_strided_variant(H, G, G, 2 * H);
  for (uint32_t o = 0, p = 0; o < rows; o += P, ++p) {
    const uint32_t n = std::min(P, rows - o);
    auto fold_norm = [&](const std::string& fv, const std::string& nv, const void* partials, void* resid,
                         const void* w, void* out) {
      cx.launch(kc(fv, "residual_prompt_fold"), G, n, 1,
                {mqb::prefill::PtrArg(partials), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(s.norm_sumsq.ptr()), mqb::prefill::arg_val(n)});
      cx.launch(kc(nv, "residual_prompt_norm"), G, n, 1,
                {mqb::prefill::PtrArg(s.norm_sumsq.ptr()), mqb::prefill::PtrArg(resid), mqb::prefill::PtrArg(w), mqb::prefill::PtrArg(out), mqb::prefill::arg_val(n)});
    };
    // step_mtp_kv's 2-5 over rows r0 + o .. + n: embed, the two pre-fc norms, fc, input_layernorm, k||v, attention_step_prep.
    embed_rows(cx, kc, m, ids + r0 + o, s.resid.ptr(), n);
    fold_norm(fold0, cat, s.partials.ptr(), s.resid.ptr(), m.norm(h.norms, model::q38::StepHead::kEmbedding),
              s.x.ptr());
    fold_norm(fold0, cat, s.partials.ptr(), hid + size_t(r0 + o) * H,
              m.norm(h.norms, model::q38::StepHead::kHidden), s.x.as<uint16_t>() + H);
    linear_bf16(cx, kc, s, matrix(h.fc), s.x.as<uint16_t>(), n, 0, H, s.partials.as<float>(), H, &slab);
    fold_norm(kernels::residual::pf_res_fold_zero_variant(H, G), kernels::residual::pf_norm_finish_variant(H, G, G),
        s.partials.ptr(),
              s.resid.ptr(), m.norm(h.norms, model::q38::StepHead::kInput), s.x.ptr());
    linear_bf16(cx, kc, s, matrix(h.qkv), s.x.as<uint16_t>(), n, kv_n0, h.qkv.N, s.partials.as<float>(), h.qkv.N,
                &slab);
    // at the head's own heads (24 q / 4 kv), on the pass's own head Control
    attn_prep_chunk(cx, kc, s, head, n, hctl[p], s.partials.as<float>(), h.qk_norms.as<float>(), m.rope.as<float>(), kv, pages,
                    /*kv_only=*/false, /*int8_q=*/false, nullptr);
  }
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kAttnPrep);
}

}  // namespace model::q38
