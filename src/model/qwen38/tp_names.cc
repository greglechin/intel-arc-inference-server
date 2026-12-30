#include "model/qwen38/tp_names.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/verify_attn.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/prefill/int8_sizes.h"
#include "mqb/prefill/fp32_operands.h"

namespace model::q38 {
namespace {

using mqb::blocks::LinearId;
using Names = std::set<std::string>;

constexpr uint32_t kG = model::q38::DecodeScratchDims::kNormGroups, kT = model::q38::DecodeScratchDims::kAttnV2Blocks;

// A card's vocabulary half: its rows and the real ones among them.
uint32_t half_rows(const model::ModelDesc& d) { return d.lm_int8.shape.N; }
uint32_t half_used(const model::ModelDesc& d, uint32_t rank) {
  const uint32_t rows = half_rows(d), first = rank * rows;
  return d.vocab_used > first ? std::min(rows, d.vocab_used - first) : 0;
}

// the 16- and 32-row lists bind the ROWG build (groups of 8 rows).
std::string bf16(uint32_t M, uint32_t K, uint32_t N) {
  return M >= model::q38::DecodeScratchDims::kWideM ? kernels::linear::gemv_bf16_variant(8, K, N,
      kernels::linear::gemv_bf16_tiling(N), true)
                                        : kernels::linear::gemv_bf16_variant(M, K, N, kernels::linear::gemv_bf16_tiling(N));
}
// a row list past 8 rows (16 or 32: the deferred delta-net rows, the attention on DPAS, the 32-row landing).
bool wide(uint32_t M) { return M > model::q38::DecodeScratchDims::kM; }

// A KV binary's name in a list over the slots' KV pages (`paged`: its kernels::kv_paged twin) or contiguous KV.
std::string pg(const std::string& n, bool paged) { return paged ? kernels::kv_paged(n) : n; }

// The attention pair at M rows over a cache of q / kv heads: v2, and where a DPAS build exists at M (verify_attn_built) the DPAS kernel with the v2 binary's reduce at its key blocks; a slot's list of several (`paged`) the
// pool's one form at every M (pool_attn). `rows`: the row lists' v2 row build (paged) and the target's DPAS row
// build over runs at the pool's key blocks, the partials of 8-row groups for v2's reduce. `head`: the MTP head's
// draft attention (v2 in every list).
// `det` (--deterministic): one sequence's lists bind the pool's form too, unpaged.
void attention(Names& out, uint32_t M, bool kv8, uint32_t q, uint32_t kv, bool paged = false, bool rows = false,
               bool head = false, bool det = false) {
  if (rows) {
    if (!head) {
      out.insert(kernels::kv_paged(kernels::attention::attn_verify_dpas_rows_variant(kTpRowsAttnBlocks, kv8, q, kv)));
      out.insert(kernels::kv_paged(kernels::attention::attn_v2_rows_variant(8, kTpRowsAttnBlocks, kv8, q, kv)));
    }
    if (!wide(M)) out.insert(kernels::kv_paged(kernels::attention::attn_v2_rows_variant(M, kT, kv8, q, kv)));
    return;
  }
  const auto v2 = [&](uint32_t T) {
    return pg(kv8 ? kernels::attention::attn_v2_kv8_variant(M, T, q, kv) : kernels::attention::attn_v2_variant(M, T, q,
        kv), paged);
  };
  out.insert(v2(kT));
  if (verify_attn_built(M, kv8, q, kv)) {
    const uint32_t T = verify_attn_blocks(M);
    out.insert(pg(kernels::attention::attn_verify_dpas_variant(M, T, kv8, q, kv), paged));
    out.insert(v2(T));
  }
  if ((paged || det) && !head && pool_attn(M, q, kv)) {
    out.insert(pg(kernels::attention::attn_verify_dpas_variant(M, kPoolAttnBlocks, kv8, q, kv), paged));
    out.insert(v2(kPoolAttnBlocks));
  }
}

// A list's walk at M rows on card `rank` (record.cc): `defer` false binds delta_step, true
// (a verify list, whose rows stay pending: no state slot a row) delta_step_defer. `paged`: a sequence slot's list over the
// KV pages; `rows`: the row lists' walk (delta_step's row build, the KV writer and attention row builds,
// paged). `wide_taps`: the 16-row tap list of a block of 16 (bf16 KV, the deferred step, the attention in the one form
// at the pool's blocks). `mrope`: the KV writer's M-RoPE build (a vision tower loaded). `det`: --deterministic's
// lists (the bf16 wire and cards_step_send at every M, gate||up at its S at 32 rows, the pool's
// attention form unpaged).
void walk(Names& out, const model::ModelDesc& d, bool mrope, uint32_t M, bool kv8, uint32_t rank,
          bool defer, bool paged = false, bool rows = false, bool wide_taps = false, bool det = false) {
  const uint32_t H = d.hidden, k = d.gdn_k_heads, v = d.gdn_v_heads, q = d.fa_q_heads, kv = d.fa_kv_heads;
  out.insert(kernels::embedding::embed_gather_variant(M, H));
  out.insert(kernels::residual::prep_res_fold_variant(M, H, 0, kG));   // layer 0's input norm; every later fold is the crossing's
  out.insert(kernels::residual::prep_norm_finish_variant(M, H, kG, kG));
  out.insert(kernels::cards::tp_cross_variant(M, H, kG, d.shape(mqb::blocks::LinearId::Down).S, rank,
                                              kernels::cards::tp_landing_rows(M), wide(M) || det));
  // at one row: the row lists' form (the row walk keeps linear_step_int4)
  const auto tuning = [&](uint32_t K, uint32_t N, uint32_t S, uint32_t layout) -> const kernels::linear::SmallMTuning* {
    return M > 1 ? kernels::linear::small_m_tuning(K, N, S, layout)
           : !rows ? kernels::linear::pool_plain_tuning(K, N, S, layout)
                   : nullptr;
  };
  for (mqb::blocks::LinearId id : {mqb::blocks::LinearId::QkvZ, mqb::blocks::LinearId::OutProj, mqb::blocks::LinearId::Qkv, mqb::blocks::LinearId::OProj, mqb::blocks::LinearId::GateUp,
                      mqb::blocks::LinearId::Down}) {
    const mqb::blocks::GemvShape& s = d.shape(id);
    const uint32_t key_s = id == mqb::blocks::LinearId::GateUp ? kernels::linear::tp_gate_up_s(M, s.S, det) : s.S;
    const kernels::linear::SmallMTuning* t = tuning(s.K, s.N, key_s, s.layout);
    std::string n = t ? kernels::linear::gemm_sm_variant(M, *t) : kernels::linear::gemv_variant(M, s.K, s.N, s.S, s.layout);
    if (model::tp_row_parallel(id) && !wide(M) && !det) n = kernels::linear::tp_fold_send_variant(n, t != nullptr);
    out.insert(n);
    // the residual norm before it folded into its activation load
    if (t && kernels::linear::gemm_sm_norm_x(M, *t)) out.insert(kernels::linear::gemm_sm_norm_x_variant(M, *t, kG));
    if (id == mqb::blocks::LinearId::GateUp)
      out.insert(kernels::residual::gemm_sm_silu_variant(M, d.intermediate, t ?
          kernels::linear::gemm_sm_out_s(*t) : s.S, s.S));
  }
  const mqb::blocks::GemvShape& ab = d.shape(mqb::blocks::LinearId::AB);
  out.insert(bf16(M, ab.K, ab.N));
  if (rows && wide(M)) out.insert(kernels::delta::gdn_rows_prep_variant(d.gdn_layers, k, v));
  out.insert(rows && wide(M) ? kernels::delta::gdn_step_rows_wide_variant(d.gdn_layers, k, v)
             : rows    ? kernels::delta::gdn_step_rows_variant(M, d.gdn_layers, k, v)
             : wide_taps ? kernels::delta::gdn_step_defer_variant(M, d.gdn_layers, k, v)
             : defer ? kernels::delta::gdn_step_defer_variant(M, d.gdn_layers, k, v)
                     : kernels::delta::gdn_step_variant(M, k, v));
  out.insert(kernels::residual::prep_gated_head_variant(M, k, v));
  // with a vision tower the target's attention writer is the M-RoPE build (a request's images); the head's below keeps
  // index positions
  out.insert(rows  ? kernels::kv_paged(kernels::attention::attn_prep_rows_variant(M, false, kv8, q, kv, mrope))
             : kv8 ? pg(kernels::attention::attn_prep_kv8_variant(M, q, kv, mrope), paged)
                   : pg(kernels::attention::attn_prep_variant(M, q, kv, mrope), paged));
  if (wide_taps) {
    out.insert(kernels::attention::attn_verify_dpas_variant(M, kPoolAttnBlocks, false, q, kv));
    out.insert(kernels::attention::attn_v2_variant(M, kPoolAttnBlocks, q, kv));
    out.insert(kernels::attention::attn_v2_variant(M, kT, q, kv));
  } else {
    attention(out, M, kv8, q, kv, paged, rows, false, det && !paged && !rows);
  }
  const mqb::blocks::GemvShape& lm = d.lm_int8.shape;
  const kernels::linear::SmallMTuning* t = tuning(lm.K, lm.N, 1, 2);
  out.insert(t ? kernels::linear::gemm_sm_variant(M, *t) : kernels::linear::gemv_i8w_variant(M, lm.K, lm.N));
  out.insert(kernels::cards::tp_argmax_variant(M, half_rows(d), half_used(d, rank), rank * half_rows(d)));
}

// The MTP head's front at M rows, at its own (one-card) shapes: embed, the pre-fc norms, fc, input_layernorm, q||k||v
// and attention_step_prep - a verify list's tail and a draft list's start. `paged` / `rows` as walk's (the row lists' head KV
// fill and the row draft lists write the head's KV through its row build).
void head_front(Names& out, const model::ModelDesc& h, uint32_t M, bool kv8, bool paged = false, bool rows = false) {
  const uint32_t H = h.hidden;
  out.insert(kernels::embedding::embed_gather_variant(M, H));
  out.insert(kernels::residual::prep_res_fold_pair_variant(M, H, kG));
  out.insert(kernels::residual::prep_norm_finish_pair_variant(M, H, kG, kG));
  out.insert(bf16(M, 2 * H, H));
  out.insert(kernels::residual::prep_res_fold_zero_variant(M, H, kG));
  out.insert(kernels::residual::prep_norm_finish_variant(M, H, kG, kG));
  out.insert(bf16(M, H, h.fa_qkv_n()));
  out.insert(rows  ? kernels::kv_paged(kernels::attention::attn_prep_rows_variant(M, true, kv8, h.fa_q_heads, h.fa_kv_heads))
             : kv8 ? pg(kernels::attention::attn_prep_s1_kv8_variant(M, h.fa_q_heads, h.fa_kv_heads), paged)
                   : pg(kernels::attention::attn_prep_s1_variant(M, h.fa_q_heads, h.fa_kv_heads), paged));
}

// A draft list: the whole head, its lm_head the card's int8 half, cards/step.cl's argmax, and the half's draft probability
// (M = 1); or a row draft list (`rows`, M = 2..kTpDraftRows: the head's rows over its row table, no
// probability). `paged` as walk's.
void draft(Names& out, const model::ModelDesc& d, const model::ModelDesc& h, bool kv8, uint32_t rank, uint32_t M = 1,
           bool paged = false, bool rows = false) {
  const uint32_t H = h.hidden, I = h.mtp_intermediate;
  head_front(out, h, M, kv8, paged, rows);
  attention(out, M, kv8, h.fa_q_heads, h.fa_kv_heads, paged, rows, true);
  out.insert(bf16(M, h.fa_value_dim(), H));
  out.insert(kernels::residual::prep_res_fold_variant(M, H, 1, kG));
  out.insert(kernels::residual::prep_norm_finish_variant(M, H, kG, kG));
  out.insert(bf16(M, H, 2 * I));
  out.insert(kernels::residual::prep_silu_mul_s1_variant(M, I));
  out.insert(bf16(M, I, H));
  const mqb::blocks::GemvShape& lm = d.lm_int8.shape;
  const kernels::linear::SmallMTuning* t = M > 1 ? kernels::linear::small_m_tuning(lm.K, lm.N, 1, 2) : nullptr;
  out.insert(t ? kernels::linear::gemm_sm_variant(M, *t) : kernels::linear::gemv_i8w_variant(M, lm.K, lm.N));
  out.insert(kernels::cards::tp_argmax_variant(M, half_rows(d), half_used(d, rank), rank * half_rows(d)));
  if (!rows) out.insert(kernels::drafter::draft_prob_variant(half_rows(d), half_used(d, rank)));
}

Names decode_names(bool mrope) {
  Names out;
  const model::ModelDesc& h = model::qwen38();
  const model::ModelDesc& card = model::tp_card_desc(h);
  // the lists, and the same under --deterministic (det)
  for (bool det : {false, true})
    for (bool kv8 : {false, true})
      for (uint32_t rank = 0; rank < model::kTpSize; ++rank) {
        const auto fw = [&](uint32_t M, bool defer, bool paged = false, bool rows = false, bool wide_taps = false) {
          walk(out, card, mrope, M, kv8, rank, defer, paged, rows, wide_taps, det);
        };
        fw(1, false);
        for (uint32_t M = 1; M <= model::q38::MtpDims::kVerifyRows; ++M) {
          fw(M, true);
          head_front(out, h, M, kv8);
        }
        draft(out, card, h, kv8, rank);
        for (uint32_t M = 1; M <= model::q38::TapVerifyDims::kRows; ++M) fw(M, true);
        if (!kv8)   // a block of 16's tap list (k 8..15)
          fw(model::q38::DecodeScratchDims::kWideM, false, false, false, true);
        // several requests over the KV page pool: every slot's own lists above over its pages, the row
        // lists across slots with the head's KV fill (its gather is head_front's embedding_step), the row draft lists.
        fw(1, false, true);
        for (uint32_t M = 1; M <= model::q38::MtpDims::kVerifyRows; ++M) {
          fw(M, true, true);
          head_front(out, h, M, kv8, true);
        }
        draft(out, card, h, kv8, rank, 1, true);
        for (uint32_t M = 1; M <= model::q38::TapVerifyDims::kRows; ++M) fw(M, true, true);
        for (uint32_t M : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, model::q38::DecodeScratchDims::kWideRowsM}) {
          fw(M, false, true, true);
          head_front(out, h, M, kv8, true, true);
          // beside the MTP head the 2..8-row lists defer their delta-net rows too (the wide lists' pending rows)
          if (M <= model::q38::DecodeScratchDims::kM)
            out.insert(
                kernels::delta::gdn_step_rows_defer_variant(M, card.gdn_layers, card.gdn_k_heads, card.gdn_v_heads));
        }
        // a sequence's own verify lists keep its committed delta-net rows pending (the tap verify lists' M = 1..8, the
        // MTP lists' 1..4 among them); M = 1 also flushes a sequence's pending rows into its state
        for (uint32_t M = 1; M <= model::q38::TapVerifyDims::kRows; ++M)
          out.insert(kernels::delta::gdn_step_defer_variant(M, card.gdn_layers, card.gdn_k_heads, card.gdn_v_heads));
        for (uint32_t M = 2; M <= kTpDraftRows; ++M) draft(out, card, h, kv8, rank, M, true, true);
      }
  // the row lists of draft trees, in a build that has them
  for (bool kv8 : {false, true})
    if (rows_trees_built(card, kv8)) out.insert_range(rows_tree_names(card, kv8));
  return out;
}

Names prefill_names(bool mrope) {
  Names out;
  const model::ModelDesc& h = model::qwen38();
  const model::ModelDesc& d = model::tp_card_desc(h);
  const uint32_t H = d.hidden, G = model::q38::PrefillScratchDims::kNormGroups, k = d.gdn_k_heads, v = d.gdn_v_heads,
                 q = d.fa_q_heads, kv = d.fa_kv_heads;
  // The unit's norm: layer 0's after the embedding, every later one the fold of both cards' halves.
  out.insert(kernels::embedding::pf_embed_gather_variant(H));
  out.insert(kernels::residual::pf_res_fold_variant(H, 0, G));
  out.insert(kernels::residual::pf_norm_finish_variant(H, G, G));
  out.insert(kernels::cards::pf_tp_res_fold_variant(H, G));
  out.insert(kernels::cards::pf_tp_i8_variant(H, false, true));   // the halves as int8 rows, their sum folded by S_PREV 1
  out.insert(kernels::residual::pf_res_fold_variant(H, 1, G));
  out.insert(kernels::residual::pf_norm_finish_quant_variant(H, G));   // the int8 walk's MLP norm
  // The linears: the bf16 walk's dequantised slabs (both stores), the int8 walk's quantiser and requantiser.
  for (mqb::blocks::LinearId id : {mqb::blocks::LinearId::QkvZ, mqb::blocks::LinearId::OutProj, mqb::blocks::LinearId::Qkv, mqb::blocks::LinearId::OProj, mqb::blocks::LinearId::GateUp,
                      mqb::blocks::LinearId::Down}) {
    const mqb::blocks::GemvShape& s = d.shape(id);
    out.insert(kernels::linear::pf_dequant_slab_variant(s.K, s.N, s.layout));
    out.insert(kernels::linear::pf_dequant_slab_variant(s.K, s.N, s.layout, true));
    out.insert(kernels::linear::pf_quant_had_variant(s.K));
    out.insert(kernels::linear::pf_requant_rot_variant(s.layout, s.K != mqb::prefill::int8_padded_k(s.K)));
  }
  // The GDN chunk at the card's 8 / 24 heads: a||b on the dense GEMM and its gate, the ring's seed, the conv + l2norm
  // and the intra-chunk stages in one launch each, the 16-column scan on bf16 o and its sub-group head.
  const unsigned ab_n = d.shape(mqb::blocks::LinearId::AB).N;
  out.insert(kernels::linear::pf_route_slab_variant(H, ab_n));
  out.insert(kernels::delta::pf_gdn_gate_gemm_variant(k, v, kernels::linear::pf_route_slab_pitch(ab_n)));
  out.insert(kernels::delta::pf_gdn_conv_variant(k, v));
  out.insert(kernels::delta::pf_gdn_front_variant(k, v) + "_PL");
  out.insert(kernels::delta::pf_gdn_front_variant(k, v) + "_PL_PB");
  out.insert(kernels::delta::pf_gdn_intra_variant(k, v));
  out.insert(kernels::delta::pf_gdn_scan_variant(k, v) + "_OB_V16");
  out.insert(kernels::delta::pf_gated_head_variant(k, v) + "_OB");
  out.insert(kernels::delta::pf_gated_head_variant(k, v) + "_PB");
  // The attention at 12 / 2, every flash form its span-fold build (model/qwen38/attn.cc): bf16 KV (the flash, or
  // the split and its merge, then the gate) and int8 KV (the writer plain or with int8 q; the raw flash, the split in
  // place or over the widened rows, the int8-score pair and its two splits; the gate).
  using kernels::attention::span_fold;
  out.insert(kernels::attention::pf_attn_prep_q16_variant(q, kv, mrope));
  out.insert(span_fold(kernels::attention::pf_flash_attn_variant(q, kv)));
  out.insert(span_fold(kernels::attention::pf_flash_attn_split_variant(q, kv)));
  out.insert(span_fold(kernels::attention::pf_flash_merge_variant(q, kv)));
  out.insert(kernels::attention::pf_attn_variant(q, kv));
  out.insert(kernels::attention::pf_attn_prep_kv8_variant(q, kv, mrope));
  out.insert(span_fold(kernels::attention::pf_flash_attn_kv8_split_variant(q, kv)));
  out.insert(span_fold(kernels::attention::pf_flash_attn_kv8_raw_split_variant(q, kv)));
  out.insert(kernels::attention::pf_attn_prep_kv8_i8s_variant(q, kv, mrope));
  out.insert(span_fold(kernels::attention::pf_flash_attn_kv8_raw_pair_i8s_variant(q, kv)));
  out.insert(span_fold(kernels::attention::pf_flash_attn_kv8_split_i8s_variant(q, kv)));
  out.insert(span_fold(kernels::attention::pf_flash_attn_kv8_raw_split_i8s_variant(q, kv)));
  out.insert(span_fold(kernels::attention::pf_flash_attn_kv8_raw_variant(q, kv)));
  out.insert(kernels::attention::pf_attn_gate_kv8_variant(q, kv));
  // The MTP head's KV at its own shapes (step_tp_mtp_kv; its fc and q||k||v on the linear_prompt_bf16 slabs).
  out.insert(kernels::residual::pf_norm_finish_strided_variant(h.hidden, G, G, 2 * h.hidden));
  out.insert(kernels::residual::pf_res_fold_zero_variant(h.hidden, G));
  out.insert(kernels::attention::pf_attn_prep_q16_variant(h.fa_q_heads, h.fa_kv_heads));
  out.insert(kernels::attention::pf_attn_prep_kv8_variant(h.fa_q_heads, h.fa_kv_heads));
  // several requests: the writers and flash forms over a slot's KV pages (attn.h's paged twins), the
  // head's writers too.
  for (const std::string& n : {kernels::attention::pf_attn_prep_q16_variant(q, kv, mrope),
                               kernels::attention::pf_attn_prep_kv8_variant(q, kv, mrope),
                               kernels::attention::pf_attn_prep_kv8_i8s_variant(q, kv, mrope),
                               kernels::attention::pf_attn_prep_q16_variant(h.fa_q_heads, h.fa_kv_heads),
                               kernels::attention::pf_attn_prep_kv8_variant(h.fa_q_heads, h.fa_kv_heads)})
    out.insert(kernels::kv_paged(n));
  for (const std::string& n : {kernels::attention::pf_flash_attn_variant(q, kv),
      kernels::attention::pf_flash_attn_split_variant(q, kv),
                               kernels::attention::pf_flash_attn_kv8_raw_variant(q, kv),
                               kernels::attention::pf_flash_attn_kv8_split_variant(q, kv),
                               kernels::attention::pf_flash_attn_kv8_raw_split_variant(q, kv),
                               kernels::attention::pf_flash_attn_kv8_raw_pair_i8s_variant(q, kv),
                               kernels::attention::pf_flash_attn_kv8_split_i8s_variant(q, kv),
                               kernels::attention::pf_flash_attn_kv8_raw_split_i8s_variant(q, kv)})
    out.insert(span_fold(kernels::kv_paged(n)));
  // fp32_fused_operands(): the input norm's int8 rows rotated and quantised from fp32 (GDN's with its bf16 x);
  // fp32_operands(): the post-attention norm's (the same binary), the head's and the gate's; fp32_down(): down's
  // quantiser over the SwiGLU's fp32 rows.
  const std::string nq = kernels::residual::pf_norm_finish_quant_variant(H, G);
  if (mqb::prefill::fp32_fused_operands()) {
    out.insert(kernels::fp32_form(nq, true));
    out.insert(kernels::fp32_x_form(nq));
  }
  if (mqb::prefill::fp32_operands()) {
    out.insert(kernels::fp32_form(nq, true));
    out.insert(kernels::fp32_form(kernels::delta::pf_gated_head_variant(k, v) + "_OB", true));
    out.insert(kernels::fp32_form(kernels::delta::pf_gated_head_variant(k, v) + "_PB", true));
    out.insert(kernels::fp32_form(kernels::attention::pf_attn_variant(q, kv), true));
    out.insert(kernels::fp32_form(kernels::attention::pf_attn_gate_kv8_variant(q, kv), true));
  }
  if (mqb::prefill::fp32_down()) out.insert(kernels::fp32_form(kernels::linear::pf_quant_had_variant(d.shape(mqb::blocks::LinearId::Down).K), true));
  // The prompt's head (step_tp_head): the card's int8 half and cards/step.cl's argmax over it.
  out.insert(kernels::linear::gemv_i8w_variant(1, d.lm_int8.shape.K, d.lm_int8.shape.N));
  for (uint32_t rank = 0; rank < model::kTpSize; ++rank)
    out.insert(kernels::cards::tp_argmax_variant(1, half_rows(d), half_used(d, rank), rank * half_rows(d)));
  return out;
}

}  // namespace

const std::set<std::string>& tp_decode_names(bool mrope) {
  static const std::array<Names, 2> names = {decode_names(false), decode_names(true)};
  return names[mrope];
}

const std::set<std::string>& tp_prefill_names(bool mrope) {
  static const std::array<Names, 2> names = {prefill_names(false), prefill_names(true)};
  return names[mrope];
}

std::vector<std::string> rows_tree_names(const model::ModelDesc& d, bool kv8) {
  std::vector<std::string> names = {
      kernels::kv_paged(kernels::attention::attn_verify_dpas_rows_variant(kPoolAttnBlocks, kv8, d.fa_q_heads,
          d.fa_kv_heads)),
      kernels::delta::gdn_rows_prep_variant(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads),
      kernels::delta::gdn_step_rows_wide_variant(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads),
      kernels::delta::gdn_step_rows_defer_variant(DecodeScratchDims::kM, d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads)};
  for (std::string& n : names) n += kTreeForm;
  return names;
}

bool rows_trees_built(const model::ModelDesc& d, bool kv8) {
  return kernels::delta::gdn_defer_built(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads) &&
         std::ranges::all_of(rows_tree_names(d, kv8),
                             [](const std::string& n) { return std::filesystem::exists(kernels::path(n)); });
}

}  // namespace model::q38
