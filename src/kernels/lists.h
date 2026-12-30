#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"

// The binaries a pass or a list binds, over all folders.
namespace kernels {

// --kv-cache int8, Qwen4ExpDesc::kv8: a binary's int8-KV twin - attention_step_prep_* (attention/cache_int8.cl's writer at
// these heads), sparse_attention_step_M* and sparse_attention_prompt_* (their KV8 builds): name + "_KV8"; the prompt pass's q16 writer
// (and its _KVO), dense flash and gate: attention/cache_int8.cl's attention_prompt_prep_kv8[_KVO] / attention_prompt_kv8 / attention_prompt_gate_kv8 at the
inline std::string kv8_variant(const std::string& v) {
  const auto starts = [&](const char* p) { return v.rfind(p, 0) == 0; };
  if (starts("attention_step_prep_M") || starts("sparse_attention_step_M") || starts("sparse_attention_prompt_Q")) return v + "_KV8";
  if (starts("attention_prompt_prep_q16_")) return "attention_prompt_prep_kv8" + v.substr(std::string("attention_prompt_prep_q16").size());
  if (starts("attention_prompt_Q")) return "attention_prompt_kv8" + v.substr(std::string("attention_prompt").size());
  if (starts("attention_prompt_composed_Q")) return "attention_prompt_gate_kv8" + v.substr(std::string("attention_prompt_composed").size());
  return v;
}

// The int8-KV binary a list binds: kv8_variant's, the DPAS form where sparse_attention::qsa_kv8_dpas.
inline std::string list_kv8_variant(const std::string& v) { return kv8_variant(v) + (sparse_attention::qsa_kv8_dpas(v) ? "_DP" : ""); }

// A sparse flash also adds its _KV8_I8SQ build (sparse_attention/prompt.cl KV8_I8S_QIN): the sparse rows' int8 scores on a chunk
// with dense rows.
inline std::vector<std::string> kv8_variants(std::vector<std::string> v, bool kv8) {
  if (!kv8) return v;
  const size_t n = v.size();
  for (size_t i = 0; i < n; ++i) {
    if (v[i].rfind("sparse_attention_prompt_Q", 0) == 0) v.push_back(v[i] + "_KV8_I8SQ");
    v[i] = list_kv8_variant(v[i]);
  }
  return v;
}

// A dense set (sh.dense) lists no router, route or MoE binaries and no _Y combines (dense_variants has its MLP's), a set
// without PLE no PLE binaries.
inline std::vector<std::string> decode_variants(bool int8_head, bool ple_bf16_scale = true, const ShapeSet& sh = kFlashNext) {
  const unsigned S = residual::kHcSlicesInt4;
  std::vector<std::string> v = {
      embedding::embed_variant(1, sh),
      residual::hc_combine_norm_variant(1, residual::HcSrc::Embed, 0, true, sh),
      residual::hc_combine_norm_variant(1, residual::HcSrc::Slices, S, true, sh),
      residual::hc_combine_norm_variant(1, residual::HcSrc::None, 0, true, sh),
      residual::hc_down_variant(true, sh),
      residual::hc_down_variant(false, sh),
      residual::hc_up_mix_variant(1, true, true, sh, residual::up_mix_act(1, true, sh)),
      residual::hc_up_mix_variant(1, false, true, sh),
      linear::int4_linear_variant(1, sh.hidden, sh.qkvz_n(), 1, 0),   // the one-row rule: linear::kSmallMTuning's
      linear::ab_variant(sh),
      delta::gdn_variant(1, sh),
      residual::gated_head_shape_variant(1, sh),
      linear::int4_linear_variant(1, sh.z_n(), sh.hidden, 8, 0),      // row where built at M = 1, else linear_step_int4
      linear::int4_linear_variant(1, sh.hidden, sh.qkvg_n(), 2, 0),
      linear::idx_variant(sh),
      attention::attn_prep_shape_variant(1, 2u, sh),
      sparse_attention::qsa_variant(1, false, sh),
      sparse_attention::qsa_attn_variant(1, sh),
      int8_head ? linear::int8_linear_variant(1, sh.hidden, sh.vocab) : linear::lm_head_variant(false, sh),
      head::argmax1_variant(1),
      head::argmax2_variant(),
  };
  if (sh.experts)
    for (const std::string& n : {residual::hc_combine_norm_variant(1, residual::HcSrc::Y, 0, true, sh), residual::hc_combine_norm_variant(1, residual::HcSrc::Y, 0, false, sh),
                                 linear::router_variant(sh), experts::route_variant(1, sh),
                                 experts::moe_table_variant(1, false, false, experts::moe_union_one_row(sh), false, sh),
                                 experts::moe_table_variant(1, false, true, experts::moe_union_one_row(sh), false, sh),   // the expert tier's table form
                                 experts::expert_check_variant()})   // its load check (engine construction, not the list)
      v.push_back(n);
  if (sh.ple_heads)
    for (const std::string& n : {embedding::ple_gather_variant(1, ple_bf16_scale, false, sh),
                                 embedding::ple_gather_variant(1, true, true, sh),   // --n-gram-location ssd: the host-staged rows
                                 embedding::ple_block_variant(1, sh), linear::ple_kv_variant(sh)})
      v.push_back(n);
  return v;
}

// The rows at M (the main model's, int4): gate||up, the SiLU over the slices it writes, down, and the combines folding
// down's slices - with the norm (the next block, the final mixer) and without (_S<S>_NN: the two-card hand-off). `c` is
// the card's descriptor under tp (its half widths), else the model's; `sh` the model's shape set.
inline std::vector<std::string> dense_variants(const model::Qwen4ExpDesc& c, unsigned M, const ShapeSet& sh) {
  const mqb::blocks::GemvShape gu = c.linear(model::Q4LinearId::MlpGateUp).shape, dn = c.linear(model::Q4LinearId::MlpDown).shape;
  const auto row = [&](const mqb::blocks::GemvShape& s) {   // linear::int4_linear_variant's rule
    return M == 1 ? linear::pool_plain_tuning(s.K, s.N, s.S, 0) : linear::small_m_tuning(s.K, s.N, s.S, 0);
  };
  const linear::SmallMTuning *t = row(gu), *td = row(dn);
  const unsigned S = td ? linear::gemm_sm_out_s(*td) : dn.S;
  return {linear::int4_linear_variant(M, gu.K, gu.N, gu.S, 0), residual::dense_silu_variant(M, c.dense_inter, t ? linear::gemm_sm_out_s(*t) : gu.S),
          linear::int4_linear_variant(M, dn.K, dn.N, dn.S, 0), residual::hc_combine_norm_variant(M, residual::HcSrc::Slices, S, true, sh),
          residual::hc_combine_norm_variant(M, residual::HcSrc::Slices, S, false, sh)};
}

// The MTP head's dense MLP in a draft step (M = 1, bf16 - model::qwen4::q4_mtp_desc): linear_step_bf16 gate||up, the SiLU over its
// one slice, linear_step_bf16 down.
inline std::vector<std::string> dense_head_variants(const ShapeSet& sh) {
  return {linear::gemv_bf16_variant(1, sh.hidden, 2 * sh.dense, linear::gemv_bf16_tiling(2 * sh.dense)), residual::dense_silu_variant(1, sh.dense, 1),
          linear::gemv_bf16_variant(1, sh.dense, sh.hidden, linear::gemv_bf16_tiling(sh.hidden))};
}

// The descriptor's forms (int4 dense and shared: model::qwen4::q4_forms refuses any other) at its shape set.
inline std::vector<std::string> decode_variants(const model::Qwen4ExpDesc& d, bool int8_head, bool ple_bf16_scale = true) {
  std::vector<std::string> v = decode_variants(int8_head, ple_bf16_scale, shapes(d));
  if (d.dense())
    for (const std::string& n : dense_variants(d, 1, shapes(d))) v.push_back(n);
  return kv8_variants(v, d.kv8);
}
inline constexpr size_t kPfBatchBytes = size_t(512) << 20;   // gate||up: 513 blocks of 6,553,600 B, 81 a batch, 7
                                                             // batches; down: 3,276,800 B, 163 a batch, 4 (derived)

// Every binary a prefill chunk binds (model/qwen4/prompt.cc), for an attention form and the PLE scale
// form. The last row's head is decode's binaries (decode_variants: the capture checks them). Two cards add nothing (the
// chunk crosses by copy).
inline std::vector<std::string> prefill_variants(bool ple_bf16_scale = true, unsigned C = kPfC,
                                                const ShapeSet& sh = kFlashNext) {
  const bool wide = C > kPfC;
  std::vector<std::string> v = {
      embedding::pf_embed_variant(sh),
      residual::pf_hc_combine_norm_variant(residual::HcSrc::Embed, true, C, sh),
      residual::pf_hc_combine_norm_variant(residual::HcSrc::Slices, true, C, sh),
      residual::pf_hc_combine_norm_variant(residual::HcSrc::None, true, C, sh),
      residual::pf_hc_slab_variant(sh),
      linear::pf_gemm_variant(false),
      linear::pf_gemm_variant(false, wide),
      residual::pf_hc_up_gemm_variant(C, sh),
      residual::pf_hcfin_variant(wide, sh),
      linear::pf_ab_variant(sh),
      delta::pf_gdn_conv_variant(sh.gdn_k_heads, sh.gdn_v_heads),
      delta::pf_gdn_intra_variant(sh.gdn_k_heads, sh.gdn_v_heads),           // A / solve / W-U / A2 in one launch (Qwen3.8's binary)
      delta::pf_gdn_scan_variant(sh.gdn_k_heads, sh.gdn_v_heads) + "_OB",    // Qwen3.8's one-card scan (o as bf16 words) and front
      delta::pf_gdn_front_variant(sh.gdn_k_heads, sh.gdn_v_heads) + "_PL",   // MoE-model prefill phase 2: conv + l2norm in one launch
      delta::pf_gdn_front_variant(sh.gdn_k_heads, sh.gdn_v_heads) + "_PL_PB",   // a chunk past linear::kPfSmallMaxRows rows: qkv||z as bf16
      linear::pf_gemm_bf16c_variant(),
      linear::pf_gemm_bf16c_variant(wide),   // 4096-row chunk: linear_prompt_bf16_T0_B16_R
      delta::pf_gated_head_shape_variant(sh) + "_PB",
      linear::pf_ab_slab_variant(sh),         // a||b on the dense GEMM (the router's below)
      delta::pf_gdn_gate_gemm_shape_variant(sh),
      delta::pf_gated_head_shape_variant(sh),
      linear::pf_bf16_slab_shape_variant(sh.hidden, sh.idx_n()),
      attention::pf_attn_prep_shape_variant(sh),
      sparse_attention::pf_qsa_variant(C, false, sh),
      attention::pf_flash_shape_variant(sh),
      sparse_attention::pf_sparse_attn_variant(sh),
      attention::pf_gate_shape_variant(sh),
      linear::pf_int4_slab_variant(sh.hidden, sh.qkvz_n(), wide),
      linear::pf_int4_slab_variant(sh.hidden, sh.qkvg_n(), wide),
      linear::pf_int4_slab_variant(sh.z_n(), sh.hidden, wide),   // Qwen4-35B-A3B's 2048: whole slabs, a _BS form
      // a chunk of at most linear::kPfSmallMaxRows rows: the dense GEMMs as linear_prompt_bf16_short (mqb/prefill/gemm_l0.cc
      // linear::pf_small_tile: up to 896 rows, then up to 1024)
      linear::pf_gemm_small_variant(2, 2, 4, false),
      linear::pf_gemm_small_variant(4, 2, 4, false),
      // a chunk of at most 384 rows: the int4 dense linears read directly (mqb/prefill/gemm_l0.cc linear::pf_q4_tile)
      linear::pf_gemm_q4_variant(4, 1, 1, 0, false),
      linear::pf_gemm_q4_variant(8, 1, 2, 0, false),
  };
  if (sh.experts)
    for (const std::string& n : {
             residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, true, C, sh), residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, false, C, sh),
             linear::pf_router_slab_variant(sh),   // the router on the dense GEMM
             experts::pf_route_gemm_variant(sh), linear::pf_router_variant(sh), experts::route_variant(1, sh), experts::pf_moe_shape_variant(sh),
             experts::pf_moe_sort_mw_variant(sh.experts, sh.top_k),   // the sort and the fused GEMMs
             experts::pf_moe_gu_variant(false, sh),                   // the shared expert's rows from x
             linear::pf_gemm_silu_variant(),                // linear_prompt_silu_table: the gate||up's SiLU table
             experts::pf_moe_q4gemm_variant(sh.inter, sh.hidden, false),
             experts::pf_moe_gu_variant(true, sh),                    // the expert tier's table form
             experts::pf_moe_q4gemm_variant(sh.inter, sh.hidden, false, true)})
      v.push_back(n);
  if (sh.experts)
    v.push_back(residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, true, C, sh) + "_MOE");
  if (residual::pf_hc_down_tail(sh))
    for (unsigned m : {linear::kPfGemmTailM, 64u}) v.push_back(linear::pf_gemm_tail_variant(m));
  else
    v.push_back(linear::pf_gemm_m64_variant());
  residual::push_hc_norm_load(v,
                    {residual::pf_hc_combine_norm_variant(residual::HcSrc::Embed, true, C, sh),
                     residual::pf_hc_combine_norm_variant(residual::HcSrc::Slices, true, C, sh),
                     residual::pf_hc_combine_norm_variant(residual::HcSrc::None, true, C, sh),
                     residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, true, C, sh),
                     residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, true, C, sh) + "_MOE"},
                    sh);
  if (experts::pf_moe_gu_aix(sh))   // from kQ4AixMinRows rows: no gather
    for (bool table : {false, true}) v.push_back(experts::pf_moe_gu_aix_variant(table, sh));
  if (sh.ple_heads)
    for (const std::string& n : {embedding::pf_ple_gather_variant(ple_bf16_scale, C, false, sh),
                                 linear::pf_bf16_slab_shape_variant(sh.ple_e(), sh.ple_kv_n()), embedding::pf_ple_variant(C, sh)})
      v.push_back(n);
  return v;
}

// A dense model's prefill MLP - gate||up by the int4 slab dequant under linear_prompt_bf16_T0's SiLU epilogue (Qwen3.8-27B's
// linear_l0_silu pair), down by the slabs into the partials, the _S1_NN fold (one card's: under tp the crossing's fold
// is residual::tp_pf_fold_variant's, `fold` false). `c` the card's descriptor under tp, `sh` the model's shape set.
inline std::vector<std::string> pf_dense_variants(const model::Qwen4ExpDesc& c, unsigned C, bool fold = true,
                                                  const ShapeSet& sh = kFlashNext) {
  const bool wide = C > kPfC;
  const mqb::blocks::GemvShape gu = c.linear(model::Q4LinearId::MlpGateUp).shape, dn = c.linear(model::Q4LinearId::MlpDown).shape;
  std::vector<std::string> v = {linear::pf_int4_slab_variant(gu.K, gu.N, wide), linear::pf_gemm_silu_variant(),
                                linear::pf_gemm_silu_variant(wide), linear::pf_int4_slab_variant(dn.K, dn.N, wide)};
  if (fold) v.push_back(residual::pf_hc_combine_norm_variant(residual::HcSrc::Slices, false, C, sh));
  return v;
}
inline std::vector<std::string> prefill_variants(const model::Qwen4ExpDesc& d, bool ple_bf16_scale = true,
                                                unsigned C = kPfC) {
  std::vector<std::string> v = prefill_variants(ple_bf16_scale, C, shapes(d));
  if (d.dense())
    for (const std::string& n : pf_dense_variants(d, C, true, shapes(d))) v.push_back(n);
  return v;
}
inline std::vector<std::string> pf_int8_variants(const model::Qwen4ExpDesc& card, const ShapeSet& sh) {
  std::vector<std::string> v = {linear::pf_gemm_i8_variant(false), "linear_prompt_int8_B16", linear::pf_gemm_i8_m128_variant("linear_prompt_int8"),
                                linear::pf_gemm_i8_m128_variant("linear_prompt_int8_B16"), residual::pf_hcfin_i8_variant(card.hidden)};
  for (model::Q4LinearId id : {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut, model::Q4LinearId::QsaQkvg,
                               model::Q4LinearId::QsaO}) {
    const unsigned K = card.linear(id).shape.K;
    for (const std::string& b : {linear::pf_quant_had_variant(K), linear::pf_requant_rot_variant(card.linear(id).shape.layout, K % 1024 != 0)})
      if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
  }
  if (!card.dense()) {
    for (const char* q : {"_F32", "_F32_Q64"}) {
      for (unsigned C : {kPfC, kPfCWide, 8192u, kPfCMax}) v.push_back(residual::pf_hc_up_gemm_variant(C, sh) + q);
      for (bool wide : {false, true}) v.push_back(residual::pf_hcfin_variant(wide, sh) + q);
      if (residual::pf_hc_norm_load(sh)) v.push_back(residual::pf_hc_na_variant(true, sh) + q);
      v.push_back(residual::pf_hcfin_i8_variant(card.hidden) + q);
    }
    v.push_back(linear::pf_quant_had_variant(card.hidden) + "_F32");
    for (const char* pb : {"_F32", "_PB_F32"})
      v.push_back(delta::pf_gated_head_variant(card.gdn_k_heads, card.gdn_v_heads) + (card.gate_silu ? "_OB" : "_SIG_OB") +
                  pb);
    const std::string gate = attention::pf_attn_variant(card.q_heads, card.kv_heads);
    v.push_back((card.kv8 ? kv8_variant(gate) : gate) + "_F32");
  }
  if (experts::pf_moe_i8_built(experts::expert_dims(card)))
    for (bool table : {false, true}) {
      v.push_back(experts::pf_moe_i8_gu_variant(experts::expert_dims(card), table));
      v.push_back(experts::pf_moe_i8_gu_variant(experts::expert_dims(card), table) + "_F32");
      v.push_back(experts::pf_moe_i8_dn_variant(experts::expert_dims(card), table));
      if (card.forms.any_int3()) {   // an int3 layer's
        v.push_back(experts::pf_moe_i8_gu_variant(experts::expert_dims(card), table, true));
        v.push_back(experts::pf_moe_i8_gu_variant(experts::expert_dims(card), table, true) + "_F32");
        v.push_back(experts::pf_moe_i8_dn_variant(experts::expert_dims(card), table, true));
      }
    }
  if (card.forms.any_int3()) {   // an int3 layer's rotations from fp32 (q4_int3)
    v.push_back(experts::rot_x_quant_variant(sh));
    v.push_back(experts::tp_pf_rot_h_quant_variant(sh));
  }
  if (card.kv8) {   // over the int8 cache: the writer's int8 q and the sparse rows' int8 scores
    const std::string tag = "Q" + std::to_string(card.q_heads) + "KV" + std::to_string(card.kv_heads);
    v.push_back("attention_prompt_prep_kv8_" + tag + mr_tag(sh) + "_I8S");
    v.push_back("sparse_attention_prompt_" + tag + "_KV8_I8S");
  }
  return experts::x8_variants(std::move(v), card.forms.int8());
}
inline std::vector<std::string> tp_prefill_variants(const model::Qwen4ExpDesc& one, bool ple_bf16_scale = true,
                                                   unsigned C = kPfC) {
  const model::Qwen4ExpDesc c = model::q4_tp_card(one, 0);
  const bool wide = C > kPfC;
  const ShapeSet& sh = shapes(one);
  const unsigned gk = sh.gdn_k_heads / 2, gv = sh.gdn_v_heads / 2;
  std::vector<std::string> v = {
      embedding::pf_embed_variant(sh), residual::pf_hc_combine_norm_variant(residual::HcSrc::Embed, true, C, sh),
      residual::pf_hc_combine_norm_variant(residual::HcSrc::None, true, C, sh), residual::tp_pf_fold_variant(true, C, false, sh),
      residual::tp_pf_fold_variant(false, C, false, sh), residual::tp_head_fold_variant(sh), residual::pf_hc_slab_variant(sh),
      linear::pf_gemm_variant(false), linear::pf_gemm_variant(false, wide), residual::pf_hc_up_gemm_variant(C, sh), residual::pf_hcfin_variant(wide, sh),
      delta::pf_gdn_conv_variant(gk, gv), delta::pf_gdn_intra_variant(gk, gv), delta::tp_pf_gdn_scan_variant(sh),
      delta::pf_gdn_front_variant(gk, gv) + "_PL", delta::pf_gdn_front_variant(gk, gv) + "_PL_PB",
      linear::pf_gemm_bf16c_variant(), linear::pf_gemm_bf16c_variant(wide),
      delta::pf_gated_head_variant(gk, gv) + (one.gate_silu ? "_OB_PB" : "_SIG_OB_PB"),
      linear::pf_ab_slab_variant(sh), delta::pf_gdn_gate_gemm_variant(gk, gv, linear::kPfAbPitch),
      delta::pf_gated_head_variant(gk, gv) + (one.gate_silu ? "_OB" : "_SIG_OB"),
      linear::pf_bf16_slab_shape_variant(sh.hidden, sh.idx_n()), attention::tp_pf_attn_prep_variant(sh), sparse_attention::pf_qsa_variant(C, false, sh),
      attention::tp_pf_flash_variant(sh), sparse_attention::tp_pf_sparse_attn_variant(sh), attention::tp_pf_gate_variant(sh),
      linear::pf_gemm_small_variant(2, 2, 4, false), linear::pf_gemm_small_variant(4, 2, 4, false),   // chunks of <= 1024 rows
      linear::pf_gemm_q4_variant(4, 1, 1, 0, false), linear::pf_gemm_q4_variant(8, 1, 2, 0, false)};   // <= 384 rows: int4 read directly
  if (sh.experts)
    for (const std::string& n :
         {residual::tp_pf_fold_variant(true, C, true, sh), residual::tp_pf_fold_variant(false, C, true, sh), linear::pf_router_slab_variant(sh),
          experts::pf_route_gemm_variant(sh), experts::pf_moe_shape_variant(sh), experts::pf_moe_sort_mw_variant(sh.experts, sh.top_k),
          experts::tp_pf_moe_gu_variant(false, sh), experts::tp_pf_moe_dn_variant(false, sh), experts::tp_pf_moe_gu_variant(true, sh),
          experts::tp_pf_moe_dn_variant(true, sh), experts::tp_pf_combine_variant(sh),
          // the partial sums crossing as int8 rows (mqb/fiber/ubers_meer_fiber.h): the two halves added, their fold
          cards::pf_tp_i8_variant(sh.hidden), residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, true, C, sh),
          residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, false, C, sh), residual::hc_combine_norm_variant(1, residual::HcSrc::Y, 0, true, sh)})
      v.push_back(n);
  if (sh.experts && one.forms.any_int3()) {   // an int3 layer's GEMMs and rotations
    for (bool table : {false, true}) {
      v.push_back(experts::tp_pf_moe_gu_variant(table, sh, true));
      v.push_back(experts::tp_pf_moe_dn_variant(table, sh, true));
    }
    v.push_back(experts::rot_x_variant(sh));
    v.push_back(experts::tp_pf_rot_h_variant(sh));
  }
  if (experts::tp_pf_moe_gu_aix(sh))   // from kQ4AixMinRows rows: no gather
    for (bool table : {false, true}) v.push_back(experts::tp_pf_moe_gu_aix_variant(table, sh));
  if (experts::tp_pf_moe_gu_aix(sh)) v.push_back(experts::tp_pf_moe_cmb_variant(sh));   // experts::tp_pf_moe_cmb's binary
  if (residual::pf_hc_down_tail(sh))
    for (unsigned m : {linear::kPfGemmTailM, 64u}) v.push_back(linear::pf_gemm_tail_variant(m));
  else
    v.push_back(linear::pf_gemm_m64_variant());
  residual::push_hc_norm_load(v,
                    {residual::pf_hc_combine_norm_variant(residual::HcSrc::Embed, true, C, sh),
                     residual::pf_hc_combine_norm_variant(residual::HcSrc::None, true, C, sh), residual::tp_pf_fold_variant(true, C, false, sh),
                     residual::tp_pf_fold_variant(true, C, true, sh)},
                    sh);
  if (sh.experts && residual::pf_hc_norm_load(sh)) v.push_back(residual::pf_hc_combine_norm_variant(residual::HcSrc::Y, true, C, sh) + "_RS");
  if (sh.ple_heads)
    for (const std::string& n : {embedding::pf_ple_gather_variant(ple_bf16_scale, C, false, sh),
                                 linear::pf_bf16_slab_shape_variant(sh.ple_e(), sh.ple_kv_n()), embedding::pf_ple_variant(C, sh)})
      v.push_back(n);
  for (const model::Q4LinearId id :
       {model::Q4LinearId::GdnQkvz, model::Q4LinearId::QsaQkvg, model::Q4LinearId::GdnOut}) {
    const model::Q4Linear l = c.linear(id);
    v.push_back(linear::pf_int4_slab_variant(l.shape.K, l.shape.N, wide, l.shape.layout));
  }
  if (one.dense())   // the card's gate||up half; down is out_proj's half, its crossing the mixer's
    for (const std::string& n : pf_dense_variants(c, C, false, sh)) v.push_back(n);
  return experts::x8_variants(std::move(v), one.forms.int8());
}

// Every binary a verify list at M binds (one device or the last of two: the union), for the head form, the PLE
// scale form. Two cards add nothing new (the materialising _Y_NN is every list's).
inline std::vector<std::string> verify_variants(unsigned M, bool int8_head, bool ple_bf16_scale,
                                                const ShapeSet& sh = kFlashNext) {
  const unsigned S = residual::kHcSlicesInt4;
  std::vector<std::string> v = {
      embedding::embed_variant(M, sh),
      residual::hc_combine_norm_variant(M, residual::HcSrc::Embed, 0, true, sh),
      residual::hc_combine_norm_variant(M, residual::HcSrc::Slices, S, true, sh),
      residual::hc_combine_norm_variant(M, residual::HcSrc::None, 0, true, sh),
      residual::hc_down_i8_variant(M, true, residual::up_mix_act(M, true, sh), sh, residual::hc_down_i8_mr(M)),
      residual::hc_down_i8_variant(M, false, residual::up_mix_act(M, false, sh), sh, residual::hc_down_i8_mr(M)),
      residual::hc_up_mix_variant(M, true, true, sh, residual::up_mix_act(M, true, sh)),
      residual::hc_up_mix_variant(M, false, true, sh),
      linear::qkvz_m_variant(M, sh),
      linear::ab_m_variant(M, sh),
      delta::gdn_defer_variant(M, sh),
      residual::gated_head_shape_variant(M, sh),
      linear::out_m_variant(M, sh),
      linear::qkvg_m_variant(M, true, sh),
      linear::bf16_m_variant(M, sh.hidden, sh.idx_n()),
      attention::attn_prep_shape_variant(M, 2u, sh),
      sparse_attention::qsa_variant(M, false, sh),
      sparse_attention::qsa_attn_variant(M, sh),
      linear::lm_head_m_variant(M, int8_head, sh),
      head::argmax1_variant(M),
      head::argmax2_variant(),
      // the head's KV pass
      drafter::mtp_variant(M, false, sh),
      linear::fc_variant(M, sh),
      linear::fc_variant(kMtpVerifyRows, sh),
      linear::qkvg_m_variant(M, false, sh),
      attention::attn_prep_shape_variant(M, 1u, sh),
  };
  if (sh.experts)
    for (const std::string& n : {residual::hc_combine_norm_variant(M, residual::HcSrc::Y, 0, true, sh), residual::hc_combine_norm_variant(M, residual::HcSrc::Y, 0, false, sh),
                                 linear::bf16_m_variant(M, sh.hidden, router_n(sh)), experts::route_variant(M, sh),
                                 experts::moe_table_variant(M, false, false, M > 1 || experts::moe_union_one_row(sh), false, sh),   // the union read
                                 experts::moe_table_variant(M, false, true, M > 1 || experts::moe_union_one_row(sh), false, sh)})
      v.push_back(n);
  if (sh.ple_heads)
    for (const std::string& n : {embedding::ple_gather_variant(M, ple_bf16_scale, false, sh),
                                 embedding::ple_gather_variant(M, true, true, sh),   // --n-gram-location ssd
                                 linear::bf16_m_variant(M, sh.ple_e(), sh.ple_kv_n()),
                                 M == 1 ? embedding::ple_block_variant(1, sh) : embedding::pf_ple_verify_variant(sh)})
      v.push_back(n);
  return v;
}

inline std::vector<std::string> verify_variants(const model::Qwen4ExpDesc& d, unsigned M, bool int8_head,
                                                bool ple_bf16_scale) {
  std::vector<std::string> v = verify_variants(M, int8_head, ple_bf16_scale, shapes(d));
  if (d.dense())
    for (const std::string& n : dense_variants(d, M, shapes(d))) v.push_back(n);
  return kv8_variants(v, d.kv8);
}
inline constexpr unsigned kDfRows = 8;

// A tp card's list over five to eight requests beside the drafter (q4m): every request its kMtpVerifyRows rows at
// slot x 4, one list a card whichever of them step (model::qwen4::kTpRows); over nine to sixteen requests the
// same list at 64 rows (kTpRows64).
inline constexpr unsigned kTpRows = 32;
inline constexpr unsigned kTpRows64 = 64;

// whether M is one of those lists' rows
inline constexpr bool tp_deep_rows(unsigned M) { return M == kTpRows || M == kTpRows64; }

// `head`: the MTP head's KV pass in the list (the drafter's lists have none).
inline std::vector<std::string> wide_variants(const model::Qwen4ExpDesc& d, bool int8_head, bool ple_bf16_scale,
                                              unsigned M = kWideRows, bool head = true) {
  const unsigned S = residual::kHcSlicesInt4;
  const ShapeSet& sh = shapes(d);
  std::vector<std::string> v = {
      embedding::embed_variant(M, sh),
      residual::hc_combine_norm_variant(M, residual::HcSrc::Embed, 0, true, sh),
      residual::hc_combine_norm_variant(M, residual::HcSrc::Slices, S, true, sh),
      residual::hc_combine_norm_variant(M, residual::HcSrc::None, 0, true, sh),
      residual::hc_down_i8_variant(M, true, residual::up_mix_act(M, true, sh), sh, residual::hc_down_i8_mr(M)),
      residual::hc_down_i8_variant(M, false, residual::up_mix_act(M, false, sh), sh, residual::hc_down_i8_mr(M)),
      residual::hc_up_mix_variant(M, true, true, sh, residual::up_mix_act(M, true, sh)),
      residual::hc_up_mix_variant(M, false, true, sh),
      linear::qkvz_m_variant(M, sh),
      linear::ab_m_variant(M, sh),
      delta::gdn_defer_variant(M, sh),
      residual::gated_head_shape_variant(M, sh),
      linear::out_m_variant(M, sh),
      linear::qkvg_m_variant(M, true, sh),
      linear::bf16_m_variant(M, sh.hidden, sh.idx_n()),
      attention::attn_prep_shape_variant(M, 2u, sh),
      sparse_attention::wide_qsa_variant(M, sh),
      sparse_attention::qsa_attn_variant(M, sh),
      linear::lm_head_m_variant(M, int8_head, sh),
      head::argmax1_variant(M),
      head::argmax_stage2_variant(M),
  };
  if (sh.experts)
    for (const std::string& n : {residual::hc_combine_norm_variant(M, residual::HcSrc::Y, 0, true, sh), residual::hc_combine_norm_variant(M, residual::HcSrc::Y, 0, false, sh),
                                 linear::bf16_m_variant(M, sh.hidden, router_n(sh)), experts::route_variant(M, sh),
                                 experts::wide_moe_variant(M, false, false, sh), experts::wide_moe_variant(M, true, false, sh),
                                 experts::wide_moe_tail_variant(M, sh)})
      v.push_back(n);
  if (sh.ple_heads)
    for (const std::string& n : {embedding::pf_ple_gather_variant(ple_bf16_scale, M, false, sh),
                                 embedding::pf_ple_gather_variant(true, M, true, sh),   // --n-gram-location ssd
                                 linear::bf16_m_variant(M, sh.ple_e(), sh.ple_kv_n()), embedding::wide_ple_variant(M, sh)})
      v.push_back(n);
  if (d.dense())
    for (const std::string& n : dense_variants(d, M, sh)) v.push_back(n);
  if (head)   // the head's KV pass
    for (const std::string& h : {drafter::mtp_variant(M, false, sh), linear::fc_variant(M, sh), linear::fc_variant(kMtpVerifyRows, sh),
                                 linear::qkvg_m_variant(M, false, sh), attention::attn_prep_shape_variant(M, 1u, sh)})
      v.push_back(h);
  return kv8_variants(v, d.kv8);
}

// (bf16 KV names: kv8_variants gives the int8 KV twins.)
// `sh`: the model's shape set (the card's widths are half its heads, expert width and vocabulary).
// At kTpRows (q4m's and Flash-Next's list over five to eight requests) the shared rows' binaries: linear_rows_wide's row chunk (out_proj /
// o_proj with the send to the 32-row landing), the crossing's sum, the GDN step over up to 8 runs (_RUNS8), the rows
// form's MoE (experts::tp_rows_moe_variant), no HC tails (ShapeSet::hc_tail_rows is 16); tp_rows_variants the replicated ones.
// At kTpRows64 (nine to sixteen requests) the same at 64 rows over up to 16 runs (_RUNS16).
inline std::vector<std::string> tp_wide_variants(const model::Qwen4ExpDesc& card, unsigned rank, bool table,
                                                 unsigned M = kWideRows, const ShapeSet& sh = kFlashNext) {
  const unsigned L = card.linear(model::Q4LinearId::GdnQkvz).shape.layout;   // 4 on the W8A16 export
  if (tp_deep_rows(M)) {
    std::vector<std::string> v = {
        linear::gemm_sm_variant(M, *linear::small_m_tuning(sh.hidden, card.qkvz_n(), 1, L)),
        linear::gemm_sm_variant(M, *linear::small_m_tuning(sh.hidden, card.qkvg_n(), 2, L)),
        linear::tp_wide_out_variant(card.q_n(), M, sh, L),
        cards::tp_wide_sum_variant(rank, M, sh),
        delta::tp_gdn_defer_runs_variant(kMtpVerifyRows, M / kMtpVerifyRows, sh),
        residual::tp_gated_head_shape_variant(M, card.gate_silu, sh),
        attention::tp_attn_prep_variant(M, sh),
        sparse_attention::tp_qsa_attn_variant(M, sh),
        experts::tp_rows_moe_variant(M, table, sh),
        linear::tp_head_variant(M, sh.hidden, card.vocab),
        cards::tp_argmax_variant(M, card.vocab, card.vocab_used, rank * card.vocab),
        cards::tp_argmax_variant(kDfRows, card.vocab, card.vocab_used, rank * card.vocab),   // each run's stage 2
    };
    if (card.gdn_z_n() != card.q_n()) v.push_back(linear::tp_wide_out_variant(card.gdn_z_n(), M, sh, L));
    if (card.forms.any_int3())
      for (const std::string& n : {experts::tp_rows_moe_variant(M, table, sh) + "_X3", experts::rot_x_variant(sh), experts::rot_h_variant(M, true, sh)})
        v.push_back(n);
    return experts::x8_variants(std::move(v), card.forms.int8());
  }
  std::vector<std::string> v = {
      linear::gemm_sm_variant(M, *linear::small_m_tuning(sh.hidden, card.qkvz_n(), 1, L)),
      linear::gemm_sm_variant(M, *linear::small_m_tuning(sh.hidden, card.qkvg_n(), 2, L)),
      linear::tp_wide_out_variant(card.q_n(), M, sh, L),
      cards::tp_wide_sum_variant(rank, M, sh),
      delta::tp_gdn_defer_variant(M, sh),
      residual::tp_gated_head_shape_variant(M, card.gate_silu, sh),
      attention::tp_attn_prep_variant(M, sh),
      sparse_attention::tp_qsa_attn_variant(M, sh),
      experts::tp_wide_moe_variant(M, table, false, sh),
      experts::tp_wide_moe_tail_variant(M, sh),
      cards::tp_wide_sum_tail_variant(rank, M, sh),
      cards::tp_wide_moe_cross_variant(rank, M, sh),
      linear::tp_head_variant(M, sh.hidden, card.vocab),
      cards::tp_argmax_variant(M, card.vocab, card.vocab_used, rank * card.vocab),
  };
  if (card.gdn_z_n() != card.q_n()) v.push_back(linear::tp_wide_out_variant(card.gdn_z_n(), M, sh, L));   // out_proj's K
  if (card.forms.any_int3())
    for (const std::string& n : {experts::tp_wide_moe_variant(M, table, false, sh) + "_X3", experts::rot_x_variant(sh), experts::rot_h_variant(M, true, sh)})
      v.push_back(n);
  return experts::x8_variants(std::move(v), card.forms.int8());
}

// The replicated rows' one-card binaries a tp card's kTpRows (or kTpRows64) list binds: the embedding from
// Control::deep_cur, the combines and norms, the HC down / up-mix pairs, the route (its bf16 GEMVs are the 16-row
// list's row groups).
inline std::vector<std::string> tp_rows_variants(const ShapeSet& sh, unsigned M = kTpRows) {
  std::vector<std::string> v = {embedding::embed_variant(M, sh), experts::route_variant(M, sh)};
  for (residual::HcSrc src : {residual::HcSrc::Embed, residual::HcSrc::Slices, residual::HcSrc::Y}) v.push_back(residual::hc_combine_norm_variant(M, src, 1, true, sh));
  for (bool inject : {true, false}) {
    v.push_back(residual::hc_up_mix_variant(M, inject, true, sh));
    v.push_back(residual::hc_down_i8_variant(M, inject, residual::up_mix_act(M, inject, sh), sh, residual::hc_down_i8_mr(M)));
  }
  if (sh.ple_heads) {   // the PLE prologue's _Y_NN, the next combine's _X
    v.push_back(residual::hc_combine_norm_variant(M, residual::HcSrc::Y, 1, false, sh));
    v.push_back(residual::hc_combine_norm_variant(M, residual::HcSrc::None, 1, true, sh));
  }
  return v;
}

// Every binary a tensor-parallel card's decode (M = 1) or verify (M = 1..4) list binds at rank `rank` (the card's halves
// and the replicated one-card rows; the MoE's union read unless `per_row`), bf16 KV - model/qwen4/load_check.cc
// asks for them, and tests/kernels/qwen4exp_variant_names_test.cc against a set's tp block. The
// linears and the head's half are the wide lists' linear_rows rows at every M (out_proj / o_proj's with the send, cards_step_sum
// over its one slice), so a row's bits do not depend on the list that computes it.
inline std::vector<std::string> tp_decode_variants(const model::Qwen4ExpDesc& one, unsigned rank, bool table, unsigned M,
                                                   bool verify, bool per_row = false) {
  const ShapeSet& sh = shapes(one);
  const model::Qwen4ExpDesc c = model::q4_tp_card(one, rank);
  const unsigned L = c.linear(model::Q4LinearId::GdnQkvz).shape.layout;   // 4 on the W8A16 export
  std::vector<std::string> v = {
      embedding::embed_variant(M, sh), verify ? delta::tp_gdn_defer_variant(M, sh) : delta::tp_gdn_variant(sh),
      residual::tp_gated_head_shape_variant(M, one.gate_silu, sh), attention::tp_attn_prep_variant(M, sh), sparse_attention::tp_qsa_attn_variant(M, sh),
      cards::tp_wide_sum_variant(rank, M, sh), residual::hc_combine_norm_variant(M, residual::HcSrc::Slices, 1, true, sh),
      sparse_attention::qsa_variant(M, false, sh), linear::gemm_sm_variant(M, *linear::small_m_tuning(one.hidden, c.qkvz_n(), 1, L)),
      linear::gemm_sm_variant(M, *linear::small_m_tuning(one.hidden, c.qkvg_n(), 2, L)),
      linear::tp_wide_out_variant(c.q_n(), M, sh, L), linear::tp_head_variant(M, one.hidden, c.vocab),
      cards::tp_argmax_variant(M, c.vocab, c.vocab_used, rank * c.vocab)};
  if (c.gdn_z_n() != c.q_n()) v.push_back(linear::tp_wide_out_variant(c.gdn_z_n(), M, sh, L));   // out_proj's K beside o_proj's
  if (verify && M > 1 && sh.ple_heads) v.push_back(embedding::pf_ple_verify_variant(sh));
  if (one.dense()) {   // the card's gate||up half and its SiLU, the PLE prologue's fold of cards_step_sum's row
    const mqb::blocks::GemvShape gu = c.linear(model::Q4LinearId::MlpGateUp).shape;
    v.push_back(linear::gemv_variant(M, gu.K, gu.N, gu.S, 0));
    v.push_back(residual::dense_silu_variant(M, c.dense_inter, gu.S));
    v.push_back(residual::hc_combine_norm_variant(M, residual::HcSrc::Slices, 1, false, sh));
  } else {
    v.push_back(experts::tp_moe_mail_variant(table, M, false, false, sh));   // experts_step_table_finish_mail (and the per-row MoE)
    v.push_back(experts::tp_moe_mail_variant(table, M, (M > 1 || experts::moe_union_one_row(sh)) && !per_row, false, sh));
    v.push_back(experts::route_variant(M, sh));
    if (one.forms.any_int3()) {   // an int3 layer's MoE (the per-row and union binaries) and its rotations
      v.push_back(experts::tp_moe_mail_variant(table, M, false, false, sh, true));
      v.push_back(experts::tp_moe_mail_variant(table, M, M > 1 && !per_row, false, sh, true));
      v.push_back(experts::rot_x_variant(sh));
      v.push_back(experts::rot_h_variant(M, true, sh));
    }
  }
  return experts::x8_variants(std::move(v), one.forms.int8());
}

// Every binary a draft step binds (the last device, M = 1): the head's layer is bf16 dense and bf16 shared
// (model::qwen4::q4_mtp_desc) with int4 experts, whatever the main model's form.
// A dense set's head runs its dense MLP (bf16, dense_head_variants; the final mixer folds its one slice) in place of
// the router, the route and the MoE.
inline std::vector<std::string> draft_variants(bool int8_head, const ShapeSet& sh = kFlashNext) {
  std::vector<std::string> v = {
      drafter::mtp_variant(1, false, sh),
      linear::fc_variant(1, sh),
      linear::fc_variant(kMtpVerifyRows, sh),
      residual::hc_combine_norm_variant(1, residual::HcSrc::None, 0, true, sh),
      residual::hc_combine_norm_variant(1, residual::HcSrc::Slices, 1, true, sh),
      residual::hc_down_variant(true, sh),
      residual::hc_down_variant(false, sh),
      residual::hc_up_mix_variant(1, true, true, sh, residual::up_mix_act(1, true, sh)),
      residual::hc_up_mix_variant(1, false, true, sh),
      linear::qkvg_variant(false, 2, sh),
      linear::idx_variant(sh),
      attention::attn_prep_shape_variant(1, 1u, sh),
      sparse_attention::qsa_variant(1, false, sh),
      sparse_attention::qsa_attn_variant(1, sh),
      linear::out_variant(false, 8, sh),
      linear::lm_head_variant(int8_head, sh),
      head::argmax1_variant(1),
      head::argmax2_variant(),
      drafter::draft_prob_variant(kFlashNext.vocab, kVocabUsed)};   // the head's probability for the step-K choice
  if (sh.dense)
    for (const std::string& n : dense_head_variants(sh)) v.push_back(n);
  else
    for (const std::string& n : {residual::hc_combine_norm_variant(1, residual::HcSrc::Y, 0, true, sh), linear::router_variant(sh), experts::route_variant(1, sh),
                                 experts::moe_table_variant(1, true, false, false, false, sh)})
      v.push_back(n);
  return v;
}

// Every binary a draft step over several requests binds at M rows (2..kMtpVerifyRows): the head layer's walk at M rows - the verify list's linears, hyper-connection sources and head at
// M, the head's bf16 o projection and its bf16-shared MoE - and each request's attention alone at M = 1.
inline std::vector<std::string> draft_rows_variants(unsigned M, bool int8_head, const ShapeSet& sh = kFlashNext) {
  std::vector<std::string> v = draft_variants(int8_head, sh);
  for (const std::string& n : verify_variants(M, int8_head, true, sh)) v.push_back(n);
  if (int8_head) v.push_back(linear::gemv_i8w_variant(M, sh.hidden, sh.vocab));   // the draft's head is the one-row step's kernel
  for (const std::string& n : {linear::bf16_m_variant(M, sh.z_n(), sh.hidden), residual::hc_combine_norm_variant(M, residual::HcSrc::Slices, 1, true, sh),
                               experts::moe_table_variant(M, true, false, false, false, sh)})
    v.push_back(n);
  return v;
}

// Every binary the prefill's head pass binds (the last device, a chunk).
inline std::vector<std::string> mtp_prefill_variants(unsigned C = kPfC, const ShapeSet& sh = kFlashNext) {
  return {drafter::mtp_variant(C, true, sh),
          linear::pf_bf16_slab_shape_variant(sh.hidden, sh.hidden),
          linear::pf_gemm_variant(false),
          linear::pf_gemm_variant(false, C > kPfC),
          residual::pf_hc_combine_norm_variant(residual::HcSrc::None, true, C, sh),
          // the chunk's rows of R materialised: the MoE's _Y_NN, or a dense model's down slices
          residual::pf_hc_combine_norm_variant(sh.dense ? residual::HcSrc::Slices : residual::HcSrc::Y, false, C, sh),
          residual::pf_hc_slab_variant(sh),
          residual::pf_hc_up_mix_variant(C, true, sh),
          linear::pf_bf16_slab_shape_variant(sh.hidden, sh.qkvg_n()),
          linear::pf_bf16_slab_shape_variant(sh.hidden, sh.idx_n()),
          attention::kv_only(attention::pf_attn_prep_shape_variant(sh, true)),   // the kv heads only
          sparse_attention::pf_qsa_variant(C, false, sh, true),
          residual::hc_combine_norm_variant(1, residual::HcSrc::None, 0, true, sh)};   // q4_prompt_head's final mixer over R (H materialised)
}

// The KV page pool (`--max-num-seqs`, model::qwen4's pool form): every binary a pool-form list binds that
// reads or writes the QSA layers' K / V, their int8 scales or the indexer's compressed keys (the MTP head's too) is the
// paged twin of the contiguous one, kv_paged's `_PG<page>` - src/kernels/CMakeLists.txt's pool block builds
// each at its command line plus -DKV_PAGED, the request's page table a last argument. Flash-Next's set: the decode /
// verify rows 1 (and 2..4 with `mtp`, 5..8 and 16 with `m8`), the prompt pass's indexer at every chunk width, its
// writers, dense flash and sparse flash, `kv8`'s int8 forms, `tp` a card's 12 / 1 heads (and its 32-row list's 8 runs
// with `m8`). Another set (`sh`): the same
// at its heads, its 16-row list, and the 8-row ones only where it has a drafter (q4m; its tp card lists 1..4 and 16 rows).
// tests/kernels/
// qwen4exp_pool_names_test.cc holds it equal to the block's list (B70_Q4EXP_POOL_KERNELS, B70_Q4EXP_POOL_KERNELS_<set>).
inline std::vector<std::string> pool_variants(bool kv8, bool tp, bool mtp, bool m8, const ShapeSet& sh = kFlashNext) {
  std::vector<std::string> v;
  const auto add = [&](const std::string& n) { v.push_back(kv_paged(n)); };
  std::vector<unsigned> rows{1};
  if (mtp) rows.insert(rows.end(), {2u, 3u, 4u});
  if (mtp && m8 && (is_set(sh, kFlashNext) || is_set(sh, kQwen4Moe))) rows.insert(rows.end(), {5u, 6u, 7u, 8u});
  if (mtp && m8) rows.push_back(kWideRows);
  for (const unsigned M : rows) {
    const std::vector<std::string> one = {attention::attn_prep_shape_variant(M, 2, sh), attention::attn_prep_shape_variant(M, 1, sh),
                                          sparse_attention::qsa_attn_variant(M, sh)};
    for (const std::string& n : one) {
      add(n);
      if (kv8) add(list_kv8_variant(n));
    }
    add(M <= kMtpVerifyRows ? sparse_attention::qsa_variant(M, false, sh) : sparse_attention::wide_qsa_variant(M, sh));
    // a set's card lists: 1..4 and 16 rows, and Qwen4-35B-A3B's drafter lists 5..8 (two tp requests at K <= 7)
    if (tp && (is_set(sh, kFlashNext) || is_set(sh, kQwen4Moe) || M <= kMtpVerifyRows || M == kWideRows))
      for (const std::string& n : {attention::tp_attn_prep_variant(M, sh), sparse_attention::tp_qsa_attn_variant(M, sh)}) {
        add(n);
        if (kv8) add(list_kv8_variant(n));
      }
    // a MoE set's lists over several requests' verifies - 16 rows, and the drafter sets' 8 for two requests at 4 rows
    // beside the drafter: the K / V write, the indexer and selection and the attention over every run in one launch
    // (runs_variant), one card and the tp card; the MTP head's K / V write over the 16 rows' runs too (its
    // q||gate||k||v bf16, S 1)
    const bool drafter_set = is_set(sh, kQwen4Moe) || is_set(sh, kFlashNext);
    if (!sh.dense && mtp && m8 && (M == kWideRows || (M == 8 && drafter_set))) {
      std::vector<std::string> r{attention::attn_prep_shape_variant(M, 2, sh), sparse_attention::qsa_attn_variant(M, sh)};
      if (M == kWideRows) r.push_back(attention::attn_prep_shape_variant(M, 1, sh));
      if (tp && drafter_set) r.insert(r.end(), {attention::tp_attn_prep_variant(M, sh), sparse_attention::tp_qsa_attn_variant(M, sh)});
      for (const std::string& n : r) {
        add(runs_variant(n));
        if (kv8) add(runs_variant(list_kv8_variant(n)));
      }
      add(runs_variant(sparse_attention::qsa_variant(M, false, sh)));
    }
  }
  if (mtp && m8 && is_set(sh, kQwen4Moe)) {   // its one-card kTpRows list over five to eight requests (8 runs)
    for (const std::string& n : {attention::attn_prep_shape_variant(kTpRows, 2, sh), sparse_attention::qsa_attn_variant(kTpRows, sh)}) {
      add(runs_variant(n, 8));
      if (kv8) add(runs_variant(list_kv8_variant(n), 8));
    }
    if (!tp) add(runs_variant(sparse_attention::qsa_variant(kTpRows, false, sh), 8));   // the indexer's: the tp card's name, below
  }
  // the tp card's kTpRows list over five to eight requests (8 runs) and its kTpRows64 one over nine to sixteen (16)
  if (tp && mtp && m8 && (is_set(sh, kQwen4Moe) || is_set(sh, kFlashNext)))
    for (const unsigned R : {kTpRows, kTpRows64}) {
      for (const std::string& n : {attention::tp_attn_prep_variant(R, sh), sparse_attention::tp_qsa_attn_variant(R, sh)}) {
        add(runs_variant(n, R / kMtpVerifyRows));
        if (kv8) add(runs_variant(list_kv8_variant(n), R / kMtpVerifyRows));
      }
      add(runs_variant(sparse_attention::qsa_variant(R, false, sh), R / kMtpVerifyRows));
    }
  // the narrow lists beside those (every request at 1 or 2 rows): one card's 8 and 16 rows over up to 8 runs
  // (Qwen4-35B-A3B), the tp card's 8 and 16 over up to 8, 16 and 32 over up to 16; the indexer's one name for both
  if (mtp && m8 && (is_set(sh, kQwen4Moe) || is_set(sh, kFlashNext))) {
    std::vector<std::pair<unsigned, unsigned>> qsa;   // (rows, runs)
    if (is_set(sh, kQwen4Moe))
      for (const unsigned M : {8u, kWideRows}) {
        for (const std::string& n : {attention::attn_prep_shape_variant(M, 2, sh), sparse_attention::qsa_attn_variant(M, sh)}) {
          add(runs_variant(n, 8));
          if (kv8) add(runs_variant(list_kv8_variant(n), 8));
        }
        qsa.emplace_back(M, 8u);
      }
    if (tp)
      for (const auto& [M, R] : std::array<std::pair<unsigned, unsigned>, 4>{{{8, 8}, {kWideRows, 8}, {kWideRows, 16},
                                                                               {kTpRows, 16}}}) {
        for (const std::string& n : {attention::tp_attn_prep_variant(M, sh), sparse_attention::tp_qsa_attn_variant(M, sh)}) {
          add(runs_variant(n, R));
          if (kv8) add(runs_variant(list_kv8_variant(n), R));
        }
        if (std::ranges::find(qsa, std::pair{M, R}) == qsa.end()) qsa.emplace_back(M, R);
      }
    for (const auto& [M, R] : qsa) add(runs_variant(sparse_attention::qsa_variant(M, false, sh), R));
  }
  for (const unsigned C : {kPfC, kPfCWide, 8192u, kPfCMax}) {   // a set's walks: 2048 to 16384 rows
    add(sparse_attention::pf_qsa_variant(C, false, sh));
    if (mtp && sh.mrope) add(sparse_attention::pf_qsa_variant(C, false, sh, true));   // the head's prompt pass, index positions
  }
  using Three = std::array<std::string, 3>;   // a head form's writer, dense flash and sparse flash
  std::vector<Three> pf{Three{attention::pf_attn_prep_shape_variant(sh), attention::pf_flash_shape_variant(sh), sparse_attention::pf_sparse_attn_variant(sh)}};
  if (tp) pf.push_back(Three{attention::tp_pf_attn_prep_variant(sh), attention::tp_pf_flash_variant(sh), sparse_attention::tp_pf_sparse_attn_variant(sh)});
  for (const auto& f : pf) {
    for (const std::string& n : f) add(n);
    if (kv8) {
      for (const std::string& n : f) add(kv8_variant(n));
      add(kv8_variant(f[0]) + "_I8S");
      add(kv8_variant(f[2]) + "_I8S");
      add(kv8_variant(f[2]) + "_I8SQ");
    }
  }
  if (mtp) {
    add(attention::kv_only(attention::pf_attn_prep_shape_variant(sh, true)));
    if (kv8) add(kv8_variant(attention::kv_only(attention::pf_attn_prep_shape_variant(sh, true))));
  }
  return v;
}

// Of the binaries `v` (a list's contiguous names), the paged twins a pool-form list binds in their place - what a
// capture or prepare_prefill checks are built before it appends a command.
inline std::vector<std::string> paged_twins(const std::vector<std::string>& v, const ShapeSet& sh = kFlashNext) {
  const std::vector<std::string> all = pool_variants(true, true, true, true, sh);
  std::vector<std::string> out;
  for (const std::string& n : v)
    if (std::find(all.begin(), all.end(), kv_paged(n)) != all.end()) out.push_back(kv_paged(n));
  return out;
}
inline constexpr std::array<std::pair<unsigned, unsigned>, 6> kInklingInt8Linears{{
    {InklingDesc::hidden, InklingDesc::q_n}, {InklingDesc::hidden, InklingDesc::kv_n}, {InklingDesc::hidden, InklingDesc::q_heads * InklingDesc::relative_dim}, {InklingDesc::hidden, 64},
    {InklingDesc::hidden, InklingDesc::head_rows}, {InklingDesc::q_n, InklingDesc::hidden}
}};
inline constexpr std::array<std::pair<unsigned, unsigned>, 4> kInklingBf16Linears{{
    {InklingDesc::hidden, InklingDesc::experts}, {2 * InklingDesc::hidden, InklingDesc::controller_rank}, {InklingDesc::controller_rank, InklingDesc::hidden},
    {InklingDesc::hidden, InklingDesc::kv_n}
}};
inline constexpr std::array<std::pair<unsigned, unsigned>, 4> kInklingDraftBf16Linears{{
    {InklingDesc::hidden, InklingDesc::q_n}, {InklingDesc::q_n, InklingDesc::hidden}, {InklingDesc::hidden, InklingDesc::draft_inter}, {InklingDesc::draft_inter, InklingDesc::hidden}
}};

// The drafter's layers under tp: a card's 12 q / 4 kv heads and 4,608 MLP columns (linear::bf16_linear at those widths, the
// context k / v at 512), their prep and attention; the prompt pass's context store at 4 kv heads.
inline constexpr std::array<std::pair<unsigned, unsigned>, 4> kInklingTpDraftBf16Linears{{
    {InklingDesc::hidden, InklingDesc::q_n / 2}, {InklingDesc::q_n / 2, InklingDesc::hidden}, {InklingDesc::hidden, InklingDesc::draft_inter / 2}, {InklingDesc::draft_inter / 2, InklingDesc::hidden}
}};

}  // namespace kernels
