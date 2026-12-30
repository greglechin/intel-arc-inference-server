// the kernel variant names the runtime builds from a model descriptor.
// Host-only, no device and no compiled kernels: at Qwen3.8's shapes
// every name is exactly the one main built before (so no binary is
// renamed - the kernel command-line diff covers the build side), and other
// shapes add the suffixes of kernels/shape_suffix.h.
#include <cstdio>
#include <string>
#include "check.h"
#include "kernels/attention/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "model/qwen38/desc.h"

namespace {

using model::ModelDesc;

// Every name the runtime builds that depends on a model shape (record.cc, prefill/*.cc),
// formed exactly as the runtime forms it.
struct Names {
  std::string embed, gdn, gdn_slots, gated, attn_prep, attn_prep_s1, attn_dec, attn_red, attn_v2;
  std::string pf_embed, pf_ab, pf_gated, pf_conv, pf_wy, pf_scan, pf_prep_q16, pf_attn, pf_flash;
  std::string silu, res_fold, norm_finish, gemv_qkvz, gemv_ab, argmax;
  // a||b's int4 form, bound when the checkpoint quantised in_proj_a / in_proj_b
  // (record.cc picks by the loaded weight's kind).
  std::string gemv_ab_int4;
};

Names names(const ModelDesc& d) {
  const unsigned k = d.gdn_k_heads, v = d.gdn_v_heads, q = d.fa_q_heads, kv = d.fa_kv_heads;
  const mqb::blocks::GemvShape& qz = d.shape(mqb::blocks::LinearId::QkvZ);
  const mqb::blocks::GemvShape& ab = d.shape(mqb::blocks::LinearId::AB);
  const mqb::blocks::GemvShape& ab4 = d.ab(mqb::blocks::WeightKind::Int4).shape;
  return {kernels::embedding::embed_gather_variant(1, d.hidden),
          kernels::delta::gdn_step_variant(1, k, v),
          kernels::delta::gdn_step_slots_variant(2, d.gdn_layers, k, v),
          kernels::residual::prep_gated_head_variant(1, k, v),
          kernels::attention::attn_prep_variant(1, q, kv),
          kernels::attention::attn_prep_s1_variant(3, q, kv),
          kernels::attention::attn_decode_variant(1, 16384, 64, q, kv),
          kernels::attention::attn_reduce_variant(1, 16384, 64, q, kv),
          kernels::attention::attn_v2_variant(1, 32, q, kv),
          kernels::embedding::pf_embed_gather_variant(d.hidden),
          kernels::linear::pf_ab_proj_variant(d.hidden),
          kernels::delta::pf_gated_head_variant(k, v),
          kernels::delta::pf_gdn_conv_variant(k, v),
          kernels::delta::pf_gdn_wy_variant(k, v),
          kernels::delta::pf_gdn_scan_variant(k, v),
          kernels::attention::pf_attn_prep_q16_variant(q, kv),
          kernels::attention::pf_attn_variant(q, kv),
          kernels::attention::pf_flash_attn_variant(q, kv),
          kernels::residual::prep_silu_mul_variant(1, d.intermediate),
          kernels::residual::prep_res_fold_variant(1, d.hidden, 4, 20),
          kernels::residual::prep_norm_finish_variant(1, d.hidden, 20, 20),
          kernels::linear::gemv_variant(1, qz.K, qz.N, qz.S, qz.layout),
          kernels::linear::gemv_bf16_variant(1, ab.K, ab.N, kernels::linear::gemv_bf16_tiling(ab.N)),
          kernels::head::argmax_stage1_variant(1, d.vocab_used),
          kernels::linear::gemv_variant(1, ab4.K, ab4.N, ab4.S, ab4.layout)};
}

// main's names (0024bd1), spelled out: the Qwen3.8 binaries every list binds.
void check_main_names(const Names& n) {
  CHECK_EQ(n.embed, std::string("embedding_step_M1"));
  CHECK_EQ(n.gdn, std::string("delta_step_M1"));
  CHECK_EQ(n.gated, std::string("residual_step_gated_head_M1"));
  CHECK_EQ(n.attn_prep, std::string("attention_step_prep_M1"));
  // the M-RoPE builds: `_MR` after the shape suffix, before the KV form and the row build
  CHECK_EQ(kernels::attention::attn_prep_variant(1, 24, 4, true), std::string("attention_step_prep_M1_MR"));
  CHECK_EQ(kernels::attention::attn_prep_kv8_variant(2, 16, 2, true), std::string("attention_step_prep_M2_Q16KV2_MR_KV8"));
  CHECK_EQ(kernels::kv_paged(kernels::attention::attn_prep_rows_variant(5, false, true, 12, 2, true)),
           std::string("attention_step_prep_M5_Q12KV2_MR_KV8_ROWS_PG2048"));
  CHECK_EQ(kernels::attention::pf_attn_prep_q16_variant(24, 4, true), std::string("attention_prompt_prep_q16_MR"));
  CHECK_EQ(kernels::attention::pf_attn_prep_kv8_variant(16, 2, true), std::string("attention_prompt_prep_kv8_Q16KV2_MR"));
  CHECK_EQ(kernels::attention::pf_attn_prep_kv8_i8s_variant(12, 2, true),
      std::string("attention_prompt_prep_kv8_I8S_Q12KV2_MR"));
  CHECK_EQ(n.attn_prep_s1, std::string("attention_step_prep_M3_S1"));
  CHECK_EQ(n.attn_dec, std::string("attention_step_M1_L16384_B64"));
  CHECK_EQ(n.attn_red, std::string("attention_step_reduce_M1_L16384_B64"));
  CHECK_EQ(n.attn_v2, std::string("attention_step_walk_M1_T32"));
  CHECK_EQ(n.pf_embed, std::string("embedding_prompt"));
  CHECK_EQ(n.pf_ab, std::string("linear_prompt_rows_bf16"));
  CHECK_EQ(n.pf_gated, std::string("delta_prompt_head"));
  CHECK_EQ(n.pf_conv, std::string("delta_prompt_conv"));
  CHECK_EQ(n.pf_wy, std::string("delta_prompt_wy"));
  CHECK_EQ(n.pf_scan, std::string("delta_prompt_scan"));
  CHECK_EQ(n.pf_prep_q16, std::string("attention_prompt_prep_q16"));
  CHECK_EQ(n.pf_attn, std::string("attention_prompt_composed"));
  CHECK_EQ(n.pf_flash, std::string("attention_prompt"));
  CHECK_EQ(n.res_fold, std::string("residual_step_fold_M1_K5120_SP4_G20"));
  CHECK_EQ(n.norm_finish, std::string("residual_step_norm_M1_K5120_G20_W20"));
  CHECK_EQ(n.gemv_qkvz, std::string("linear_step_int4_M1_K5120_N16384_S1_L1"));
  CHECK_EQ(n.gemv_ab, std::string("linear_step_bf16_M1_K5120_N128_C16_S16"));
}

}  // namespace

int main() {
  const Names q = names(model::qwen38());
  check_main_names(q);
  CHECK_EQ(q.gdn_slots, std::string("delta_step_slots_M2"));
  CHECK_EQ(q.silu, std::string("residual_step_silu_mul_M1"));
  CHECK_EQ(q.argmax, std::string("head_argmax_stage1_M1"));
  // the DPAS verify attention (src/kernels/CMakeLists.txt's B70_VERIFY_DPAS block), at
  // Qwen3.8's heads with no suffix; the runtime forms it from the descriptor's heads.
  const model::ModelDesc& qd = model::qwen38();
  CHECK_EQ(kernels::attention::attn_verify_dpas_variant(2, 32, false, qd.fa_q_heads, qd.fa_kv_heads),
           std::string("attention_rows_M2_T32"));
  CHECK_EQ(kernels::attention::attn_verify_dpas_variant(8, 32, false, qd.fa_q_heads, qd.fa_kv_heads),
           std::string("attention_rows_M8_T32"));
  CHECK_EQ(kernels::attention::attn_verify_dpas_variant(4, 32, true, qd.fa_q_heads, qd.fa_kv_heads),
           std::string("attention_rows_M4_T32_KV8"));
  CHECK_EQ(kernels::attention::attn_verify_dpas_variant(4, 32, true), std::string("attention_rows_M4_T32_KV8"));

  // Qwen3.8's checkpoints ship a||b bf16: their int4 row exists in the descriptor
  // (the same contract at K 5120) but no binary is built for it - a capture would name it.
  CHECK_EQ(q.gemv_ab_int4, std::string("linear_step_int4_M1_K5120_N128_S1_L1"));
  // other widths carry their suffixes (the hidden-2048 binaries the q4m shape set reuses).
  CHECK_EQ(kernels::linear::gemv_variant(1, 4096, 2048, 4, 0), std::string("linear_step_int4_M1_K4096_N2048_S4_L0"));
  CHECK_EQ(kernels::residual::prep_res_fold_variant(1, 2048, 0, 20), std::string("residual_step_fold_M1_K2048_SP0_G20"));
  CHECK_EQ(kernels::delta::gdn_step_variant(1, 16, 32), std::string("delta_step_M1_GK16V32"));
  CHECK_EQ(kernels::attention::pf_flash_attn_variant(16, 2), std::string("attention_prompt_Q16KV2"));

  std::puts("variant_names_test OK");
  return 0;
}
