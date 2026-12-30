// the binaries a Qwen3.8-Flash-Next prefill chunk binds (kernels::prefill_variants - the
// names model/qwen4/prompt.cc forms) for both attention forms and both PLE scale forms, against the ones the build makes for it (passed as arguments: tests/CMakeLists.txt's
// B70_Q4EXP_PREFILL_KERNELS, `kernel_<name>` - src/kernels/CMakeLists.txt's block, plus the reused names other
// blocks build: linear_prompt_bf16_T0, Qwen3.8's delta_prompt_*, experts_step_table_route_M1). Host only: a
// name the walk would ask for that no CMake line builds fails here on the host, not at prepare_prefill on the GPU
// machine; and
// nothing listed is dead. Also pins the prefill constants the walk and the planner share with the kernels' names.
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/attention/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/lists.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"

int main(int argc, char** argv) {
  std::set<std::string> built;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    CHECK(a.rfind("kernel_", 0) == 0);
    built.insert(a.substr(7));
  }
  CHECK(!built.empty());
  CHECK_EQ(kernels::kPfC, 2048u);
  CHECK_EQ(kernels::kPfCWide, 4096u);
  CHECK_EQ(kernels::experts::pf_hdr::words(), 528u);
  CHECK_EQ(kernels::kPfTm, kernels::experts::pf_moe::kTileM);
  CHECK_EQ(kernels::kPfSlab, kernels::linear::kPfSlabWidth);
  CHECK(kernels::sparse_attention::kPfIdxLd >= kernels::kFlashNext.idx_n() && kernels::sparse_attention::kPfIdxLd % 256 == 0 && kernels::residual::kPfHcDownLd >= 336 && kernels::residual::kPfHcDownLd % 256 == 0);
  CHECK((kernels::kFlashNext.q_heads / kernels::kFlashNext.kv_heads) % kernels::attention::kPfFlashHpw == 0);   // HPW divides GQA 12 (attention_prompt's #error)
  // the weight batches (derived): gate||up 81 blocks a batch, 7 batches; down 163, 4 - of 513 blocks (the shared last)
  const size_t gu = size_t(kernels::kFlashNext.hidden) * 2 * kernels::kFlashNext.inter * 2, dn = size_t(kernels::kFlashNext.inter) * kernels::kFlashNext.hidden * 2;
  CHECK(gu == 6553600 && dn == 3276800);
  CHECK(kernels::kPfBatchBytes / gu == 81 && (kernels::kFlashNext.experts + 1 + 80) / 81 == 7);
  CHECK(kernels::kPfBatchBytes / dn == 163 && (kernels::kFlashNext.experts + 1 + 162) / 163 == 4);
  CHECK_EQ(kernels::experts::pf_moe_shape_variant(), std::string("experts_prompt_table_E512_T10_D2560_I640_L256"));
  CHECK_EQ(kernels::sparse_attention::pf_sparse_attn_variant(), std::string("sparse_attention_prompt_Q24KV2"));
  CHECK_EQ(kernels::embedding::pf_ple_variant(), std::string("embedding_ngram_prompt_C2048"));
  CHECK_EQ(kernels::linear::pf_bf16_slab_shape_variant(10240, 336), std::string("linear_unpack_bf16_K10240_N336"));
  CHECK_EQ(kernels::linear::pf_int4_slab_variant(2560, 16384), std::string("linear_unpack_int4_1024_K2560_N16384_L0"));
  CHECK_EQ(kernels::linear::pf_int4_slab_variant(6144, 2560), std::string("linear_unpack_int4_K6144_N2560"));
  CHECK_EQ(kernels::linear::pf_int4_slab_variant(2560, 16384, true), std::string("linear_unpack_int4_1024_K2560_N16384_L0_BS"));
  CHECK_EQ(kernels::linear::pf_int4_slab_variant(6144, 2560, true), std::string("linear_unpack_int4_K6144_N2560"));   // a tail: no _BS form
  CHECK_EQ(kernels::sparse_attention::pf_qsa_variant(kernels::kPfCWide), std::string("sparse_attention_select_M4096_T512_W256_PF_I4H"));
  CHECK_EQ(kernels::sparse_attention::pf_qsa_variant(), std::string("sparse_attention_select_M2048_T512_W256_PF_I4H"));
  // loaded with the vision tower (kFlashNextMr): the target's M-RoPE twin, the head's plain
  CHECK_EQ(kernels::sparse_attention::pf_qsa_variant(kernels::kPfC, false, kernels::kFlashNextMr), std::string("sparse_attention_select_M2048_T512_W256_MR_PF_I4H"));
  CHECK_EQ(kernels::sparse_attention::pf_qsa_variant(kernels::kPfC, false, kernels::kFlashNextMr, true), std::string("sparse_attention_select_M2048_T512_W256_PF_I4H"));
  CHECK_EQ(kernels::sparse_attention::pf_qsa_variant(kernels::kPfC, true), std::string("sparse_attention_select_M2048_T512_W256_PF"));
  CHECK_EQ(kernels::embedding::pf_ple_gather_variant(true), std::string("embedding_ngram_step_gather_M2048_BF16_PF"));
  CHECK_EQ(kernels::residual::pf_hc_up_mix_variant(), std::string("residual_hyper_up_mix_M2048_I_D512_R4C64_Q8"));
  CHECK_EQ(kernels::residual::pf_hc_up_mix_variant(kernels::kPfC, false), std::string("residual_hyper_up_mix_M2048_I_D512_R4C64"));
  CHECK_EQ(kernels::residual::pf_hc_up_gemm_variant(), std::string("residual_hyper_up_gemm_M2048_D512"));
  CHECK_EQ(kernels::residual::pf_hc_slab_variant(), std::string("residual_hyper_slab_i8_N336"));
  // q4d's down||inject pitch: its 656 rows past 512 (the runtime's down_f32 at pf_ld(hc_down_rows()))
  CHECK_EQ(kernels::residual::pf_hc_up_mix_variant(kernels::kPfC, true, kernels::kQwen4Dense),
           std::string("residual_hyper_up_mix_M2048_I_D768_R4C64_Q8_D5120L640"));
  CHECK_EQ(kernels::residual::pf_hc_up_gemm_variant(kernels::kPfC, kernels::kQwen4Moe), std::string("residual_hyper_up_gemm_M2048_D512_D2048L256"));
  CHECK_EQ(kernels::residual::pf_hc_slab_variant(kernels::kQwen4Dense), std::string("residual_hyper_slab_i8_N656_D5120L640"));
  CHECK_EQ(kernels::residual::pf_hc_combine_norm_variant(kernels::residual::HcSrc::Slices, true), std::string("residual_hyper_combine_norm_M2048_S1"));
  CHECK_EQ(kernels::embedding::pf_embed_variant(), std::string("embedding_prompt_D2560"));
  CHECK_EQ(kernels::linear::pf_ab_variant(), std::string("linear_prompt_rows_bf16_D2560"));
  CHECK_EQ(kernels::linear::pf_router_variant(), std::string("linear_prompt_rows_bf16_K2560_N528"));
  CHECK_EQ(kernels::experts::pf_gemm_gu_variant(), std::string("experts_prompt_bf16_K2560_N1280_SILU"));
  CHECK_EQ(kernels::experts::pf_gemm_dn_variant(), std::string("experts_prompt_bf16_K640_N2560"));
  CHECK_EQ(kernels::delta::pf_gated_head_shape_variant(), std::string("delta_prompt_head_SIG_OB"));
  CHECK_EQ(kernels::attention::pf_flash_shape_variant(), std::string("attention_prompt_Q24KV2"));
  CHECK_EQ(kernels::attention::pf_attn_prep_shape_variant(), std::string("attention_prompt_prep_q16_Q24KV2"));
  CHECK_EQ(kernels::attention::pf_attn_prep_shape_variant(kernels::kFlashNextMr), std::string("attention_prompt_prep_q16_Q24KV2_MR"));
  CHECK_EQ(kernels::attention::pf_attn_prep_shape_variant(kernels::kFlashNextMr, true), std::string("attention_prompt_prep_q16_Q24KV2"));   // the head's
  CHECK_EQ(kernels::attention::pf_gate_shape_variant(), std::string("attention_prompt_composed_Q24KV2"));
  std::set<std::string> bound;
  for (bool ple_bf16 : {false, true})
    for (unsigned C : {kernels::kPfC, kernels::kPfCWide})   // the 2048- and the 4096-row chunk's scratch
      for (const std::string& v : kernels::prefill_variants(ple_bf16, C)) bound.insert(v);
  for (const std::string& v : bound)
    if (!built.count(v)) {
      std::fprintf(stderr, "the Qwen3.8-Flash-Next prefill walk binds %s, which B70_Q4EXP_PREFILL_KERNELS does not list\n",
                   v.c_str());
      return 1;
    }
  for (const std::string& b : built)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is listed (B70_Q4EXP_PREFILL_KERNELS) but the prefill walk binds nothing of it\n",
                   b.c_str());
      return 1;
    }
  std::printf("qwen4exp_pf_variant_names_test OK: %zu bound names, %zu binaries\n", bound.size(), built.size());
  return 0;
}
