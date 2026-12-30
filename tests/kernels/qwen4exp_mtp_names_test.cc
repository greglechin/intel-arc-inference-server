// host: the binaries Qwen3.8-Flash-Next's MTP lists bind - kernels::qwen4exp's
// block (verify_variants at M = 1..4, draft_variants, mtp_prefill_variants: the names model/qwen4/
// model/qwen4/record.cc and model/qwen4/prompt.cc form) for both attention forms, both PLE scale forms, both head forms
// and both pre_fc_norm_hidden forms - against what the build
// makes: tests/CMakeLists.txt's B70_Q4EXP_MTP_KERNELS (src/kernels/CMakeLists.txt's block, `kernel_<name>`)
// then, after `--reused`, the names other blocks build that the lists bind by name (decode list, prefill
// binaries, Qwen3.8's head_argmax_stage1_M<2..4>). Every bound name is built; every binary of that block is bound (nothing
// dead).
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/delta/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/lists.h"
#include "kernels/shapes.h"
#include "model/qwen4/qwen4exp.h"
#include "model/qwen4/sizes.h"

int main(int argc, char** argv) {
  namespace q4 = model::qwen4;
  std::set<std::string> block, reused;
  bool after = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--reused") {
      after = true;
      continue;
    }
    CHECK(a.rfind("kernel_", 0) == 0);
    (after ? reused : block).insert(a.substr(7));
  }
  CHECK(!block.empty() && !reused.empty());
  CHECK_EQ(kernels::kMtpVerifyRows, q4::kVerifyRows);
  CHECK_EQ(q4::kVerifyRows, q4::kMaxDraft + 1);
  CHECK_EQ(kernels::drafter::mtp_variant(1), std::string("drafter_mtp_fuse_M1_SINGLE"));
  CHECK_EQ(kernels::drafter::mtp_variant(2048, true), std::string("drafter_mtp_fuse_M2048_SINGLE_PF"));
  // the verify lists' DEFERRED GDN step, one layer's pending rows a parity (one card 16 / 48 heads, tp 8 / 24)
  CHECK_EQ(kernels::delta::gdn_defer_variant(3), std::string("delta_step_defer_M3_G1"));
  CHECK_EQ(kernels::delta::tp_gdn_defer_variant(4), std::string("delta_step_defer_M4_GK8V24_G1"));
  {
    const model::Qwen4ExpDesc& f = model::qwen4exp();
    const model::Qwen4ExpDesc c = model::q4_tp_card(f, 0);
    CHECK_EQ(q4::gdn_pend_layer_bytes(f), kernels::delta::gdn_pend_layer_bytes(16, 48));
    CHECK_EQ(q4::gdn_pend_layer_bytes(c), kernels::delta::gdn_pend_layer_bytes(8, 24));
    CHECK_EQ(q4::gdn_pend_bytes(f, model::Q4Placement::one(f)), size_t(36) * 2 * 1073152);   // 77.3 MB
    CHECK_EQ(q4::gdn_pend_bytes(c, model::Q4Placement::one(c)), size_t(36) * 2 * 536576);
  }
  CHECK_EQ(kernels::linear::fc_variant(4), std::string("linear_step_bf16_M4_K2560_N2560"));
  CHECK_EQ(kernels::embedding::pf_ple_verify_variant(), std::string("embedding_ngram_prompt_C4"));
  // the lists' rule - linear_rows, at one row where it is built there
  CHECK_EQ(kernels::linear::qkvg_m_variant(3, true),
      std::string("linear_rows_M3_K2560_N13312_S2_L0_mg"));
  CHECK_EQ(kernels::linear::qkvz_m_variant(2),
      std::string("linear_rows_M2_K2560_N16384_S1_L0_mg_g256"));
  CHECK_EQ(kernels::linear::out_m_variant(4),
      std::string("linear_rows_M4_K6144_N2560_S8_L0_mg"));
  CHECK_EQ(kernels::linear::lm_head_m_variant(2, true),
      std::string("linear_rows_int8_M2_K2560_N248320_wg"));
  CHECK_EQ(kernels::linear::qkvz_m_variant(1),
      std::string("linear_step_int4_M1_K2560_N16384_S1_L0"));
  CHECK_EQ(kernels::linear::qkvg_m_variant(2, false), std::string("linear_step_bf16_M2_K2560_N13312"));   // the head's KV pass

  std::set<std::string> bound;
  const model::Qwen4ExpDesc& d = model::qwen4exp();
  for (bool ple_bf16 : {false, true})
    for (bool int8 : {false, true}) {
      for (unsigned M = 1; M <= kernels::kMtpVerifyRows; ++M) {
        for (const std::string& v : kernels::verify_variants(d, M, int8, ple_bf16)) bound.insert(v);
      }
      for (const std::string& v : kernels::draft_variants(int8)) bound.insert(v);
      bound.insert(kernels::delta::gdn_defer_runs_variant(kernels::kMtpVerifyRows, 4));   // the list over several requests' verifies
      for (unsigned M = 2; M <= kernels::kMtpVerifyRows; ++M)   // a draft step over several requests
        for (const std::string& v : kernels::draft_rows_variants(M, int8)) bound.insert(v);
      for (unsigned C : {kernels::kPfC, kernels::kPfCWide})   // both chunk sizes' head pass
        for (const std::string& v : kernels::mtp_prefill_variants(C)) bound.insert(v);
    }
  for (const std::string& v : bound)
    if (!block.count(v) && !reused.count(v)) {
      std::fprintf(stderr, "the Qwen3.8-Flash-Next MTP lists bind %s, which no CMake block builds (B70_Q4EXP_MTP_KERNELS)\n",
                   v.c_str());
      return 1;
    }
  for (const std::string& b : block)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is built by the MTP block but no MTP list binds it\n", b.c_str());
      return 1;
    }
  std::printf("names: %zu bound, %zu built by the MTP block, %zu reused by name\n", bound.size(), block.size(),
              reused.size());

  // the head reads one position behind the main model: no row for a prompt's first id
  CHECK_EQ(q4::mtp_prefill_rows(0, 2048), 2047u);
  CHECK_EQ(q4::mtp_prefill_rows(2048, 7), 7u);
  std::puts("qwen4exp_mtp_names_test OK");
  return 0;
}
