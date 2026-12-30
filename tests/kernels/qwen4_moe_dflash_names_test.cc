// host: every binary Qwen4-35B-A3B's DFlash 2 drafter lists bind (kernels::drafter::qwen4_moe_draft_variants: the bf16
// release loaded as int8, the 2-bit candidate head) is a compiled file in the build's kernel directory - its CMake block
// plus the drafter_select / drafter_candidate binaries Qwen3.8's drafter block builds (the same 248320-row head and selector) and
// the hidden-2048 x 512 int8 row and 2-bit head at 7 rows; the target's taps kernel at hidden 2048. And the names carry
// what their code bakes: drafter_prep at hidden 2048 / FF 6144 / 16 / 2 heads, the causal reduce, the fc at K 10240. The
// batched draft's SEQS forms (kernels::drafter::qwen4_moe_seqs_variants) too, at 8 rows and at four blocks with the
// int4 rows at 32 and the 2-bit head at 31. No device.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/shapes.h"

int main() {
  size_t n = 0;
  auto built = [&](const std::string& v) {
    if (!kernel_declared(v)) {
      std::fprintf(stderr, "not declared by CMake: %s\n", v.c_str());
      std::exit(1);
    }
    ++n;
  };
  const std::vector<std::string> v = kernels::drafter::qwen4_moe_draft_variants();
  for (const std::string& s : v) built(s);
  for (const std::string& s : kernels::drafter::qwen4_moe_draft_variants(true)) built(s);   // the packed int4 export
  CHECK(kernels::drafter::linear_variant(2, kernels::drafter::kM, 10240, 2048) ==
      "linear_rows_M8_K10240_N2048_S1_L1_wg_mg_pf");
  built(kernels::drafter::tap_mean_variant(kernels::kQwen4Moe));
  built(kernels::drafter::tap_mean_variant(kernels::kQwen4Moe, 1));
  CHECK(kernels::drafter::prep_variant(kernels::drafter::kQwen4Moe) ==
      "drafter_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320");
  CHECK(kernels::drafter::proj_wide_variant(kernels::drafter::kQwen4Moe) == "drafter_project_wide_H2048_KV2_D128_R2048");
  CHECK(kernels::drafter::attn_variant(kernels::drafter::kQwen4Moe, 1, 4) ==
      "drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C");
  CHECK(kernels::drafter::attn_dpas_variant(kernels::drafter::kQwen4Moe, kernels::drafter::kQwen4MoeAttnKs) ==
        "drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk");
  CHECK(kernels::drafter::select_variant(true, kernels::drafter::kQwen4Moe) == "drafter_select_M8_K16_Q16_RK256_V248320");
  // several requests' batched draft (one card): the SEQS forms at its shapes, the selector walk Qwen3.8's
  for (const std::string& x : kernels::drafter::qwen4_moe_seqs_variants()) built(x);
  CHECK(kernels::drafter::qwen4_moe_seqs_variants() ==
        std::vector<std::string>({"drafter_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS",
                                  "drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS",
                                  "drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS",
                                  "drafter_select_M8_K16_Q16_RK256_V248320_SEQS"}));
  // the packed int4 drafter's batched pass at 16 rows (kSeqsRowsHalf: up to four blocks in two 8-row blocks): the SEQS
  // forms, the draft list's int4 rows at 16 and the 2-bit head at 15
  for (const std::string& x : kernels::drafter::qwen4_moe_seqs_variants(kernels::drafter::kSeqsRowsHalf)) built(x);
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{2048, 2560}, {2048, 2048}, {2048, 12288}, {6144, 2048},
                             {2048, 256}, {2048, 512}})
    built(kernels::drafter::linear_variant(2, kernels::drafter::kSeqsRowsHalf, K, N));
  built(kernels::linear::gemm_sm_variant(kernels::drafter::kSeqsRowsHalf - 1, *kernels::linear::small_m_tuning(2048,
      248320, 1, 3)));
  // at four blocks (kSeqsRows): the SEQS forms, the draft list's int4 rows at 32 and the 2-bit head at 31; and eight
  // blocks in those 32 rows (a tp card's up to eight requests in one pass)
  for (const std::string& x : kernels::drafter::qwen4_moe_seqs_variants(kernels::drafter::kSeqsRows)) built(x);
  for (const std::string& x : kernels::drafter::seqs_variants(kernels::drafter::kSeqsRows, false,
      kernels::drafter::kQwen4Moe, kernels::drafter::kSeqsWide)) built(x);
  CHECK(kernels::drafter::attn_seqs_part_variant([] {
          kernels::drafter::Shape w = kernels::drafter::kQwen4Moe;
          w.M = kernels::drafter::kSeqsRows;
          return w;
        }(), kernels::drafter::kSeqsWide) == "drafter_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS8");
  // the rows projection over eight requests' rings, at the 8-row and the 32-row list
  for (const unsigned M : {kernels::drafter::kM, kernels::drafter::kSeqsRows})
    built(kernels::drafter::prep_seqs_wide_variant(M, false, kernels::drafter::kQwen4Moe.NH, kernels::drafter::kQwen4Moe.H));
  CHECK(kernels::drafter::prep_seqs_wide_variant(kernels::drafter::kSeqsRows, false, kernels::drafter::kQwen4Moe.NH,
      kernels::drafter::kQwen4Moe.H) ==
        "drafter_prep_M32_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS8");
  // and at eight blocks (kSeqsRowsWide): a tp card's eight requests in one pass, its linears at 64 and its head at 63
  for (const std::string& x : kernels::drafter::qwen4_moe_seqs_variants(kernels::drafter::kSeqsRowsWide)) built(x);
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{2048, 2560}, {2048, 2048}, {2048, 12288}, {6144, 2048},
                             {2048, 256}, {2048, 512}})
    built(kernels::drafter::linear_variant(2, kernels::drafter::kSeqsRowsWide, K, N));
  CHECK(kernels::drafter::linear_variant(2, kernels::drafter::kSeqsRowsWide, 2048, 12288) ==
      "linear_rows_wide_M64_K2048_N12288_S1_L1_wg_mg_rc32_pf1_g256");
  built(kernels::linear::gemm_sm_variant(kernels::drafter::kSeqsRowsWide - 1, *kernels::linear::small_m_tuning(2048,
      248320, 1, 3)));
  // and those 64 rows over sixteen blocks (kSeqsMost): nine to sixteen requests in one pass, the prep and the reduce the
  // eight blocks' binaries
  for (const std::string& x : kernels::drafter::seqs_variants(kernels::drafter::kSeqsRowsWide, false,
      kernels::drafter::kQwen4Moe, kernels::drafter::kSeqsMost)) built(x);
  CHECK(kernels::drafter::seqs_variants(kernels::drafter::kSeqsRowsWide, false, kernels::drafter::kQwen4Moe,
      kernels::drafter::kSeqsMost) ==
        std::vector<std::string>({"drafter_prep_M64_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS",
                                  "drafter_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_SEQS16",
                                  "drafter_attn_M64_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS",
                                  "drafter_select_M64_K16_Q16_RK256_V248320_SEQS16"}));
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{2048, 2560}, {2048, 2048}, {2048, 12288}, {6144, 2048},
                             {2048, 256}, {2048, 512}})
    built(kernels::drafter::linear_variant(2, kernels::drafter::kSeqsRows, K, N));
  CHECK(kernels::drafter::linear_variant(2, kernels::drafter::kSeqsRows, 2048, 12288) ==
      "linear_rows_wide_M32_K2048_N12288_S1_L1_wg_mg_rc32_pf1_g256");
  built(kernels::linear::gemm_sm_variant(kernels::drafter::kSeqsRows - 1, *kernels::linear::small_m_tuning(2048,
      248320, 1, 3)));
  for (const char* want : {"linear_rows_int8_M8_K10240_N2048_wg", "linear_rows_int8_M8_K2048_N12288_wg",
                           "linear_rows_int8_M8_K2048_N512", "linear_rows_M7_K2048_N248320_S1_L3_mg_xa",
                           "drafter_candidate_R7_N248320_U248077_K64", "drafter_rerank_R7_K2048_U248077_C64_Q4"}) {
    bool found = false;
    for (const std::string& s : v) found = found || s == want;
    if (!found) std::fprintf(stderr, "not bound: %s\n", want);
    CHECK(found);
  }
  std::printf("qwen4_moe_dflash_names_test: %zu bindings, every binary compiled: OK\n", n);
  return 0;
}
