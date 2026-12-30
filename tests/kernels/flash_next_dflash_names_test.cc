// host: every binary Flash-Next's DFlash 2 drafter lists bind (kernels::dflash::
// flash_next_draft_variants: the bf16 release loaded as int8 and the packed int4 export, each beside both head forms) is a compiled file in the build's kernel directory - the CMake block
// plus the drafter_attn / drafter_topk / drafter_select binaries block builds for Qwen3.8's drafter (the same 32 / 8 x 128
// attention, the same 248320-row head and selector). And the names carry what their code bakes: drafter_prep and
// drafter_project_wide at hidden 2560 / FF 7680, the fc at K 12800 (5 taps x 2560), the conv kernel projections at N 640, the
// selector's at N 256. No device.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/drafter/kernels.h"

int main() {
  size_t n = 0;
  auto built = [&](const std::string& v) {
    if (!kernel_declared(v)) {
      std::fprintf(stderr, "not declared by CMake: %s\n", v.c_str());
      std::exit(1);
    }
    ++n;
  };
  for (bool int4 : {false, true})
    for (bool int8_head : {false, true})
      for (const std::string& v : kernels::drafter::flash_next_draft_variants(int4, int8_head)) built(v);
  CHECK(kernels::drafter::prep_variant(kernels::drafter::kFlashNext) ==
      "drafter_prep_M8_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320");
  CHECK(kernels::drafter::proj_wide_variant(kernels::drafter::kFlashNext) == "drafter_project_wide_H2560_KV8_D128_R2048");
  CHECK(kernels::drafter::attn_variant(kernels::drafter::kFlashNext, 1, 4) ==
      kernels::drafter::attn_variant(kernels::drafter::kQwen38, 1, 4));
  CHECK(kernels::drafter::attn_dpas_variant(kernels::drafter::kFlashNext, 4) ==
      "drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4_g256");
  CHECK(kernels::drafter::select_variant(true, kernels::drafter::kFlashNext) == "drafter_select_M8_K16_Q16_RK256_V248320");
  const std::vector<std::string> v = kernels::drafter::flash_next_draft_variants(false);
  for (const char* want : {"linear_rows_int8_M8_K12800_N2560_wg", "linear_rows_int8_M8_K2560_N640_wg", "linear_rows_int8_M8_K2560_N256_wg",
                           "linear_rows_int8_M8_K2560_N15360_wg", "linear_rows_M7_K2560_N248320_S1_L3_mg_xa"}) {
    bool found = false;
    for (const std::string& s : v) found = found || s == want;
    CHECK(found);
  }
  // the int4 form: one slice a linear (the plain drafter_prep / drafter_select), the 2-bit head's pass and the rescore at K 2560
  const std::vector<std::string> q = kernels::drafter::flash_next_draft_variants(true);
  for (const char* want : {"drafter_prep_M8_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320", "drafter_select_M8_K16_Q16_RK256_V248320",
                           "linear_rows_M8_K12800_N2560_S1_L1_wg_mg", "linear_rows_M8_K2560_N640_S1_L1_wg_mg_xa",
                           "linear_rows_M7_K2560_N248320_S1_L3_mg_xa", "drafter_candidate_R7_N248320_U248077_K64",
                           "drafter_rerank_R7_K2560_U248077_C64_Q4"}) {
    bool found = false;
    for (const std::string& s : q) found = found || s == want;
    CHECK(found);
  }
  // nine to sixteen requests in one pass of 64 rows: the attention part over sixteen rings, the walk over sixteen
  // Controls
  for (const std::string& x : kernels::drafter::seqs_variants(kernels::drafter::kSeqsRowsWide, false,
      kernels::drafter::kFlashNext, kernels::drafter::kSeqsMost)) built(x);
  CHECK(kernels::drafter::seqs_variants(kernels::drafter::kSeqsRowsWide, false, kernels::drafter::kFlashNext,
      kernels::drafter::kSeqsMost) ==
        std::vector<std::string>({"drafter_prep_M64_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320_SEQS",
                                  "drafter_attn_M64_Q32KV8_D128_R2048_W2048_P64_dpas_SEQS16",
                                  "drafter_attn_M64_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS",
                                  "drafter_select_M64_K16_Q16_RK256_V248320_SEQS16"}));
  std::printf("flash_next_dflash_names_test: %zu bindings, every binary compiled: OK\n", n);
  return 0;
}
