// host: every binary Inkling 2 Mini's DFlash 2 drafter lists bind (kernels::dflash::
// inkling_dflash2_variants, the packed int4 and int8 linears at its shapes) is a compiled file in the build's kernel directory - the
// CMake block plus the drafter_attn binaries block builds for Qwen3.8's drafter (the same 32 / 8 x 128
// attention over a 2048 ring). And the names carry what their code bakes: drafter_prep and drafter_project_wide at hidden 2304 /
// FF 6912, the fc at K 9216 (four taps x 2304), drafter_select's cap, drafter_rerank over the head's 200064 rows. Qwen3.8's and
// Flash-Next's names do not move with the tap count. No device.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"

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
    for (const std::string& v : kernels::drafter::inkling_dflash2_variants(int4)) built(v);
  for (const std::string& v : kernels::drafter::inkling_dflash2_seqs_variants()) built(v);   // several requests' batched draft
  built(kernels::linear::gemm_sm_variant(kernels::drafter::kSeqsRows - 1, *kernels::linear::small_m_tuning(2304,
      kernels::drafter::kInklingHeadRows, 1, 3)));
  for (unsigned rank = 0; rank < 2; ++rank) {   // tp: the head by rows
    built(kernels::drafter::inkling_tp_candidate_variant(rank));
    built(kernels::drafter::inkling_tp_rerank_variant(rank));
  }
  built(kernels::linear::gemm_sm_variant(7, *kernels::linear::small_m_tuning(2304,
      kernels::drafter::kInklingHeadRows / 2, 1, 3)));
  // the int8 linears (L1) as the engine binds them: linear_rows_int8 at 2..8 rows, linear_step_int8 at one
  for (const auto& [K, N] : kernels::drafter::inkling_linear_shapes()) built(kernels::linear::int8_rows(8, K, N));
  for (unsigned m = 1; m <= 8; ++m) {   // the context projection at every committed width
    built(kernels::linear::int8_rows(m, kernels::drafter::inkling_fc_shape().first,
        kernels::drafter::inkling_fc_shape().second));
    built(kernels::linear::int8_rows(m, kernels::drafter::inkling_context_kv_shape().first,
        kernels::drafter::inkling_context_kv_shape().second));
  }
  for (unsigned m = 9; m <= 16; ++m)   // a row step's of several requests
    for (const auto& [K, N] : {kernels::drafter::inkling_fc_shape(), kernels::drafter::inkling_context_kv_shape()}) {
      built(kernels::linear::int8_rows(m, K, N));
      built(kernels::drafter::linear_variant(2, m, K, N));
    }
  CHECK(kernels::drafter::prep_variant(kernels::drafter::kInkling) ==
      "drafter_prep_M8_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024");
  CHECK(kernels::drafter::proj_wide_variant(kernels::drafter::kInkling) == "drafter_project_wide_H2304_KV8_D128_R2048");
  CHECK(kernels::drafter::attn_variant(kernels::drafter::kInkling, 1, 4) ==
      kernels::drafter::attn_variant(kernels::drafter::kQwen38, 1, 4));
  CHECK(kernels::drafter::attn_dpas_variant(kernels::drafter::kInkling, 2) ==
      "drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k2_g256_blk");
  CHECK(kernels::drafter::inkling_select_variant() == "drafter_select_M8_K16_Q16_RK256_V201024_CAP30");
  CHECK(kernels::drafter::inkling_select_variant(true) == "drafter_select_M8_K16_Q16_RK256_V201024_H12_CAP30");
  CHECK(kernels::drafter::prep_variant(kernels::drafter::kInkling, true) ==
      "drafter_prep_M8_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024_F8Q4R4U4C12H12K4");
  CHECK(kernels::drafter::inkling_rerank_variant() == "drafter_rerank_R7_K2304_U200058_C64_Q4");
  CHECK(kernels::drafter::inkling_prep_seqs_variant() ==
      "drafter_prep_M32_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024_F8Q4R4U4C12H12K4_SEQS");
  CHECK(kernels::drafter::inkling_select_seqs_variant() == "drafter_select_M32_K16_Q16_RK256_V201024_H12_CAP30_SEQS");
  CHECK(kernels::drafter::inkling_tp_candidate_variant(0) == "drafter_candidate_R7_N100032_U100032_K64" &&
        kernels::drafter::inkling_tp_candidate_variant(1) == "drafter_candidate_R7_N100032_U100026_K64");
  CHECK(kernels::drafter::inkling_tp_rerank_variant(0) == "drafter_rerank_R7_K2304_U100032_C64_Q4" &&
        kernels::drafter::inkling_tp_rerank_variant(1) == "drafter_rerank_R7_K2304_U100026_C64_Q4");
  CHECK(kernels::drafter::kInkling.ntaps * kernels::drafter::kInkling.H == 9216 && kernels::drafter::kQwen38.ntaps ==
      5 && kernels::drafter::kFlashNext.ntaps == 5);
  CHECK(kernels::drafter::select_variant(true, kernels::drafter::kFlashNext) == "drafter_select_M8_K16_Q16_RK256_V248320");
  std::printf("inkling2_dflash_names_test: %zu bindings, every binary compiled: OK\n", n);
  return 0;
}
