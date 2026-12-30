// verify_attn_test - the rule of the verify attention (src/model/qwen38/verify_attn.h), host only:
//   1. M = 1 -> V2 at every depth, both KV forms;
//   2. heads other than Qwen3.8's 24 / 4 and a tensor-parallel card's 12 / 2 (16 / 2) -> V2;
//   3. a DPAS build exists exactly where the table has a row (verify_attn_built);
//   4. each table row's threshold: V2 at dpas_from - 1, Dpas at dpas_from (never: V2 at every depth);
//   5. verify_attn_depth_free: true exactly when dpas_from is 0 or never; verify_attn_deep_from (the second list) is
//      dpas_from exactly where it is finite and > 1, never elsewhere and at heads the table has no build for;
//   6. every (M, KV form) the rule can return Dpas for has its binary on src/kernels/CMakeLists.txt's B70_VERIFY_DPAS
//      lines (the built names passed as arguments by tests/CMakeLists.txt), and an (M, KV form) without a row
//      returns V2 (M = 9);
//   7. a tensor-parallel card's 12 / 2 heads follow the same table at every row, and the
//      MTP verify rows (M = 2..4, both forms) have their per-card binary built (the tensor-parallel block); M = 5..8
//      as well (the DFlash tap verify rows);
//   8. one sequence on one card's one form (one_form_attn): every M it covers has its binaries built.
#include <cstdio>
#include <set>
#include <string>

#include "check.h"
#include "kernels/attention/kernels.h"
#include "kernels/kernels.h"
#include "model/qwen38/verify_attn.h"

using model::q38::VerifyAttn;

int main(int argc, char** argv) {
  std::set<std::string> built;
  for (int i = 1; i < argc; ++i) built.insert(argv[i]);
  const uint32_t depths[] = {1, 512, 4096, 32768, 130816};
  // 1, 2
  for (uint32_t keys : depths)
    for (bool kv8 : {false, true}) {
      CHECK(model::q38::verify_attn_kind(1, keys, kv8, 24, 4) == VerifyAttn::V2);
      for (uint32_t M = 1; M <= 8; ++M) CHECK(model::q38::verify_attn_kind(M, keys, kv8, 16, 2) == VerifyAttn::V2);
    }
  // 3
  for (bool kv8 : {false, true}) {
    CHECK(!model::q38::verify_attn_built(1, kv8, 24, 4) && !model::q38::verify_attn_built(9, kv8, 24, 4));
    for (uint32_t M : {16u, 32u, 64u}) CHECK(model::q38::verify_attn_built(M, kv8, 24, 4) == !kv8);
    for (uint32_t M = 2; M <= 8; ++M) CHECK(!model::q38::verify_attn_built(M, kv8, 16, 2));
  }
  // 4, 5, 6
  size_t rows = 0;
  for (const model::q38::VerifyAttnRow& r : model::q38::kVerifyAttnTable) {
    ++rows;
    CHECK(r.m >= 2 && (r.m <= 8 || ((r.m == 16 || r.m == 32 || r.m == 64) && !r.kv8)));   // the one-card wide / deep lists, bf16
    const std::string name = kernels::attention::attn_verify_dpas_variant(r.m, 32, r.kv8);
    CHECK(built.count(name) == 1);
    CHECK(model::q38::verify_attn_built(r.m, r.kv8, 24, 4) && model::q38::verify_attn_built(r.m, r.kv8, 12, 2));
    if (r.dpas_from == model::q38::kDpasNever) {
      for (uint32_t keys : depths)
        CHECK(model::q38::verify_attn_kind(r.m, keys, r.kv8, 24, 4) == VerifyAttn::V2);
      CHECK(model::q38::verify_attn_depth_free(r.m, r.kv8));
    } else {
      CHECK(model::q38::verify_attn_kind(r.m, r.dpas_from, r.kv8, 24, 4) == VerifyAttn::Dpas);
      CHECK(model::q38::verify_attn_kind(r.m, 131072, r.kv8, 24, 4) == VerifyAttn::Dpas);
      if (r.dpas_from > 0)
        CHECK(model::q38::verify_attn_kind(r.m, r.dpas_from - 1, r.kv8, 24, 4) == VerifyAttn::V2);
      CHECK(model::q38::verify_attn_depth_free(r.m, r.kv8) == (r.dpas_from <= 1));
    }
    const bool two = r.dpas_from != model::q38::kDpasNever && r.dpas_from > 1;
    CHECK(model::q38::verify_attn_deep_from(r.m, r.kv8, 24, 4) == (two ? r.dpas_from : model::q38::kDpasNever));
    CHECK(model::q38::verify_attn_deep_from(r.m, r.kv8, 16, 2) == model::q38::kDpasNever);
    // 7: the per-card heads, row for row the one-card rule
    for (uint32_t keys : depths)
      CHECK(model::q38::verify_attn_kind(r.m, keys, r.kv8, 12, 2) == model::q38::verify_attn_kind(r.m, keys, r.kv8, 24, 4));
    CHECK(model::q38::verify_attn_deep_from(r.m, r.kv8, 12, 2) == model::q38::verify_attn_deep_from(r.m, r.kv8, 24, 4));
    // M = 5..8 too (a DFlash drafter's verify rows under TP); the wide list is one card's only
    if (r.m <= 8) CHECK(built.count(kernels::attention::attn_verify_dpas_variant(r.m, 32, r.kv8, 12, 2)) == 1);
    std::printf("row M=%u %s: dpas_from %s\n", r.m, r.kv8 ? "int8" : "bf16",
                r.dpas_from == model::q38::kDpasNever ? "never" : std::to_string(r.dpas_from).c_str());
  }
  CHECK(rows == 17);   // bf16 and int8 at M = 2..8, bf16 at 16, 32 and 64
  for (uint32_t M : {5u, 6u, 7u, 8u}) {
    CHECK(model::q38::verify_attn_row(M, true)->dpas_from == 0);
    CHECK(model::q38::verify_attn_depth_free(M, true));
    CHECK(model::q38::verify_attn_deep_from(M, true, 24, 4) == model::q38::kDpasNever);
    for (uint32_t keys : depths)
      CHECK(model::q38::verify_attn_kind(M, keys, true, 24, 4) == VerifyAttn::Dpas);
  }
  // a DPAS list's key blocks - 8 at M = 8 (every head form and KV form the rule binds there, paged too,
  // each with its reduce), 32 elsewhere
  for (uint32_t M : {2u, 3u, 4u, 5u, 6u, 7u, 16u, 32u, 64u}) CHECK(model::q38::verify_attn_blocks(M) == 32);
  CHECK(model::q38::verify_attn_blocks(8) == 8);
  for (bool kv8 : {false, true})
    for (const std::string& n : {kernels::attention::attn_verify_dpas_variant(8, 8, kv8),
        kernels::attention::attn_verify_dpas_variant(8, 8, kv8, 12, 2),
                                 kernels::kv_paged(kernels::attention::attn_verify_dpas_variant(8, 8, kv8)),
                                 kv8 ? kernels::attention::attn_v2_kv8_variant(8,
                                     8) : kernels::attention::attn_v2_variant(8, 8),
                                 kv8 ? kernels::attention::attn_v2_kv8_variant(8, 8, 12,
                                     2) : kernels::attention::attn_v2_variant(8, 8, 12, 2),
                                 kernels::kv_paged(kv8 ? kernels::attention::attn_v2_kv8_variant(8,
                                     8) : kernels::attention::attn_v2_variant(8, 8))})
      if (!built.count(n)) {
        std::fprintf(stderr, "the 8-row DPAS verify binds %s, which no CMake line builds\n", n.c_str());
        CHECK(false);
      }
  CHECK(model::q38::verify_attn_kind(9, 32768, false, 24, 4) == VerifyAttn::V2);
  CHECK(model::q38::verify_attn_kind(16, 1, false, 24, 4) == VerifyAttn::Dpas);   // DPAS from the first key
  CHECK(model::q38::verify_attn_kind(64, 1, false, 24, 4) == VerifyAttn::Dpas);   // the deep lists, the same
  CHECK(model::q38::verify_attn_kind(16, 32768, true, 24, 4) == VerifyAttn::V2);
  // 16 / 2 heads keep v2 in the wide lists too.
  for (uint32_t M : {16u, 32u, 64u}) {
    for (uint32_t keys : depths)
      for (bool kv8 : {false, true})
        CHECK(model::q38::verify_attn_kind(M, keys, kv8, 16, 2) == VerifyAttn::V2);
    CHECK(model::q38::verify_attn_deep_from(M, false, 16, 2) == model::q38::kDpasNever);
  }
  CHECK(kernels::attention::attn_verify_chunk_rows(24, 4) == 16);
  // 8: one sequence on one card binds the one form at every M (one_form_attn): 1..8 both KV forms, 16 / 32 / 64 bf16,
  // each binary and its reduce at the pool's key blocks, unpaged; never at a tensor-parallel card's heads
  for (bool kv8 : {false, true})
    for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u, 32u, 64u}) {
      CHECK(!model::q38::one_form_attn(M, kv8, 12, 2) && !model::q38::one_form_attn(M, kv8, 16, 2));
      if (!model::q38::one_form_attn(M, kv8, 24, 4)) {
        CHECK(kv8 && M > 8);
        continue;
      }
      for (const std::string& n : {kernels::attention::attn_verify_dpas_variant(M, model::q38::kPoolAttnBlocks, kv8),
                                   kv8 ? kernels::attention::attn_v2_kv8_variant(M, model::q38::kPoolAttnBlocks)
                                       : kernels::attention::attn_v2_variant(M, model::q38::kPoolAttnBlocks)})
        if (!built.count(n)) {
          std::fprintf(stderr, "the one form at %u rows binds %s, which no CMake line builds\n", M, n.c_str());
          CHECK(false);
        }
    }
  std::printf("verify_attn_test: PASS (%zu table rows, %zu built names)\n", rows, built.size());
  return 0;
}
