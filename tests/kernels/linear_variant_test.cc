// The kernel a linear binds at M rows (kernels::linear::int4_linear_variant, int8_linear_variant, kSmallMTuning). Host only.
//
//   - one row: the shape's linear_rows where that row is built at M = 1, else linear_step_int4 / linear_step_int8;
//   - M >= 2: every tuned shape of Qwen3.8 (its int4 linears and the int8 head) binds
//     linear_rows at M = 2..8, and the shape's S is the one its consumer folds (the S table is one row per shape -
//     the same at every M, property R's precondition); an untuned
//     shape keeps linear_step_int4;
//   - the DFlash drafter's int8 linears and draft heads on linear_rows_int8;
//     Flash-Next's dense projections and int8 head at M 2..4.
#include <cstdio>
#include <string>

#include "check.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/qwen35.h"

using mqb::blocks::LinearId;

int main() {
  size_t tuned = 0;
  for (const model::ModelDesc* d : {&model::qwen38()}) {
    const LinearId int4[] = {LinearId::QkvZ, LinearId::OutProj, LinearId::Qkv, LinearId::OProj, LinearId::GateUp,
                             LinearId::Down};
    for (LinearId id : int4) {
      const mqb::blocks::GemvShape& s = d->shape(id);
      const kernels::linear::SmallMTuning* one = kernels::linear::pool_plain_tuning(s.K, s.N, s.S, s.layout);
      CHECK_EQ(kernels::linear::int4_linear_variant(1, s.K, s.N, s.S, s.layout),
               one ? kernels::linear::gemm_sm_variant(1, *one) : kernels::linear::gemv_variant(1, s.K, s.N, s.S, s.layout));
      const kernels::linear::SmallMTuning* t = kernels::linear::small_m_tuning(s.K, s.N, s.S, s.layout);
      CHECK(t != nullptr);   // every Qwen3.8 int4 decode linear is tuned
      // the consumer's fold is unchanged - except gate||up's one-slice 2x8 work-group, whose SiLU is the _S1 build
      if (id == LinearId::GateUp && kernels::linear::gemm_sm_out_s(*t) != s.S) {
        CHECK_EQ(kernels::linear::gemm_sm_out_s(*t), 1u);
        for (uint32_t M = 2; M <= 8; ++M)
          CHECK_EQ(kernels::residual::gemm_sm_silu_variant(M, d->intermediate, 1, s.S),
                   kernels::residual::prep_silu_mul_s1_variant(M, d->intermediate));
      } else {
        CHECK_EQ(kernels::linear::gemm_sm_out_s(*t), s.S);
        CHECK_EQ(kernels::residual::gemm_sm_silu_variant(2, d->intermediate, s.S, s.S),
                 kernels::residual::prep_silu_mul_variant(2, d->intermediate));
      }
      ++tuned;
      for (uint32_t M = 2; M <= 8; ++M)
        CHECK_EQ(kernels::linear::int4_linear_variant(M, s.K, s.N, s.S, s.layout),
                 kernels::linear::gemm_sm_variant(M, *t));
    }
    // the int8 head on linear_rows_int8
    for (uint32_t M = 2; M <= 8; ++M)
      CHECK(kernels::linear::int8_linear_variant(M, d->hidden, model::Qwen35::kVocab)
                .rfind("linear_rows_int8_M", 0) == 0);
  }
  // The S table is one row per shape: the same row (so the same S, row block, work-group) at every M.
  for (const kernels::linear::SmallMTuning& t : kernels::linear::kSmallMTuning)
    for (unsigned M : kernels::linear::gemm_sm_built_m(t)) {
      const std::string v = kernels::linear::gemm_sm_variant(M, t);
      CHECK(v.find("_M" + std::to_string(M) + "_") != std::string::npos);
      CHECK_EQ(kernels::linear::small_m_tuning(t.K, t.N, t.S, t.layout), &t);
    }
  // An untuned shape keeps linear_step_int4 at every M (a made-up one).
  CHECK_EQ(kernels::linear::int4_linear_variant(4, 3072, 1024, 2, 0),
      kernels::linear::gemv_variant(4, 3072, 1024, 2, 0));
  // the DFlash drafter's int8 linears (M 8) and the int8 head at its 7 draft rows on linear_rows_int8; the bf16 forms linear_step_bf16.
  size_t drafter = 0;
  for (bool v2 : {true, false}) {
    for (const std::string& v : kernels::drafter::draft_variants(v2, true, true)) {
      CHECK(v.rfind("linear_step_int8", 0) != 0);
      drafter += v.rfind("linear_rows_int8_M", 0) == 0;
    }
    for (const std::string& v : kernels::drafter::draft_variants(v2, false, false))
      CHECK(v.rfind("linear_rows", 0) != 0 && v.rfind("linear_step_int8", 0) != 0);
  }
  CHECK_EQ(drafter, size_t(9 + 7));   // v2: 8 linears + the head; v1: 6 + the head
  // Qwen3.8-Flash-Next's dense int4 projections and its int8 head at M 2..4 (the verify lists) and 16.
  {
    const unsigned H = 2560;
    const struct { unsigned K, N, S; } q4[] = {{H, 16384, 1}, {H, 13312, 2}, {6144, H, 8}};   // out_proj at S8
    for (const auto& r : q4) {
      const kernels::linear::SmallMTuning* t = kernels::linear::small_m_tuning(r.K, r.N, r.S, 0);
      CHECK(t != nullptr && t->mset == kernels::linear::kSmVerify16 && kernels::linear::gemm_sm_out_s(*t) == r.S);
      for (uint32_t M = 2; M <= 4; ++M)
        CHECK_EQ(kernels::linear::int4_linear_variant(M, r.K, r.N, r.S, 0),
            kernels::linear::gemm_sm_variant(M, *t));
    }
    CHECK_EQ(kernels::linear::int8_linear_variant(4, H, model::Qwen35::kVocab),
             std::string("linear_rows_int8_M4_K2560_N248320_wg"));
  }
  std::printf("linear_variant_test OK: %zu tuned int4 decode linears (Qwen3.8) on "
              "linear_rows, Flash-Next at M 2..4, the drafter on linear_rows_int8 (%zu names)\n",
              tuned, drafter);
  return 0;
}
