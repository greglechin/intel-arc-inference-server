// every binary Qwen3.8's verify lists bind at M = 5..8 (delta_step over 8 state slots, int8 lm_head, bf16 KV, attention v2)
// and its DFlash 2 drafter's bf16 linears at the block's 8 rows, formed as model/qwen38/record.cc and the drafter form
// them, against the binaries CMake builds (passed as arguments, `kernel_<name>`). Host
// only, no device: a name a list would ask for that no CMake line builds fails here on the
// host instead of at capture on the GPU machine.
//
// usage: verify_m8_names_test <the B70_VERIFY_M8 block's kernel_*...> -- <reused kernel_*>
// The first list must be exactly bound (nothing in the block is dead); the union must cover
// every bound name.
#include <cstdio>
#include <set>
#include <string>
#include <utility>

#include "check.h"
#include "kernels/attention/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/qwen35.h"

namespace {

// model::q38::DecodeScratch::kAttnV2Blocks / kNormGroups, as the names carry them; the
// 8 state slots of delta_step_slots.
constexpr unsigned kT = 32, kG = 20, kSlots8 = 8;

std::string bf16(unsigned M, unsigned K, unsigned N) {
  return kernels::linear::gemv_bf16_variant(M, K, N, kernels::linear::gemv_bf16_tiling(N));
}

// record.cc's verify walk on Qwen3.8 at M rows: the decode list (dense layers, the
// checkpoint's bf16 a||b, the int8 head) with the 8-slot delta_step, then head_kv_fill.
void verify_names(const model::ModelDesc& d, unsigned M, std::set<std::string>& out) {
  using mqb::blocks::LinearId;
  const unsigned H = d.hidden, k = d.gdn_k_heads, v = d.gdn_v_heads, q = d.fa_q_heads,
                 kv = d.fa_kv_heads;
  out.insert(kernels::embedding::embed_gather_variant(M, H));
  out.insert(kernels::residual::prep_res_fold_variant(M, H, 0, kG));   // layer 0's input norm
  for (LinearId id : {LinearId::OutProj, LinearId::OProj, LinearId::Down})
    out.insert(kernels::residual::prep_res_fold_variant(M, H, d.shape(id).S, kG));
  out.insert(kernels::residual::prep_res_fold_variant(M, H, d.ffn_fold_s(), kG));   // the final norm
  out.insert(kernels::residual::prep_norm_finish_variant(M, H, kG, kG));
  for (LinearId id : {LinearId::QkvZ, LinearId::OutProj, LinearId::Qkv, LinearId::OProj,
                      LinearId::GateUp, LinearId::Down}) {
    const mqb::blocks::GemvShape& s = d.shape(id);
    out.insert(kernels::linear::int4_linear_variant(M, s.K, s.N, s.S, s.layout));
    // the residual norm before it folded into its activation load
    const kernels::linear::SmallMTuning* t = kernels::linear::small_m_tuning(s.K, s.N, s.S, s.layout);
    if (t && kernels::linear::gemm_sm_norm_x(M, *t)) out.insert(kernels::linear::gemm_sm_norm_x_variant(M, *t, kG));
  }
  out.insert(bf16(M, H, d.shape(LinearId::AB).N));
  out.insert(kernels::residual::prep_silu_mul_variant(M, d.intermediate));   // after linear_step_int4 (forced)
  {   // after linear_rows's gate||up - its S 1 build when the row is the one-slice 2x8 work-group
    const mqb::blocks::GemvShape& gu = d.shape(LinearId::GateUp);
    const kernels::linear::SmallMTuning* t = kernels::linear::small_m_tuning(gu.K, gu.N, gu.S, gu.layout);
    if (t) out.insert(kernels::residual::gemm_sm_silu_variant(M, d.intermediate, kernels::linear::gemm_sm_out_s(*t), gu.S));
  }
  out.insert(kernels::delta::gdn_step_slots_variant(M, d.gdn_layers, k, v, kSlots8));
  out.insert(kernels::residual::prep_gated_head_variant(M, k, v));
  out.insert(kernels::attention::attn_prep_variant(M, q, kv));
  out.insert(kernels::attention::attn_v2_variant(M, kT, q, kv));
  out.insert(kernels::linear::int8_linear_variant(M, H, model::Qwen35::kVocab));
  out.insert(kernels::head::argmax_stage1_variant(M, d.vocab_used));
  out.insert(kernels::head::argmax_stage2_variant());
  // head_kv_fill (head_front)
  out.insert(kernels::residual::prep_res_fold_pair_variant(M, H, kG));             // both pre-fc norms
  out.insert(kernels::residual::prep_norm_finish_pair_variant(M, H, kG, kG));
  out.insert(bf16(M, 2 * H, H));                                          // fc
  out.insert(kernels::residual::prep_res_fold_zero_variant(M, H, kG));
  out.insert(bf16(M, H, d.fa_qkv_n()));                                   // q||k||v
  out.insert(kernels::attention::attn_prep_s1_variant(M, q, kv));
}

// the drafter's linears at the block's rows, in bf16
void draft_names(std::set<std::string>& out) {
  const kernels::drafter::Shape& s = kernels::drafter::kQwen38;
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{5120, 6144}, {4096, 5120}, {5120, 34816}, {17408, 5120},
                             {25600, 5120}, {5120, 2048}, {5120, 1280}, {5120, 256}})
    out.insert(bf16(s.M, K, N));
}

}  // namespace

int main(int argc, char** argv) {
  std::set<std::string> block, all;
  bool other = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--") {
      other = true;
      continue;
    }
    CHECK(a.rfind("kernel_", 0) == 0);
    (other ? all : block).insert(a.substr(7));
  }
  CHECK(!block.empty());
  all.insert(block.begin(), block.end());

  const model::ModelDesc& d = model::qwen38();
  std::set<std::string> bound;
  for (unsigned M = 5; M <= 8; ++M) verify_names(d, M, bound);
  draft_names(bound);

  int bad = 0;
  for (const std::string& n : bound)
    if (!all.count(n)) {
      std::fprintf(stderr, "the M = 5..8 lists bind %s, which no CMake line given here builds\n",
                   n.c_str());
      ++bad;
    }
  for (const std::string& n : block)
    if (!bound.count(n)) {
      std::fprintf(stderr, "%s is built by the B70_VERIFY_M8 block but no list binds it\n",
                   n.c_str());
      ++bad;
    }
  CHECK_EQ(bad, 0);
  // A few names spelled out, so a change in a helper is seen here and not only as a
  // missing file on the GPU machine.
  CHECK_EQ(kernels::delta::gdn_step_slots_variant(8, 48, 16, 48, 8), std::string("delta_step_slots_M8_N8"));
  CHECK_EQ(kernels::delta::gdn_step_slots_variant(4, 48), std::string("delta_step_slots_M4"));
  CHECK_EQ(kernels::delta::gdn_step_slots_variant(2, 30, 16, 32, 8),
           std::string("delta_step_slots_M2_N8_G30_GK16V32"));
  CHECK_EQ(kernels::attention::attn_v2_variant(8, kT), std::string("attention_step_walk_M8_T32"));
  CHECK_EQ(bf16(8, 5120, 256), std::string("linear_step_bf16_M8_K5120_N256_C16_S16"));
  CHECK_EQ(bf16(8, 5120, 2048), std::string("linear_step_bf16_M8_K5120_N2048"));
  std::printf("verify_m8_names_test OK: %zu names bound (verify M = 5..8 + the draft-cost "
              "probe), %zu in the block, all built\n",
              bound.size(), block.size());
  return 0;
}
