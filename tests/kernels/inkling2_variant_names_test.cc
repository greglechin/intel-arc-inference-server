// Every row of Inkling's kernel tables (kernels::sets::kInkling, kInklingPrompt: the b70_variant rows of
// src/kernels/CMakeLists.txt) is a binary the engine binds, and every name it binds is a row. Host only.
#include <set>
#include <span>
#include <string>
#include <utility>
#include "check.h"
#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/lists.h"
#include "kernels/residual/kernels.h"
#include "kernels/sets/inkling.h"
#include "kernels/sets/inkling_prompt.h"
#include "kernels/shapes.h"

namespace {

bool same(const char* what, const std::set<std::string>& want, std::span<const kernels::Variant> table) {
  std::set<std::string> built;
  for (const auto& v : table) built.emplace(v.name);
  for (const auto& n : want)
    if (!built.contains(n)) std::fprintf(stderr, "Missing Inkling %s kernel %s\n", what, n.c_str());
  for (const auto& n : built)
    if (!want.contains(n)) std::fprintf(stderr, "Unexpected Inkling %s kernel %s\n", what, n.c_str());
  std::printf("Inkling %s kernel names: %zu variants\n", what, want.size());
  return want == built;
}

}  // namespace

int main() {
  std::set<std::string> want;
  for (unsigned m = 1; m <= 8; ++m) {
    for (const auto& [k, n] : kernels::kInklingInt8Linears) want.insert(kernels::linear::int8_rows(m, k, n));
    for (const auto& [k, n] : kernels::kInklingBf16Linears) want.insert(kernels::linear::gemv_bf16_variant(m, k, n,
        {64, 1}));
    want.insert(kernels::linear::qkv_relative(m));
    want.insert(kernels::linear::controller(m, true));
    want.insert(kernels::linear::controller(m, false));
    want.insert(kernels::embedding::embed_rows(m));
    want.insert(kernels::head::argmax_rows(m));
    want.insert(kernels::experts::fp4(m, common::ExpertFpFormat::Nvfp4));
    want.insert(kernels::experts::fp4(m, common::ExpertFpFormat::Mxfp8));
    want.insert(kernels::attention::step_window(m, true));
    want.insert(kernels::attention::step_window(m, false));
    want.insert(kernels::attention::step_window(m, false) + "_KV8");
    // several requests: a request's own lists (its pages), a row step's (the rows of several requests)
    want.insert(kernels::attention::step_window(m, false) + "_PAGED");
    want.insert(kernels::attention::step_window(m, false) + "_KV8_PAGED");
    if (m > 1) {
      for (const std::string& v : {kernels::experts::fp4_rows(m, common::ExpertFpFormat::Nvfp4),
                                   kernels::experts::fp4_rows(m, common::ExpertFpFormat::Mxfp8)})
        want.insert(v);
    }
    want.insert(kernels::linear::bf16_linear(m, kernels::InklingDesc::hidden, kernels::InklingDesc::kv_n));   // the drafter's context k / v
    want.insert(kernels::linear::gemm_sm_variant(m, *kernels::linear::small_m_tuning(kernels::InklingDesc::hidden,
        kernels::InklingDesc::head_rows, 1, 3)));
    want.insert(kernels::linear::int8_rows(m, kernels::InklingDesc::hidden, 512));                     // the candidate head's rescore
    want.insert(kernels::linear::gemv_i8w_variant(m, kernels::InklingDesc::hidden, kernels::linear::kTapColumns));
    if (m == 1) want.insert(kernels::linear::gemv_i8w_variant(m, kernels::InklingDesc::hidden,
        kernels::linear::kTapColumns) + "_KS");
    if (m >= kernels::attention::kOneCardAttnRowSplitFrom)   // one card's decode rows over two work-groups, own lists and pages
      for (const std::string& v : {kernels::attention::step_window(m, true), kernels::attention::step_window(m, false),
          kernels::attention::step_window(m, false) + "_KV8"}) {
        want.insert(v + "_RS2");
        if (v != kernels::attention::step_window(m, true)) want.insert(v + "_RS2_PAGED");
      }
    // `--parallel tp`
    want.insert(kernels::linear::tp_qkv_relative(m));
    want.insert(kernels::linear::tp_o_proj(m));
    want.insert(kernels::experts::tp_fp4(m, common::ExpertFpFormat::Nvfp4));
    want.insert(kernels::experts::tp_fp4(m, common::ExpertFpFormat::Mxfp8));
    want.insert(kernels::attention::tp_step_window(m, true));
    want.insert(kernels::attention::tp_step_window(m, false));
    want.insert(kernels::attention::tp_step_window(m, false) + "_KV8");
    if (m > 1)   // the decode's rows over two work-groups (kTpAttnRowSplit)
      for (const std::string& v : {kernels::attention::tp_step_window(m, true), kernels::attention::tp_step_window(m,
          false), kernels::attention::tp_step_window(m, false) + "_KV8"})
        want.insert(v + "_RS2");
    for (unsigned rank = 0; rank < 2; ++rank) want.insert(kernels::cards::tp_mail_cross(m, rank));
    // several requests under tp: a request's own lists (its pages; the row split at 2..8 rows), a row step's
    for (const std::string& v : {kernels::attention::tp_step_window(m, false), kernels::attention::tp_step_window(m,
        false) + "_KV8"}) {
      want.insert(v + "_PAGED");
      if (m > 1) want.insert(v + "_RS2_PAGED");
    }
    want.insert(kernels::linear::bf16_linear(m, kernels::InklingDesc::hidden, kernels::InklingDesc::kv_n / 2));   // the drafter's context k / v under tp
  }
  // the row steps of 9..16 rows (one card and tp): their linears, controllers, ids' glue and argmax, the row forms, the
  // crossings on their 16-row landing
  for (unsigned m = 9; m <= 16; ++m) {
    for (const auto& [k, n] : {std::pair{kernels::InklingDesc::q_n, kernels::InklingDesc::hidden}, std::pair{kernels::InklingDesc::hidden, kernels::InklingDesc::head_rows}})
      want.insert(kernels::linear::int8_rows(m, k, n));
    want.insert(kernels::linear::gemv_i8w_variant(m, kernels::InklingDesc::hidden, kernels::linear::kTapColumns));
    for (const std::string& v : {kernels::linear::qkv_relative(m), kernels::linear::controller(m, true),
        kernels::linear::controller(m, false), kernels::head::argmax_rows(m),
                                 kernels::experts::fp4_rows(m, common::ExpertFpFormat::Nvfp4),
                                 kernels::experts::fp4_rows(m, common::ExpertFpFormat::Mxfp8),
                                     kernels::linear::tp_qkv_relative(m), kernels::linear::tp_o_proj(m),
                                 kernels::experts::tp_fp4(m, common::ExpertFpFormat::Nvfp4), kernels::experts::tp_fp4(m, common::ExpertFpFormat::Mxfp8),
                                 kernels::cards::tp_mail_cross(m, 0), kernels::cards::tp_mail_cross(m, 1)})
      want.insert(v);
  }
  // a row step's forms with a row's one-request bits (one card and tp): the decode attention over the row table, o_proj
  // with its convolution, the crossing on the fp32 wire
  for (unsigned m = 2; m <= 16; ++m) {
    for (const auto& [local, kv8] : {std::pair{true, false}, std::pair{false, false}, std::pair{false, true}}) {
      want.insert(kernels::attention::step_window_rows(m, local, kv8));
      want.insert(kernels::attention::tp_step_window_rows(m, local, kv8));
    }
    want.insert(kernels::linear::o_proj_conv_rows(m));
    for (unsigned rank = 0; rank < 2; ++rank) want.insert(kernels::cards::tp_mail_cross_f32(m, rank));
  }
  want.emplace(kernels::residual::kConvMixWide);
  want.emplace(kernels::attention::kTpPrepRelative);
  want.insert(std::string(kernels::attention::kTpPrepRelative) + "_KV8");
  for (const char* form : {"_PAGED", "_KV8_PAGED", "_ROWS",
      "_KV8_ROWS"}) want.insert(std::string(kernels::attention::kTpPrepRelative) + form);
  want.insert(std::string(kernels::residual::kTpConvMix) + "_ROWS");
  want.emplace(kernels::residual::kTpConvMix);   // the prompt pass's tp builds are outside this list
  for (const auto& [k, n] : kernels::kInklingTpDraftBf16Linears) want.insert(kernels::linear::bf16_linear(8, k, n));
  for (auto n : {kernels::drafter::kTpDraftPrep, kernels::drafter::kTpDraftWindow, kernels::drafter::kTpDraftGlobal, kernels::drafter::kTpDraftGlobalDpas, kernels::linear::kTpDraftHead,
                 kernels::linear::kTpDraftFold})
    want.emplace(n);
  for (unsigned rank = 0; rank < 2; ++rank) {
    want.insert(kernels::drafter::tp_draft_recurrent(rank));
    want.insert(kernels::drafter::tp_draft_recurrent_seqs(rank));   // the batched draft's 31-row candidate merge
  }
  want.insert(kernels::linear::o_proj_conv());
  want.emplace(kernels::drafter::kHeadCandidates);
  want.insert(kernels::head::head_candidates());
  for (const auto format : {common::ExpertFpFormat::Nvfp4, common::ExpertFpFormat::Mxfp8})
    want.insert(kernels::experts::fp4(1, format) + "_POST");
  want.emplace(kernels::residual::kConvMixController);
  want.emplace(kernels::residual::kConvMixSplit);   // the decode glue a row over several work-groups
  want.emplace(std::string(kernels::attention::kPrepRelative) + "_FUSED");
  want.emplace(std::string(kernels::attention::kPrepRelative) + "_FUSED_KV8");
  for (const char* form : {"_FUSED_PAGED", "_FUSED_KV8_PAGED", "_FUSED_ROWS", "_FUSED_KV8_ROWS"})
    want.insert(std::string(kernels::attention::kPrepRelative) + form);
  want.insert(std::string(kernels::residual::kConvMix) + "_ROWS");
  want.insert(kernels::experts::fp4_route());
  want.insert(kernels::experts::fp4_route() + "_M1_FUSED");
  want.insert(kernels::experts::fp4_route_select());
  want.insert(kernels::linear::markov_linear());
  for (const auto& [k, n] : kernels::kInklingDraftBf16Linears) want.insert(kernels::linear::bf16_linear(8, k, n));
  want.insert(kernels::linear::int8_rows(1, 256, kernels::InklingDesc::head_rows));
  for (auto n : {kernels::drafter::kDraftPrep, kernels::drafter::kDraftWindow, kernels::residual::kConvMix,
      kernels::attention::kPrepRelative, kernels::drafter::kDraftGlobal, kernels::drafter::kDraftGlobalDpas,
          kernels::drafter::kDraftRecurrent}) want.emplace(n);
  want.insert(std::string(kernels::drafter::kDraftRecurrent) + "_SEQS");   // several requests' batched draft
  for (const char* form : {"_PAIR_VERIFY", "_KV8_PAIR_VERIFY", "_PAIR_VERIFY_PAGED", "_KV8_PAIR_VERIFY_PAGED"})
    want.insert(kernels::attention::prompt_window(false) + form);   // deep verify
  for (const bool local : {true, false})   // a row step's attention, one card and tp
    for (const char* form : {"_PAIR_ROWS", "_KV8_PAIR_ROWS"}) {
      if (local && form[1] == 'K') continue;   // the rings stay bf16
      want.insert(kernels::attention::prompt_window(local) + form);
      want.insert(kernels::attention::tp_prompt_window(local) + form);
    }
  CHECK(same("decode", want, kernels::sets::kInkling));

  // The prompt pass, one card and tp.
  std::set<std::string> prompt;
  for (const auto format : {common::ExpertFpFormat::Nvfp4, common::ExpertFpFormat::Mxfp8})
    for (bool gate_up : {false, true}) {
      prompt.insert(kernels::experts::prompt_fp4_gemm(format, gate_up));
      prompt.insert(kernels::experts::tp_prompt_fp4_gemm(format, gate_up));
    }
  for (const std::string_view n :
       {kernels::residual::kConvMixPrompt, kernels::residual::kTpConvMixPrompt, kernels::experts::kPromptFp4, kernels::experts::kTpPromptFp4, kernels::cards::kTpRowSums})
    prompt.emplace(n);
  for (const std::string_view prep : {kernels::attention::kPromptPrepRelative, kernels::attention::kTpPromptPrepRelative}) {
    prompt.emplace(prep);
    prompt.insert(std::string(prep) + "_KV8");
  }
  for (const char* form : {"_PAGED", "_KV8_PAGED"}) {
    prompt.insert(std::string(kernels::attention::kPromptPrepRelative) + form);
    prompt.insert(std::string(kernels::attention::kTpPromptPrepRelative) + form);
  }
  for (const char* form : {"_PAIR_PAGED", "_KV8_PAIR_PAGED", "_KV8_I8S_PAIR_PAGED"})
    prompt.insert(kernels::attention::tp_prompt_window(false) + form);
  for (const char* form : {"_PAIR_PAGED", "_KV8_PAIR_PAGED", "_KV8_I8S_PAIR_PAGED"})
    prompt.insert(kernels::attention::prompt_window(false) + form);   // several requests: a prompt into a request's pages
  for (bool local : {false, true}) {
    prompt.insert(kernels::attention::prompt_window(local));   // the 8-row form: inkling2_pf_attn_test's yardstick for the pair
    prompt.insert(kernels::attention::prompt_window(local) + "_PAIR");
    prompt.insert(kernels::attention::tp_prompt_window(local) + "_PAIR");
  }
  for (const char* form : {"_KV8", "_KV8_PAIR", "_KV8_I8S_PAIR"})
    prompt.insert(kernels::attention::prompt_window(false) + form);
  for (const char* form : {"_KV8_PAIR", "_KV8_I8S_PAIR"}) prompt.insert(kernels::attention::tp_prompt_window(false) + form);
  prompt.emplace(kernels::experts::kPromptSort);
  prompt.emplace(kernels::drafter::kDraftContextPrompt);
  prompt.emplace(kernels::drafter::kTpDraftContextPrompt);
  for (unsigned k : {kernels::InklingDesc::hidden, 3072u, 1536u}) prompt.insert("linear_prompt_int8_rot256_K" + std::to_string(k));   // the int8 pass
  for (unsigned n : {kernels::InklingDesc::inter, 2 * kernels::InklingDesc::inter}) prompt.insert(kernels::experts::prompt_shared_s4(n));   // two cards' s4 experts
  prompt.emplace(kernels::experts::kTpPromptGateUpS4);   // `tp`'s int8 gate||up, the fused form
  CHECK_EQ(std::string(kernels::experts::kTpPromptGateUpS4), std::string("experts_prompt_int8_gate_up_K2304_N1152_S4"));
  for (unsigned sn : {2u, 4u}) {
    prompt.insert(kernels::linear::pf_gemm_small_variant(2, 2, sn, false) + (sn == 2 ? "" : ""));
    prompt.insert(kernels::linear::pf_gemm_small_variant(2, 2, sn, false) + (sn == 2 ? "_CS" : "_CS"));   // int8 scales
  }
  for (const std::string& n : {kernels::linear::pf_gemm_variant(false), std::string("linear_prompt_bf16_T0_CS"),
      std::string("linear_unpack_tiles_1024"),
                               kernels::linear::pf_gemm_i8_variant(false),
                               kernels::linear::pf_gemm_i8_m128_variant(kernels::linear::pf_gemm_i8_variant(false))})
    prompt.insert(n);
  CHECK(same("prompt", prompt, kernels::sets::kInklingPrompt));
  // A controller as one launch: its name, and the cards it is for - an Xe-core a (row, stream), at 20 and 32 cores.
  CHECK_EQ(kernels::residual::conv_mix_one(8, 3), std::string(kernels::residual::kConvMixSplit) + "_ONE_M8_S3");
  for (const unsigned m : {7u, 8u, 9u, 10u}) {
    CHECK(kernels::residual::conv_mix_one_fits(m, 3, 32));
    CHECK(!kernels::residual::conv_mix_one_fits(m, 3, 20));
  }
  CHECK(kernels::residual::conv_mix_one_fits(6, 3, 20));
  CHECK(!kernels::residual::conv_mix_one_fits(11, 3, 32));
  CHECK(kernels::residual::conv_mix_one_fits(16, 1, 20));
  CHECK(!kernels::residual::conv_mix_one_fits(16, 3, 32));
}
