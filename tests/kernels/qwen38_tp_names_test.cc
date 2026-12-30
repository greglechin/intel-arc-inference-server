// Every binary Qwen3.8's tensor-parallel lists bind (model::q38::tp_decode_names: decode, MTP verify and draft, tap
// verify; model::q38::tp_prefill_names: the prompt pass) is compiled, and every row of the tp kernel table
// (kernels::sets::kTp) is bound by them or is a named exception. A start without a vision tower binds no M-RoPE
// build (`_MR`); with one, every target KV writer is its `_MR` twin and nothing else changes. Host only (names, no
// device).
#include <cctype>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <string>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/attention/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/sets/tp.h"
#include "model/qwen38/qwen35.h"
#include "model/qwen38/tp_names.h"

int main() {
  std::set<std::string> built;
  for (const kernels::Variant& v : kernels::sets::kTp) built.emplace(v.name);
  // Rows no tp list binds, and why.
  const std::map<std::string, const char*> unbound = [] {
    std::map<std::string, const char*> u;
    for (unsigned M = 1; M <= 8; ++M)
      for (unsigned rank = 0; rank < 2; ++rank)
        u.emplace("cards_step_M" + std::to_string(M) + "_K5120_G20_S4_F_T1_R" + std::to_string(rank),
                  "tp_kernels_test's stress: the trailer layout before 2026-11-14, against the production crossing");
    for (const char* k : {"3072", "8704"})
      u.emplace(std::string("linear_step_int4_M1_K") + k + "_N5120_S4_L0",
                "tp_fold_send_test's control: the folded lists bind the linear with cards_step_send as its tail");
    for (const char* kv : {"", "_KV8"}) {
      u.emplace(std::string("attention_rows_M8_T32_Q12KV2") + kv,
                "32 key blocks at 8 rows, of the loop that builds one card's: the lists bind 8 there");
      for (const char* pg : {"", "_PG2048"})
        u.emplace(std::string("attention_rows_M8_T8_Q12KV2") + kv + pg,
                  "attn_slice_wg_test's reference: the 8-row lists bind its _SW2 twin (kernels::attention::attn_verify_slice_wgs)");
    }
    for (const char* n : {"linear_step_int4_M1_K5120_N7168_S2_L0", "linear_step_int4_M1_K5120_N17408_S8_L0", "linear_step_int4_M1_K3072_N5120_S4_L0_TF"})
      u.emplace(n, "gemv_test's: the one-row lists bind linear_rows (kernels::linear::pool_plain_tuning)");
    u.emplace("linear_step_int4_M1_K5120_N8192_S1_L1_KS4",
              "gemv_test's: the decode lists bind qkv||z's linear_rows at one row (kernels::linear::pool_plain_tuning)");
    u.emplace("delta_prompt_scan_GK8V24", "qwen4exp_pf_gdn_bundle_test's plain walk, the bitwise reference of the _OB scans");
    return u;
  }();

  // [0] without a vision tower, [1] with one (model::q38::Weights::mrope)
  const std::set<std::string>* decode[2] = {&model::q38::tp_decode_names(false), &model::q38::tp_decode_names(true)};
  const std::set<std::string>* prefill[2] = {&model::q38::tp_prefill_names(false), &model::q38::tp_prefill_names(true)};
  const auto bound = [&](const std::string& n) {
    return decode[0]->contains(n) || decode[1]->contains(n) || prefill[0]->contains(n) || prefill[1]->contains(n);
  };
  int bad = 0;
  // The row lists of draft trees bind the chain lists' names with "_TREE" after them: the chain's always, the trees' where
  // the build has them all, else none.
  const model::ModelDesc& card = model::tp_card_desc(model::qwen38());
  std::set<std::string> trees;
  for (const bool kv8 : {false, true})
    for (const std::string& n : model::q38::rows_tree_names(card, kv8)) {
      CHECK(n.ends_with("_TREE") && decode[0]->contains(n.substr(0, n.size() - 5)));
      for (const std::set<std::string>* names : decode)
        if (names->contains(n) != (model::q38::rows_trees_built(card, kv8) || trees.contains(n))) {
          std::fprintf(stderr, "a tp list of draft trees binds %s: the build has it and the names do not, or the reverse\n",
                       n.c_str());
          ++bad;
        }
      if (model::q38::rows_trees_built(card, kv8)) trees.insert(n);
    }
  std::printf("%zu names of the lists of draft trees\n", trees.size());
  for (const std::set<std::string>* names : {decode[0], decode[1], prefill[0], prefill[1]})
    for (const std::string& n : *names)
      if (!kernel_declared(n) && !trees.contains(n)) {
        std::fprintf(stderr, "the tp lists bind %s, which no CMake line declares\n", n.c_str());
        ++bad;
      }
  for (const std::string& b : built)
    if (!bound(b) && !unbound.contains(b)) {
      std::fprintf(stderr, "%s is a row of the tp kernel table but no tp list binds it\n", b.c_str());
      ++bad;
    }
  for (const auto& [n, why] : unbound)
    if (bound(n)) {
      std::fprintf(stderr, "%s is listed as unbound (%s) but a tp list binds it\n", n.c_str(), why);
      ++bad;
    }
  // The M-RoPE tag: "_MR" not followed by a digit (cards_step_sum's _MR<rows> is a row count).
  const auto mr_at = [](const std::string& n) {
    for (size_t at = n.find("_MR"); at != std::string::npos; at = n.find("_MR", at + 1))
      if (at + 3 == n.size() || !std::isdigit(static_cast<unsigned char>(n[at + 3]))) return at;
    return std::string::npos;
  };
  size_t writers = 0;
  for (int pass = 0; pass < 2; ++pass) {
    const std::set<std::string>& off = pass ? *prefill[0] : *decode[0];
    const std::set<std::string>& on = pass ? *prefill[1] : *decode[1];
    for (const std::string& n : off)
      if (mr_at(n) != std::string::npos) {
        std::fprintf(stderr, "without a vision tower the tp lists bind %s, an M-RoPE build\n", n.c_str());
        ++bad;
      }
    // with the tower: the same names but each target KV writer's _MR twin (the card's 12 / 2 heads; the MTP head's
    // writers, _S1 and the prompt pass's at its own 24 / 4, keep index positions)
    std::set<std::string> plain;
    for (const std::string& n : on) {
      const size_t at = mr_at(n);
      const bool writer = (n.starts_with("attention_step_prep_M") || n.starts_with("attention_prompt_prep_")) &&
                          n.find("_Q12KV2") != std::string::npos && n.find("_S1") == std::string::npos;
      if ((at != std::string::npos) != writer) {
        std::fprintf(stderr, "with a vision tower the tp lists bind %s: %s\n", n.c_str(),
                     writer ? "a target KV writer without its M-RoPE build" : "an M-RoPE build of no target writer");
        ++bad;
      }
      writers += at != std::string::npos;
      plain.insert(at == std::string::npos ? n : n.substr(0, at) + n.substr(at + 3));
    }
    if (plain != off) {
      std::fprintf(stderr, "the %s names with a vision tower are not the plain ones' twins\n",
                   pass ? "prompt-pass" : "decode");
      ++bad;
    }
  }
  // the verify lists keep their rows pending (delta_step_defer): no tp list binds a state slot build
  for (const std::string& n : *decode[1]) CHECK(n.rfind("delta_step_slots_", 0) != 0);
  CHECK_EQ(bad, 0);
  CHECK(writers > 0);
  // A few names spelled out, so a change in a helper is seen here and not only as a missing file on the cards.
  for (const char* n : {"cards_step_M1_K5120_G20_S4_F_R1", "cards_step_M4_K5120_G20_S4_F_R0", "delta_step_M1_GK8V24",
                        "delta_step_defer_M3_GK8V24", "delta_step_defer_M8_GK8V24", "attention_step_walk_M8_T8_Q12KV2_KV8",
                        "attention_rows_M8_T8_Q12KV2_SW2", "cards_step_argmax_M1_N124160_U123917_B124160",
                        "drafter_mtp_confidence_N124160_U123917", "residual_step_silu_mul_M1_I8704",
                        "attention_step_prep_M1_Q12KV2_PG2048", "attention_rows_M8_T8_Q12KV2_KV8_SW2_PG2048",
                        "delta_step_rows_M8_GK8V24", "attention_step_walk_M5_T32_Q12KV2_KV8_ROWS_PG2048",
                        "attention_step_prep_M3_S1_ROWS_PG2048", "attention_step_prep_M3_Q12KV2_KV8_ROWS_PG2048"})
    CHECK(decode[0]->contains(n));
  for (const char* n : {"attention_step_prep_M1_Q12KV2_MR_PG2048", "attention_step_prep_M3_Q12KV2_MR_KV8_ROWS_PG2048",
                        "attention_step_prep_M3_S1_ROWS_PG2048"})
    CHECK(decode[1]->contains(n));
  for (const char* n : {"cards_prompt_fold_K5120_G20", "delta_prompt_scan_GK8V24_OB_V16",
                        "attention_prompt_kv8_raw_split_I8S_Q12KV2_FOLD", "linear_unpack_int4_1024_K8704_N5120_L0_BS",
                        "attention_prompt_prep_q16_Q12KV2", "attention_prompt_prep_kv8_I8S_Q12KV2", "attention_prompt_merge_Q12KV2_FOLD",
                        "attention_prompt_prep_q16_Q12KV2_PG2048", "attention_prompt_split_Q12KV2_PG2048_FOLD"})
    CHECK(prefill[0]->contains(n));
  CHECK(!prefill[0]->contains("attention_prompt_Q12KV2"));   // the plain flash forms are flash_split_test's references
  for (const char* n : {"attention_prompt_prep_q16_Q12KV2_MR", "attention_prompt_prep_kv8_I8S_Q12KV2_MR",
                        "attention_prompt_prep_q16_Q12KV2_MR_PG2048"})
    CHECK(prefill[1]->contains(n));
  std::printf("qwen38_tp_names_test OK: %zu decode and %zu prompt-pass names bound without a vision tower, %zu M-RoPE "
              "writers with one, %zu tp table rows (%zu unbound by name)\n",
              decode[0]->size(), prefill[0]->size(), writers, built.size(), unbound.size());
  return 0;
}
