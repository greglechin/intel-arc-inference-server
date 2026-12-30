#pragma once
#include <string>

#include "kernels/head/variants.h"
#include "kernels/kernels.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (head/) and the shapes their launches take.
namespace kernels::head {

inline std::string head_cand_variant(unsigned K) { return "head_candidates_K" + std::to_string(K) + "_C64_NC512"; }
inline constexpr unsigned kHeadCandC = 64, kHeadCandNc = 512;   // head/candidates.cl's C and NC: 8 rows x 64

// VOCAB_USED (the ids the tokenizer defines) is baked: Qwen3.8's 248077 carries no
// suffix, any other count is `_V<vocab_used>`.
inline std::string argmax_stage1_variant(unsigned M, unsigned vocab_used) {
  return "head_argmax_stage1_M" + std::to_string(M) +
         (vocab_used == 248077 ? std::string() : "_V" + std::to_string(vocab_used));
}

// Stage 2 is a single work-group that loops m < ctrl.n_active internally: no
// variants at all, so the binary is named after the entry point.
// the 16-row list's stage 2 writes Control::wide_out and wide_cur[0] (CTRL_OUT 48, CTRL_CUR 32).
inline std::string argmax_stage2_variant(unsigned M = 1) {
  return M > 16 ? "head_argmax_stage2_W" + std::to_string(M) : M > 8 ? "head_argmax_stage2_W16" : "head_argmax_stage2";   // W32 / W64
}

// experts_step_table K splits, Flash-Next's; the CPU expert route (src/mqb/experts/cpu/expert_q4_run.h) sums in this order, bitwise.
inline constexpr unsigned kArgmaxChunk = 1024, kArgmaxWg = 256;
inline constexpr unsigned argmax_groups() { return (kFlashNext.vocab + kArgmaxChunk - 1) / kArgmaxChunk; }   // 243
inline std::string argmax1_variant(unsigned M) { return argmax_stage1_variant(M, kVocabUsed); }   // head_argmax_stage1_M1
inline std::string argmax2_variant() { return argmax_stage2_variant(); }
inline std::string head_candidates() { return head_cand_variant(InklingDesc::hidden); }
inline std::string argmax_rows(unsigned m) { return name("argmax", {m}); }

// The drafter's head and Markov fold by rows under tp: a card's half (kTpHeadHalf rows from rank x kTpHeadHalf) on the
// whole head's k-major tiles, and its pick (the all-reduce between).
inline constexpr unsigned kTpHeadHalf = InklingDesc::head_rows / 2;

}  // namespace kernels::head
