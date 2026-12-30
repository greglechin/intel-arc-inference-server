#pragma once
#include <string>

#include "kernels/kernels.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (sparse_attention/) and the shapes their launches take.
namespace kernels::sparse_attention {

// --- the family's shapes (model::qwen4exp(); the capture checks the descriptor against them) ------------------
inline constexpr unsigned kBlock = 4, kTopBlocks = 512;

// --- the device-side constants -----------------------------------------------------------------------------
inline constexpr unsigned kTailSlots = 8;     // the open block's raw keys, slot p % 8 (4 would let
                                              // a 4-row launch overwrite a completing row's keys)
inline constexpr unsigned kListMax = 2052;    // 2048 + 3 tail + 1: the positions a row may attend (<= 2051)
inline constexpr unsigned kListRow = 2064;    // u32 words of one row's list: positions [0, count), the count at
                                              // word kCountWord, padding to 64 B (8256 B)
inline constexpr unsigned kCountWord = kListMax;
inline constexpr unsigned kScoreWg = 256, kSelectWg = 1024, kAttnTgt = 32;

// the int8 up-mix's work-group at M rows: at one row 64 lanes (4 streams x 16 columns) x UP_KSL sub-groups splitting
// the low rank's k-groups (residual::up_mix_ksl: 5 of Flash-Next's 10), at the verify rows residual::kUpMixWg (src/kernels/CMakeLists.txt);
// the bf16 _B comparison form residual::kUpMixWg
inline constexpr unsigned kAttnWg = 256;
inline constexpr unsigned kAttnPart = kFlashNext.head_dim + 2;    // {mx, sm, acc[256]} per (q head, slice, row)

// sparse_attention/select.cl's three kernels are one binary per M (prep, score, select: attention/step.cl's arrangement); a shape set's indexer
// heads tag it before the form ("sparse_attention_select_M1_T512_W1024_H8_I4H").
inline std::string qsa_variant(unsigned M, bool bf16 = false, const ShapeSet& s = kFlashNext) {
  return "sparse_attention_select" + m_(M) + "_T" + std::to_string(kTopBlocks) + "_W" + std::to_string(kSelectWg) + qsa_tag(s) +
         (bf16 ? "" : mr_tag(s) + "_I4H");
}

// The deep select (sparse_attention/select.cl's sparse_attention_select_cand + sparse_attention_select_from_cand, decode and verify rows, and prompt-pass chunks of at
// most kPfSelDeepRows rows): SEL_G slices a row, each slice's top kTopBlocks + 1 kept; a row's candidates kSelCandRow
// u32 words (keys, then blocks) after the score rows; rows that see fewer than kSelDeep blocks keep the plain select.
// Past kPfSelDeepRows rows the plain select is faster.
inline constexpr unsigned kSelG = 16, kSelCandRow = 2 * kSelG * (kTopBlocks + 1), kSelDeep = 2 * kSelG * (kTopBlocks + 1);
inline constexpr unsigned kPfSelDeepRows = 64;

// "sparse_attention_step_M1_T32" (sparse_attention_step + sparse_attention_step_reduce).
inline std::string qsa_attn_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return "sparse_attention_step" + m_(M) + "_T" + std::to_string(kAttnTgt) + attn_tag(sh);
}
inline std::string tp_qsa_attn_variant(unsigned M = 1, const ShapeSet& sh = kFlashNext) {
  return "sparse_attention_step_M" + std::to_string(M) + "_T32_Q" + std::to_string(sh.q_heads / 2) + "KV" +
         std::to_string(sh.kv_heads / 2);
}

// Qwen4-35B-A3B's sparse attention over int8 KV, one card's heads and a tp card's: the lists bind the dots on the
// bf16 DPAS (sparse_attention/step.cl QSA_DPAS, the _KV8_DP builds; q and the softmax weights rounded to bf16), at every row
// count. Over bf16 KV and on every other set the fp32 form stays.
inline bool qsa_kv8_dpas(const std::string& v) {
  const auto ends = [&](const std::string& t) {
    return v.size() >= t.size() && v.compare(v.size() - t.size(), t.size(), t) == 0;
  };
  return v.rfind("sparse_attention_step_M", 0) == 0 &&
         (ends("_T32" + attn_tag(kQwen4Moe)) ||
          ends("_T32_Q" + std::to_string(kQwen4Moe.q_heads / 2) + "KV" + std::to_string(kQwen4Moe.kv_heads / 2)));
}
inline constexpr unsigned kPfKt = 32, kPfSparseWg = 32;      // sparse_attention_prompt: list entries a tile, 2 sub-groups
inline constexpr unsigned kPfIdxLd = 768;                    // the indexer GEMM's row pitch: pf_ld(640) at Flash-Next's
                                                             // set (the runtime uses pf_ld(d.idx_n()): 1280 at 8 heads)

// "sparse_attention_prompt_Q24KV2" (its work-group: two sub-groups of 16, kPfSparseWg, at every GQA).
inline std::string pf_sparse_attn_variant(const ShapeSet& sh = kFlashNext) {
  return std::string("sparse_attention_prompt_Q") + std::to_string(sh.q_heads) + "KV" + std::to_string(sh.kv_heads);
}

// "sparse_attention_select_M2048_T512_W256_PF_I4H" (bf16: the reference form without the suffix). The prompt pass selects with 256
// lanes a row (decode's one row keeps kSelectWg): the same lists, faster at a prompt chunk's rows.
inline constexpr unsigned kPfSelectWg = 256;

// `head`: the MTP head's prompt pass (index positions: no _MR twin).
inline std::string pf_qsa_variant(unsigned C = kPfC, bool bf16 = false, const ShapeSet& s = kFlashNext, bool head = false) {
  return "sparse_attention_select" + m_(C) + "_T" + std::to_string(kTopBlocks) + "_W" + std::to_string(kPfSelectWg) + qsa_tag(s) +
         (bf16 || head ? "" : mr_tag(s)) + "_PF" + (bf16 ? "" : "_I4H");
}

// Its sparse_attention_select_score: SCORE_R rows a work-group (src/kernels/CMakeLists.txt), grid (ceil(n / kScoreWg), pf_score_groups).
inline constexpr unsigned kPfScoreRows = 4;

// The first count of sparse_attention_select_score over rows that end at position `end` at most (one past the last row's): the last row
// has end / kBlock complete blocks, kScoreWg a work-group.
inline unsigned score_groups(unsigned end) {
  const unsigned n = (end / kBlock + kScoreWg - 1) / kScoreWg;
  return n ? n : 1;
}
inline unsigned pf_score_groups(unsigned C) { return (C + kPfScoreRows - 1) / kPfScoreRows; }
inline std::string tp_pf_sparse_attn_variant(const ShapeSet& sh = kFlashNext) {   // "sparse_attention_prompt_Q12KV1"
  return "sparse_attention_prompt_Q" + std::to_string(sh.q_heads / 2) + "KV" + std::to_string(sh.kv_heads / 2);
}

// sparse_attention_select_M16_T512_W1024_PF_I4H_LD640 (decode's select width; the GEMV's pitch: the set's idx_n)
inline std::string wide_qsa_variant(unsigned M = kWideRows, const ShapeSet& sh = kFlashNext) {
  return qsa_variant(M, true, sh) + mr_tag(sh) + "_PF_I4H_LD" + std::to_string(sh.idx_n());
}

}  // namespace kernels::sparse_attention
