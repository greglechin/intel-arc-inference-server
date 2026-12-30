#pragma once
#include <cstdint>
#include <string>
#include <string_view>

#include "kernels/cards/variants.h"
#include "kernels/drafter/dims.h"
#include "kernels/kernels.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (cards/) and the shapes their launches take.
namespace kernels::cards {

// tensor parallel prefill's residual fold of the two cards' halves (cards/prompt_fold.cl): residual_prompt_fold at S_PREV 1
// with its one slice replaced by p0 + p1.
inline std::string pf_tp_res_fold_variant(unsigned K, unsigned G) {
  return "cards_prompt_fold_K" + std::to_string(K) + "_G" + std::to_string(G);
}

// The two cards' partial sums as int8 rows (cards/prompt_int8_rows.cl: cards_prompt_int8_rows_pack, cards_prompt_int8_rows_sum) at the model's width K: `in_f32`
// the packed rows' source fp32 for bf16, `out_f32` the added rows fp32 for bf16. kPfTpI8Rows rows a work-group.
inline std::string pf_tp_i8_variant(unsigned K, bool in_f32 = false, bool out_f32 = false) {
  return "cards_prompt_int8_rows_K" + std::to_string(K) + (in_f32 ? "_IF32" : "") + (out_f32 ? "_OF32" : "");
}
inline constexpr unsigned kPfTpI8Rows = 4;

// Rows the crossing's landing and counters are laid out for (cards/step.cl TP_MROWS): DecodeScratchDims::kM; the row steps
// of 16 and 32 rows across requests cross on their own landing laid out for kTpWideMRows.
inline constexpr unsigned kTpMRows = 8;
inline constexpr unsigned kTpWideMRows = 32;

// The rows of the landing a list of `M` rows crosses on: the layout its kernels are built with.
constexpr unsigned tp_landing_rows(unsigned M) { return M > kTpMRows ? kTpWideMRows : kTpMRows; }

// cards_step_send + cards_step_fold for card `rank`: M rows of `hidden`, FOLD_G work-groups, `s_loc` local split-K slices folded
// into the one row that crosses; `mrows` the landing's rows (`_MR<mrows>` when not kTpMRows).
// `wire_bf16`: cards/step.cl's TP_WIRE_BF16 (both parts rounded to bf16 on the wire and in the fold), `_BF16`.
inline std::string tp_cross_variant(unsigned M, unsigned hidden, unsigned fold_g, unsigned s_loc, unsigned rank,
                                    unsigned mrows = kTpMRows, bool wire_bf16 = false) {
  return "cards_step_M" + std::to_string(M) + "_K" + std::to_string(hidden) + "_G" + std::to_string(fold_g) + "_S" +
         std::to_string(s_loc) + "_F_R" + std::to_string(rank) +
         (mrows == kTpMRows ? std::string() : "_MR" + std::to_string(mrows)) + (wire_bf16 ? "_BF16" : "");
}

// cards_step_argmax_stage1 / _stage2 over a card's `rows` logits, `used` of them real, its first id `base`.
inline std::string tp_argmax_variant(unsigned M, unsigned rows, unsigned used, unsigned base) {
  return "cards_step_argmax_M" + std::to_string(M) + "_N" + std::to_string(rows) + "_U" + std::to_string(used) + "_B" +
         std::to_string(base);
}

// cards/step.cl's send and sum at the drafter's 8 rows over a crossing of `s` slices (1: linear_rows_int8; 4: the int4 split-K).
// `M` 16 (DSpine's block) and 32 (the batched draft's), on the target's 32-row landing with a flag a chunk
// (TP_CHUNK_FLAG: cards_step_send at grid (FOLD_G, 1)).
inline std::string tp_draft_sum_variant(unsigned s, unsigned rank, unsigned M = drafter::kM) {
  return name("cards_step_sum", {s, rank, M == drafter::kM ? 0u : M});
}
inline constexpr unsigned kTpWg = 256, kTpOutS = 4, kTpFinishWg = 256;

// cards_step_sum's work-groups a row: 128 columns each (20 at Flash-Next's 2560)
inline constexpr unsigned tp_fold_g(const ShapeSet& sh = kFlashNext) { return sh.hidden / 128; }
inline constexpr unsigned kTpFoldG = tp_fold_g();
inline constexpr unsigned kTpWideOutChunks = kFlashNext.hidden / 32;   // 80
inline std::string tp_wide_sum_variant(unsigned rank, unsigned M = 16, const ShapeSet& sh = kFlashNext) {
  return "cards_step_M" + std::to_string(M) + "_K" + std::to_string(sh.hidden) + "_G" + std::to_string(sh.hidden / 128) +
         "_S1_X_R" + std::to_string(rank) + "_sum_W32";
}

// cards_step_sum with the next gated residual's combine and norm (cards/step.cl HC_TAIL): cards_step_sum(mine, land, ctr, state, spin_limit,
// ctrl, H, inj, norm_w, xn), grid (1, M), WG residual::kHcTailWg - bitwise cards_step_sum + residual_hyper_combine_norm _S1.
inline std::string tp_wide_sum_tail_variant(unsigned rank, unsigned M = 16, const ShapeSet& sh = kFlashNext) {
  return tp_wide_sum_variant(rank, M, sh) + "_HCT";
}
inline constexpr unsigned tp_out_fold_g(const ShapeSet& sh = kFlashNext) { return sh.hidden / 64 * kTpOutS; }
inline constexpr unsigned kTpOutFoldG = tp_out_fold_g();   // 160

// (the engine's marker for the block: a set's name, so only a set with the block builds its wide lists)
inline std::string tp_wide_moe_cross_variant(unsigned rank, unsigned M = kWideRows, const ShapeSet& sh = kFlashNext) {
  return "cards_step_M" + std::to_string(M) + "_K" + std::to_string(2 * sh.hidden) + "_G" +
         std::to_string(2 * sh.hidden / 128) + "_S1_X_R" + std::to_string(rank) + "_sum";
}
inline constexpr unsigned kTpMailFoldG = 9;   // the all-reduce's chunks a row: 256 columns each

// Past one row the bf16 wire (cards/step.cl TP_WIRE_BF16): half the bytes, the order kept, not bitwise the fp32 wire - the
// DSpark drafter's crossings only. A 16-row step crosses on its own landing laid out for 16 rows (TP_MROWS 16).
inline std::string tp_mail_cross(unsigned m, unsigned rank) { return name("mail_cross", {m, rank, kTpMailFoldG}); }

// The crossing on the fp32 wire at 2..16 rows (9..16 on the 16-row landing): a row's sum the one-row crossing's.
inline std::string tp_mail_cross_f32(unsigned m, unsigned rank) { return name("tp_cross_f32", {m, rank, kTpMailFoldG}); }

// The prompt pass's partial sums as linear::int8_rows rows (cards/prompt_int8_rows.cl: cards_prompt_int8_rows_pack of fp32 rows, cards_prompt_int8_rows_sum to fp32), in
// work-groups of kTpRowSumsGroup lanes, kPfTpI8Rows rows each.
inline constexpr std::string_view kTpRowSums = variant(kVariants, "tp_prefill_sums_i8");
inline constexpr uint32_t kTpRowSumsGroup = 64, kTpRowSumsRows = 4;

// The crossing of one card's row of best candidates (drafter::merge_variant's) to the other card.
inline std::string merge_cross_variant(unsigned H, unsigned rank) { return name("merge_cross", {H, rank}); }

}  // namespace kernels::cards
