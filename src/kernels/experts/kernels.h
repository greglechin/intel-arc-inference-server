#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/experts/variants.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (experts/) and the shapes their launches take.
namespace kernels::experts {

// the mixture-of-experts block's three kernels (src/kernels/experts/step.cl) -
// experts_step_route, experts_step_gate_up, experts_step_down - in ONE binary per (M, shape), as residual/step.cl's entry
// points share theirs: `experts_step_M<M>_E<experts>_T<top_k>_D<hidden>_I<expert intermediate>`.
// Before them the decode list runs linear_step_bf16 over the router || shared-gate rows at
// N = MoeDesc::router_n() (linear::gemv_bf16_tiling: {16, 16} at 272).
inline std::string moe_variant(unsigned M, unsigned experts, unsigned top_k, unsigned hidden,
                               unsigned inter) {
  return "experts_step_M" + std::to_string(M) + "_E" + std::to_string(experts) + "_T" +
         std::to_string(top_k) + "_D" + std::to_string(hidden) + "_I" + std::to_string(inter);
}

// The two in-work-group K splits experts/step.cl is compiled with (its UP_KS / DN_KS, passed by
// src/kernels/CMakeLists.txt's MOE_DEFINES - the device side's one home). They fix the
// work-groups the capture sets: experts_step_gate_up 64 x UP_KS lanes, experts_step_down 16 x (top_k + 1)
// x DN_KS lanes; experts_step_route is one lane per expert. A host/device disagreement is a
// group-size error at capture, not a wrong sum.
inline constexpr unsigned kMoeUpKs = 4, kMoeDnKs = 2;
inline constexpr unsigned moe_gate_up_wg() { return 64 * kMoeUpKs; }
inline constexpr unsigned moe_down_wg(unsigned top_k) { return 16 * (top_k + 1) * kMoeDnKs; }

// experts_step_gate_up's grid x: (top_k + 1) slots x (2 I / 16 n-tiles / 4 per work-group).
inline constexpr unsigned moe_gate_up_groups(unsigned top_k, unsigned inter) {
  return (top_k + 1) * (2 * inter / 16 / 4);
}

namespace moe_route {
// The route row experts_step_route writes and the two expert kernels read: u32 words per
// (layer, token), experts/step.cl's R_* defines.
inline constexpr unsigned kWords = 32;
inline constexpr unsigned kIds = 0;          // u32 expert id of slot k, k < top_k
inline constexpr unsigned kWeights = 8;      // fp32 bits: w_k, a bf16 value
inline constexpr unsigned kSharedGate = 16;  // fp32 bits: s_b, a bf16 value
inline constexpr unsigned kProbs = 17;       // fp32 bits: p_k before renormalisation
inline constexpr unsigned kProb9 = 25;       // fp32 bits: p of rank top_k (first not taken)
}  // namespace moe_route

inline std::string pf_moe_route_gemm_variant(unsigned experts, unsigned top_k, unsigned hidden, unsigned inter,
                                             unsigned pitch) {
  return "experts_step_M1_E" + std::to_string(experts) + "_T" + std::to_string(top_k) + "_D" + std::to_string(hidden) +
         "_I" + std::to_string(inter) + "_R" + std::to_string(pitch);
}

// experts/prompt.cl's five entry points (gather, gather_i8, dequant_gu / _dn, combine), one
// binary per shape, named as experts/step.cl's decode binary is (moe_variant).
inline std::string pf_moe_variant(unsigned experts, unsigned top_k, unsigned hidden,
                                  unsigned inter) {
  return "pf_moe_E" + std::to_string(experts) + "_T" + std::to_string(top_k) + "_D" +
         std::to_string(hidden) + "_I" + std::to_string(inter);
}

// experts/prompt_sort.cl: the multi-work-group sort, experts_prompt_sort_hist / experts_prompt_sort_scan /
// experts_prompt_sort_scatter, at one (experts, top_k).
inline std::string pf_moe_sort_mw_variant(unsigned experts, unsigned top_k) {
  return "experts_prompt_sort_E" + std::to_string(experts) + "_T" + std::to_string(top_k);
}

// experts/prompt_int4.cl: the grouped GEMM read straight from the int4 blocks, at one expert
// block's K x N; SiLU epilogue (gate||up) or the plain bf16 one (down). Entry `experts_prompt_int4`.
// `table` (Flash-Next's expert tier): W is the layer's u64 table row (_TBL).
inline std::string pf_moe_q4gemm_variant(unsigned K, unsigned N, bool silu, bool table = false) {
  return "experts_prompt_int4_K" + std::to_string(K) + "_N" + std::to_string(N) + (silu ? "_SILU" : "") +
         (table ? "_TBL" : "");
}

// experts/prompt_bf16.cl at one expert block's K x N: bf16 or int8 (h8), SiLU epilogue (gate||up)
// or the plain bf16 one (down). Entry `experts_prompt_bf16`.
inline std::string pf_moe_gemm_variant(unsigned K, unsigned N, bool i8, bool silu) {
  return std::string("experts_prompt_bf16") + (i8 ? "_i8" : "") + "_K" + std::to_string(K) + "_N" +
         std::to_string(N) + (silu ? "_SILU" : "");
}

namespace pf_moe {
// The host's mirror of experts/prompt.cl's constants (its #defines; src/kernels/prefill/CMakeLists.txt
// passes TM). tests/kernels/pf_moe_ref.h reads them by name.
inline constexpr unsigned kTileM = 32;           // TM: rows per grouped-GEMM tile
inline constexpr unsigned kItemM = 64;           // MI: rows per fused-GEMM work item (experts_prompt_sort's items)
inline constexpr unsigned kQ4WgN = 256;          // columns per experts_prompt_int4 work-group (16 NB WGN)
inline constexpr unsigned kQ4AixWgN = 1024;      // the _AIX gate||up's columns per work-group (WGN 32: all of N 1024)
inline constexpr unsigned kQ4AixMinRows = 2048;  // the _AIX gate||up replaces the gather + _SHX from this chunk up
                                                 // (faster from there, slower on short chunks)
inline constexpr unsigned kNone = 0xFFFFFFFFu;   // a padding tile's block / row's token
inline constexpr unsigned kHdrTiles = 0, kHdrSharedRow = 1, kHdrRows = 2, kHdrC = 3,
                          kHdrCount = 4;         // [kHdrCount + e]: expert e's rows
inline constexpr unsigned kGemmWgN = 256;        // columns per experts_prompt_bf16 work-group
inline constexpr unsigned kCombineWg = 256;      // experts_prompt_combine's columns per work-group

// Header words: H_COUNT + experts + 1 (the shared expert's C), padded to 16.
inline constexpr unsigned hdr_words(unsigned experts) { return (kHdrCount + experts + 1 + 15) / 16 * 16; }
}  // namespace pf_moe

// the 16- and 32-row lists' MoE block reading each routed expert once for its rows (experts/step.cl, MOE_UNION):
// moe_variant's name with `_U` - experts_step_route, experts_step_union_plan, experts_step_gate_up_union and experts_step_down_union over (the plan's
// most items x their n-tile groups), experts_step_finish over (hidden / 16, M). The down's n-tiles a work-group (experts/step.cl's NTW),
// the pairs an item (UR), the plan's items at most (MAX_ITEMS) and its words (experts/step.cl's plan layout).
inline constexpr unsigned kMoeUnionTiles = 8, kMoeUnionPairs = 8;
inline constexpr unsigned moe_union_items(unsigned M, unsigned top_k) {
  return M * top_k + (M + kMoeUnionPairs - 1) / kMoeUnionPairs;
}
inline constexpr unsigned moe_union_plan_words(unsigned M, unsigned top_k) {
  return 1 + 2 * moe_union_items(M, top_k) + M * (top_k + 1);
}
inline constexpr unsigned kRouteLanes = 256;
inline constexpr unsigned kSlots = kFlashNext.top_k + 1;     // 10 routed + the shared expert (slot 10)

// experts_step_table_route's lanes: two experts a lane while that leaves top_k + 1 sub-groups of 16 for the threshold, else one
// (ROUTE_EPL 1: 256 experts top 8 run 256 lanes).
inline constexpr unsigned route_lanes(const ShapeSet& s) { return s.experts / 2 / 16 > s.top_k ? s.experts / 2 : s.experts; }
static_assert(route_lanes(kFlashNext) == kRouteLanes && route_lanes(kQwen4Moe) == 256 && router_n(kFlashNext) == 528);

// The slots (top_k + 1) and the expert width are the shape set's (Flash-Next's in the comments).
inline constexpr unsigned moe_table_gate_up_wg(const ShapeSet& sh = kFlashNext) { return 64 * sh.moe_up_ks; }   // 256
inline constexpr unsigned moe_table_down_wg(const ShapeSet& sh = kFlashNext) { return 16 * sh.slots() * sh.moe_dn_ks; }   // 352
inline constexpr unsigned moe_down_union_wg(const ShapeSet& sh = kFlashNext) { return 16 * sh.slots(); }   // 176: experts/rows_once.cl
inline constexpr unsigned moe_table_gate_up_groups(const ShapeSet& sh = kFlashNext) {   // 220
  return sh.slots() * (2 * sh.inter / 16 / 4);
}
static_assert(moe_table_down_wg() == 16 * kSlots * 2 && moe_table_gate_up_groups() == kSlots * (2 * 640 / 16 / 4));

namespace route {
// The route row experts_step_table_route writes and the MoE kernels read (experts/step_table.cl R_*), u32 words per (layer, row).
inline constexpr unsigned kWords = 32;
inline constexpr unsigned kIds = 0;         // 10 ids in RANK order (descending p, ties to the lower id): the
                                            // combine's order (grouped_mm's topk slot order)
inline constexpr unsigned kWeights = 16;    // fp32 bits of the bf16 renormalised weight, slot order
inline constexpr unsigned kSharedGate = 26; // fp32 bits of rne(sigmoid(rne(shared gate logit)))
inline constexpr unsigned kP10 = 27, kP11 = 28;   // diagnostics: p of rank 9 and of rank 10 (the first not taken)
}  // namespace route

// experts/load_check.cl: the expert tier's load check, one binary; WG 64.
inline std::string expert_check_variant() { return "experts_load_check"; }
inline constexpr uint32_t kExpertCheckWg = 64;

// The indexer scores in int4 x int4 on DPAS after the 128-point Hadamard (`_I4H`, QSA_I4H=1) in every decode, verify, draft
// and prefill binary. The bf16 form (no suffix) is built for the kernel test's and bench's reference only: `bf16` selects it.
// A block's slot in the indexer cache is the packed key alone - nibbles [64] then two fp32 scales: kI4KeySlot bytes (a
// set at 256 dims: 144, model::qwen4::idx_key_slot_bytes) - and a query row's packed heads sit in idx_q's fp32 row
// footprint (kI4RowBytes at Flash-Next's 4 heads: idx_heads x 512).
inline constexpr unsigned kI4KeySlot = kFlashNext.idx_dim / 2 + 8, kI4RowBytes = kFlashNext.idx_heads * kFlashNext.idx_dim * 4;

// `handoff` (_HO): the CPU route's layers - the route also writes the hand-off's host copies of x and the route
inline std::string route_variant(unsigned M, const ShapeSet& sh = kFlashNext, bool handoff = false) {
  return "experts_step_table_route" + m_(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_N" +
         std::to_string(router_n(sh)) + "_L" + std::to_string(route_lanes(sh)) + (handoff ? "_HO" : "");
}

// The shared expert's form: int4 layout-1 blocks (_SH4: the model's layers) or bf16 linear_step_bf16 tiles (_SHB: the MTP
// head's layer, model::qwen4::q4_mtp_desc - built at M = 1, direct only: the draft step).
// `table` (the expert tier): w is the layer's u64 table row (_TBL). `union_read`
// (experts/rows_once.cl: _U): each distinct expert read once for every row that chose it - the same entry points,
// arguments, grids and bits as the per-row binary at M rows.
// cpu (the table form): the host-RAM experts the CPU computes (experts/step_table.cl / experts/rows_once.cl CPU_ROUTE).
// Whether one card's one-row lists (the plain step, verify(0)) bind the union read too: a shape set's 2..4-row lists
// take gate||up on the DPAS (experts/rows_once.cl U_DPAS, not the scalar chain's sum order), so its one row does as well
// and a row's bits do not depend on the list (q4m: the plain step's MoE parted a row from the 2..8-row lists' about
// every 30 positions; under tp its 8-row lists' up to 0.09 cosine distance). Not Flash-Next: its host experts' CPU
// route (mqb/experts/host.h) is the scalar chain's bits, so on the DPAS a row would depend on which experts the
// CPU took (a timing split; one 4-row list's rows parted from the plain steps' 0.041 cosine distance under tp), and
// its one row is the per-row experts/step_table.cl.
inline constexpr bool moe_union_one_row(const ShapeSet& sh) { return sh.experts != 0 && !is_set(sh, kFlashNext); }

// Whether the 8- and 16-row lists' planned MoE (wide_moe_variant, tp_wide_moe_variant) is the rows form's scalar chain
// (experts/rows_once.cl PL_ROWS without PL_DPAS, its grids' y x kRowsMoeChunks) instead of the DPAS: the shape set whose
// one row and 2..4-row lists keep the scalar chain (Flash-Next, above), so a row's bits do not depend on the list (on
// the DPAS its tp 5..8-row lists' rows parted from the plain steps' up to 0.0169 cosine distance on code, an id moved
// in 64 steps).
inline constexpr bool wide_moe_scalar(const ShapeSet& sh) { return sh.experts != 0 && !moe_union_one_row(sh); }
inline std::string moe_table_variant(unsigned M, bool shared_bf16, bool table = false, bool union_read = false,
                               bool cpu = false, const ShapeSet& sh = kFlashNext) {
  return "experts_step_table" + m_(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden) + "_I" + std::to_string(sh.inter) + (shared_bf16 ? "_SHB" : "_SH4") +
         (table ? "_TBL" : "") + (union_read ? "_U" : "") + (cpu ? "_CPU" : "");
}

// a tensor-parallel card's decode binaries (model::q4_tp_card's shapes; src/kernels/CMakeLists.txt's
// tensor-parallel block, add_q4_shape_set_tp for a shape set): the MoE at the half width (320 at Flash-Next's) with the
// card's fp32 partial (MOE_TP_PART, DN_KS 1), the GDN at half the heads (Qwen3.8's card 8 / 24), QSA at half the q / kv
// heads (12 / 1), cards_step_sum at the hidden width (FOLD_G hidden / 128; S the local slices) after the send-folded out_proj /
// o_proj linear_step_int4. `sh` is the model's set.
inline constexpr unsigned tp_inter(const ShapeSet& sh = kFlashNext) { return sh.inter / 2; }
inline constexpr unsigned kTpInter = tp_inter();

// The decode and verify lists' MoE on a card (M 1..4): experts_step_table_down keeps each slot's partial on the card (MOE_TP_LOCAL,
// fp32 [slots][M][hidden]) and experts_step_table_finish_mail (bound from the per-row binary) crosses each card's combine through
// the mailbox (cards/mail.h), as the wide lists do - one binary for both cards (the rank is the mail kernel's argument).
// cpu (under tp, _TBL only): the card's host-RAM half experts computed on the CPU (experts/step_table.cl CPU_ROUTE).
// x3: an int3 layer's binary (_X3: EXP_BITS 3 with the rotated inputs, experts/rotate_int3.cl; no CPU route).
inline std::string tp_moe_mail_variant(bool table, unsigned M = 1, bool union_read = false, bool cpu = false,
                                       const ShapeSet& sh = kFlashNext, bool x3 = false) {
  return "experts_step_table_M" + std::to_string(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden) + "_I" + std::to_string(tp_inter(sh)) + "_SH4" + (table ? "_TBL" : "") + "_TP_L" +
         (union_read ? "_U" : "") + (cpu ? "_CPU" : "") + (x3 ? "_X3" : "");
}

// The W8A16 export's binary of an int4 name: every expert binary (experts/step_table.cl / experts/rows_once.cl, experts/prompt_int4.cl,
// experts/prompt_int8.cl) built with EXP_BITS 8 is the name + "_X8"; the dense linears' names carry their layout (4) already.
// Applied where an int8 model's lists are made and its kernels bound (desc.forms.int8()); a name that has it keeps it
// (the tp lists' names come _X8 already, and the capture's check passes them through again with the ones it adds).
inline std::string x8_variant(const std::string& n) {
  const bool expert = n.starts_with("experts_step_table_M") || n.starts_with("experts_prompt_int4_") || n.starts_with("experts_prompt_int8_gate_up_") ||
                      n.starts_with("experts_prompt_int8_down_");
  return expert && !n.ends_with("_X8") ? n + "_X8" : n;
}
inline std::vector<std::string> x8_variants(std::vector<std::string> v, bool int8) {
  if (int8)
    for (std::string& n : v) n = x8_variant(n);
  return v;
}

// The int3 routed experts' input rotations (experts/rotate_int3.cl): x before gate||up ("experts_rotate_int3_x_D2560", any rows), the SwiGLU
// rows before the down in place - one card's ("experts_rotate_int3_h_M1_I640") or a tp card's half with its block across the cut
// finished through the cards' rotation mailboxes ("experts_rotate_int3_h_M1_I320_TP").
// The wide and rows forms' int3 binaries are their names + "_X3" (experts/rows_once.cl EXP_BITS 3).
inline std::string rot_x_variant(const ShapeSet& sh = kFlashNext) { return "experts_rotate_int3_x_D" + std::to_string(sh.hidden); }
inline std::string rot_h_variant(unsigned M, bool tp, const ShapeSet& sh = kFlashNext) {
  return "experts_rotate_int3_h_M" + std::to_string(M) + "_I" + std::to_string(tp ? tp_inter(sh) : sh.inter) + (tp ? "_TP" : "");
}

// The int8 prompt pass's x rotation ending in the 64-k group quantiser, from the fin's fp32 x ("experts_rotate_int3_x_quant_D2560",
// experts/rotate_int3.cl ROT_Q64; mqb/prefill/fp32_operands.h)
inline std::string rot_x_quant_variant(const ShapeSet& sh = kFlashNext) {
  return "experts_rotate_int3_x_quant_D" + std::to_string(sh.hidden);
}
inline constexpr unsigned kRotBlock = 128;     // experts/rotate_int3.cl RB: one sub-group a block
inline constexpr unsigned kRotTpGroups = 3;    // ROT_TP: the card's two whole blocks and its half block a row

// The MoE link's landing chunks (tp_moe_layout; its data words are the M-row lists' mailbox).
inline constexpr unsigned tp_moe_fold_g(const ShapeSet& sh = kFlashNext) { return sh.hidden / 16; }
inline constexpr unsigned kTpMoeFoldG = tp_moe_fold_g();   // 160
inline constexpr unsigned tp_moe_gate_up_groups(const ShapeSet& sh = kFlashNext) {   // 110
  return sh.slots() * (2 * tp_inter(sh) / 16 / 4);
}
inline constexpr unsigned tp_moe_gate_up_wg() { return 64 * kFlashNext.moe_up_ks; }   // add_q4_shape_set_tp's UP_KS 4 at every set
inline constexpr unsigned tp_moe_down_wg(const ShapeSet& sh = kFlashNext) { return 16 * sh.slots() * 1; }   // 176: DN_KS 1
inline constexpr unsigned kPfSortWg = 256, kPfGatherWg = 64;

// hidden columns a combine work-group - experts_prompt_table_combine and experts_prompt_table_combine_tp 64 lanes x 8
inline constexpr unsigned kPfCombineCols = 512;

namespace pf_hdr {
// The sort's header (experts/prompt_table.cl H_*): [0] tiles used, [1] the shared expert's first row, [2] rows used, [3] C,
// [4 + e] expert e's rows, [4 + 512] C; padded to 16 words.
inline constexpr unsigned kTiles = 0, kSharedRow = 1, kRows = 2, kC = 3, kCount = 4;
inline constexpr unsigned words() { return (kCount + kFlashNext.experts + 1 + 15) / 16 * 16; }   // 528
}  // namespace pf_hdr

// The sort's lanes: two experts a lane (kPfSortWg at Flash-Next's 512).
inline std::string pf_moe_shape_variant(const ShapeSet& sh = kFlashNext) {   // "experts_prompt_table_E512_T10_D2560_I640_L256"
  return "experts_prompt_table_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" + std::to_string(sh.hidden) +
         "_I" + std::to_string(sh.inter) + "_L" + std::to_string(sh.experts / 2);
}

// experts_step_table_route at the router GEMM's pitch (linear::pf_route_slab_pitch: 768 at 528 rows, 512 at 272)
inline std::string pf_route_gemm_variant(const ShapeSet& sh = kFlashNext) {
  return route_variant(1, sh) + "_P" + std::to_string(linear::pf_route_slab_pitch(router_n(sh)));
}

// The batch walk's grouped GEMMs over dequantised blocks (the kernel tests' reference for experts_prompt_int4; no chunk binds them).
inline std::string pf_gemm_gu_variant(const ShapeSet& sh = kFlashNext) { return pf_moe_gemm_variant(sh.hidden, 2 * sh.inter, false, true); }
inline std::string pf_gemm_dn_variant(const ShapeSet& sh = kFlashNext) { return pf_moe_gemm_variant(sh.inter, sh.hidden, false, false); }

// the walk's gate||up, the shared expert's rows read from x itself (SH_X: "experts_prompt_int4_K2560_N1280_SILU[_TBL]_SHX")
inline std::string pf_moe_gu_variant(bool table, const ShapeSet& sh = kFlashNext) {
  return pf_moe_q4gemm_variant(sh.hidden, 2 * sh.inter, true, table) + "_SHX";
}

// the walk's gate||up with every row read from x through row_tok (A_IDX, no gather): built at hidden 2048 / 256 experts /
// inter 512, q4m's ("experts_prompt_int4_K2048_N1024_SILU[_TBL]_AIX": its work-group spans all of N) and at Flash-Next's
// ("experts_prompt_int4_K2560_N1280_SILU[_TBL]_AIX": 256 columns a work-group, WGN 8 - all of 1280 would take 40 sub-groups)
inline bool pf_moe_gu_aix(const ShapeSet& sh) {
  return (sh.experts == 256 && sh.hidden == 2048 && sh.inter == 512) ||
         (sh.experts == 512 && sh.hidden == 2560 && sh.inter == 640);
}
inline unsigned pf_moe_gu_aix_cols(const ShapeSet& sh) {
  return sh.experts == 256 ? pf_moe::kQ4AixWgN : pf_moe::kQ4WgN;
}
inline std::string pf_moe_gu_aix_variant(bool table, const ShapeSet& sh) {
  return pf_moe_q4gemm_variant(sh.hidden, 2 * sh.inter, true, table) + "_AIX";
}

// The int8 pass's experts on the int8 DPAS (experts/prompt_int8.cl, src/kernels/CMakeLists.txt): built at Qwen4-35B-A3B's and
// Flash-Next's widths, one card's and a tp card's half (`card` model::q4_tp_card's). Faster than the bf16 expert GEMMs
// at every chunk from 512 to 8192 rows.
struct ExpertDims {   // a card's part of an expert
  unsigned experts = 0, hidden = 0, inter = 0;
  bool operator==(const ExpertDims&) const = default;
};
inline ExpertDims expert_dims(const model::Qwen4ExpDesc& card) { return {card.experts, card.hidden, card.moe_inter}; }
inline constexpr ExpertDims kExperts4{256, 2048, 512}, kExperts4Half{256, 2048, 256}, kExpertsFlash{512, 2560, 640},
    kExpertsFlashHalf{512, 2560, 320};
inline bool pf_moe_i8_built(const ExpertDims& e) {
  return e == kExperts4 || e == kExperts4Half || e == kExpertsFlash || e == kExpertsFlashHalf;
}
inline bool pf_moe_i8(const model::Qwen4ExpDesc& card) { return card.pf_int8 && pf_moe_i8_built(expert_dims(card)); }

// One card's int8 experts keep the shared expert's h bf16 (experts_prompt_int8_gate_up's bf16_rows 1) and run its down on the bf16
// GEMM (experts_prompt_int4, W null: the shared items only), one launch more a MoE layer: its int8 h in the first layers
// moved two Qwen4-35B-A3B tool calls' first id past the f32 judge's bar (31.0 and 21.5 ulp; the int8 experts on
// layers 0-4 alone moved the logit margin of the f32 top id by +4.9 and +2.5), the bf16 shared h moved it back past
// main's l0-int8 (row 0's margin -6.33 / -2.56 against main's -5.24 / -1.68). A tp card's combine down past 1024 rows
// reads those rows bf16 already.
// A tp card at q4m's widths (its half expert 256 wide) keeps the shared expert's h bf16 and its down on the bf16 GEMM at
// every row count: past 1024 rows the combine down (tp_pf_moe_cmb) reads those rows, at fewer its own down launch
// (experts_prompt_int4, W null: the shared items only) before experts_prompt_table_combine_tp. With the shared expert in the int8 down
// below 1024 rows, a prefix cache restore's 48-row walk from the grid point at 5952 rounded H apart from the same rows
// inside the 1904-row chunk (Qwen4-35B-A3B tp l0-int8, 6000 ids).
inline bool pf_moe_i8_shared_bf16(const ExpertDims& e) { return pf_moe_i8_built(e) && e != kExpertsFlashHalf; }

// "experts_prompt_int8_gate_up_K2048_N1024[_TBL]": experts_prompt_int8_quant + experts_prompt_int8_gate_up; up to 20 sub-groups of 32 columns a work-group;
// Flash-Next's 256 (one card) and 128 (a tp card) columns, each 32 columns two sub-groups of 32 rows (WGR 2)
// x3: an int3 layer's (_X3: experts/prompt_int8.cl EXP_BITS 3 - the gate||up with the rotated rows' int8 and experts_prompt_int8_hquant)
inline std::string pf_moe_i8_gu_variant(const ExpertDims& card, bool table, bool x3 = false) {
  return "experts_prompt_int8_gate_up_K" + std::to_string(card.hidden) + "_N" + std::to_string(2 * card.inter) + (table ? "_TBL" : "") +
         (x3 ? "_X3" : "");
}
inline unsigned pf_moe_i8_gu_cols(unsigned experts, unsigned ng) {
  if (experts == 512) return ng % 256 == 0 ? 256 : 128;   // Flash-Next (src/kernels/CMakeLists.txt)
  return ng == 1024 ? 32 * 16 : ng;   // N 1024: half the columns
}

// "experts_prompt_int8_down_K512_N2048[_TBL]": experts_prompt_int8_down
inline std::string pf_moe_i8_dn_variant(const ExpertDims& card, bool table, bool x3 = false) {
  return "experts_prompt_int8_down_K" + std::to_string(card.inter) + "_N" + std::to_string(card.hidden) + (table ? "_TBL" : "") +
         (x3 ? "_X3" : "");
}

// experts_prompt_int8_down pairs two of the sort's work items a work-group (experts/prompt_int8.cl's WGM 2, WGN 1, NB 4: 64 columns a
// work-group, each item's rows two sub-groups of 32): the pair's weight tiles cross L2 once, so half the weight
// traffic a row. The items buffer and the scan's ibound are padded to a multiple of kPfMoeI8Wgm.
inline constexpr unsigned kPfMoeI8Wgm = 2;
inline constexpr unsigned kPfMoeI8DnCols = 64;
inline constexpr unsigned kPfMoeI8QuantRows = 4;   // experts_prompt_int8_quant's tokens a work-group
// A binary of the build with experts_prompt_int8_quant for bf16 rows `K` wide; empty: none has one.
inline const std::string& int8_quantiser(unsigned K) {
  static std::mutex guard;
  static std::map<unsigned, std::string> of;
  const std::scoped_lock hold(guard);
  const auto [it, fresh] = of.try_emplace(K);
  if (!fresh) return it->second;
  for (const unsigned N : {512u, 640u, 1024u, 1280u}) {
    const std::string name = "experts_prompt_int8_gate_up_K" + std::to_string(K) + "_N" + std::to_string(N);
    if (!std::filesystem::exists(path(name))) continue;
    it->second = name;
    break;
  }
  return it->second;
}

// The int8 walk's binaries (desc.pf_int8) for `card`'s four int4 dense linears (one card's descriptor, or a tp
// card's: model::q4_tp_card) - the rotating quantiser at each K, the requant (_PAD where K is not whole 1024 blocks),
// linear_prompt_int8 and its bf16-output form, each also in 128-row work-groups (linear::pf_gemm_i8_wg_m); and the experts' pf_moe_i8
// binaries where they are built.
// `sh`: the model's shape set (a tp card's widths are no set's: its parent's names the prep's _MR tag).
// A MoE set's walk also binds the forms that make its operands from fp32 (mqb/prefill/fp32_operands.h, each on by
// its switch): the fin storing x's fp32 rows (_F32) and the experts' 64-column groups (_F32_Q64) at every chunk width
// and form, the mixer's quantiser from them, the GDN head's, the attention gate's and the experts' SwiGLU's, and an
// int3 layer's rotations.
inline std::string tp_pf_rot_h_quant_variant(const ShapeSet& sh);   // below, with the tp card's
inline constexpr unsigned kTpPfGuWgN = 128;   // experts_prompt_int4_K2560_N640_SILU's columns a work-group (WGN 4)

// x3: an int3 layer's ("..._SHX_X3": the routed items' int3 tiles over the rotated rows)
inline std::string tp_pf_moe_gu_variant(bool table, const ShapeSet& sh = kFlashNext, bool x3 = false) {   // "experts_prompt_int4_K2560_N640_SILU[_TBL]_SHX"
  return pf_moe_q4gemm_variant(sh.hidden, 2 * tp_inter(sh), true, table) + "_SHX" + (x3 ? "_X3" : "");
}

// the card's gate||up with every row read from x through row_tok (A_IDX, no gather): built at q4m's widths, all of the
// card's 512 columns a work-group ("experts_prompt_int4_K2048_N512_SILU[_TBL]_AIX"); Flash-Next's card keeps the gather
inline bool tp_pf_moe_gu_aix(const ShapeSet& sh) { return sh.experts == 256 && sh.hidden == 2048 && sh.inter == 512; }
inline unsigned tp_pf_moe_gu_aix_cols(const ShapeSet& sh) { return 2 * tp_inter(sh); }
inline std::string tp_pf_moe_gu_aix_variant(bool table, const ShapeSet& sh) {
  return pf_moe_q4gemm_variant(sh.hidden, 2 * tp_inter(sh), true, table) + "_AIX";
}
inline std::string tp_pf_moe_dn_variant(bool table, const ShapeSet& sh = kFlashNext, bool x3 = false) {   // "experts_prompt_int4_K320_N2560[_TBL]"
  return pf_moe_q4gemm_variant(tp_inter(sh), sh.hidden, false, table) + (x3 ? "_X3" : "");
}

// an int3 layer's prompt rotation of the SwiGLU rows on a tp card ("experts_rotate_int3_h_I320_TP_P", experts/rotate_int3.cl ROT_ROWS 1)
inline std::string tp_pf_rot_h_variant(const ShapeSet& sh = kFlashNext) {
  return "experts_rotate_int3_h_I" + std::to_string(tp_inter(sh)) + "_TP_P";
}

// the same rotation ending in the 64-column group quantiser, from gate||up's fp32 h ("experts_rotate_int3_h_quant_I320_TP_P",
// ROT_Q64; mqb/prefill/fp32_operands.h)
inline std::string tp_pf_rot_h_quant_variant(const ShapeSet& sh = kFlashNext) {
  return "experts_rotate_int3_h_quant_I" + std::to_string(tp_inter(sh)) + "_TP_P";
}
inline std::string tp_pf_combine_variant(const ShapeSet& sh = kFlashNext) {   // "experts_prompt_table_combine_tp_E512_T10_D2560"
  return "experts_prompt_table_combine_tp_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden);
}

// The card's down over the routed rows only, then the shared expert's down with experts_prompt_table_combine_tp as its epilogue
// (experts_prompt_int4 COMBINE_TP: the shared rows never written nor read back; the same sums, bitwise) in place of the
// down over every row + experts_prompt_table_combine_tp - at q4m's widths ("experts_prompt_int4_K256_N2048_CMB") past 1024 rows.
// Slower below 1024 rows (a grid of C / 64 items) and at Flash-Next's widths (ten slots a row).
inline bool tp_pf_moe_cmb(const ShapeSet& sh, uint32_t C) { return tp_pf_moe_gu_aix(sh) && C > 1024; }
inline std::string tp_pf_moe_cmb_variant(const ShapeSet& sh) { return tp_pf_moe_dn_variant(false, sh) + "_CMB"; }

// The MoE at 16 (or 5..8) rows: the union read with its schedule written once a layer (experts/rows_once.cl UNION_PLAN:
// experts_step_table_plan, gate||up, the down over its sets into fp32 [M][11][2560] partials, experts_step_table_finish); _CPU with the CPU
// route. Its gate||up the DPAS, or where wide_moe_scalar the rows form's scalar chain (PL_ROWS: grids' y x
// kRowsMoeChunks).
inline std::string wide_moe_variant(unsigned M, bool table, bool cpu = false, const ShapeSet& sh = kFlashNext) {
  return moe_table_variant(M, false, table, true, false, sh) + "_PL" + (cpu ? "_CPU" : "");
}

// The list over several requests' 4-row verifies: the same schedule, each pair's gate||up the 4-row _U's scalar chain
// (experts/rows_once.cl PL_ROWS), so each row is its own verify's bitwise.
// Each set's pairs in chunks (experts/rows_once.cl PL_UNITS): its gate||up and down grids' y x kRowsMoeChunks.
inline std::string rows_moe_variant(unsigned M, bool table, const ShapeSet& sh = kFlashNext) {
  return moe_table_variant(M, false, table, true, false, sh) + "_PLR";
}
inline constexpr unsigned kRowsMoeChunks = 4;
inline std::string wide_moe_tail_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return wide_moe_variant(M, false, false, sh) + "_HCT";
}
inline constexpr unsigned kWideMoeFinishWg = 256;

// experts_step_table_plan's work-group: a routed pair a work-item (experts/rows_once.cl WG_PLAN), so 512 past 255 pairs (a 32-row list)
// and 1024 past 511 (a 64-row list)
inline constexpr unsigned wide_moe_plan_wg(unsigned M = kWideRows, unsigned top_k = kFlashNext.top_k) {
  return M * top_k < 256 ? 256 : M * top_k < 512 ? 512 : 1024;
}
inline constexpr unsigned wide_moe_plan_words(unsigned M = kWideRows, unsigned top_k = kFlashNext.top_k) {
  return 1 + 4 * (M * top_k + 1) + M * (top_k + 1);
}

// The 16-row list under tp (src/kernels/CMakeLists.txt's tp 16-row block): a card's binaries at its shapes beyond the
// one-card 16-row list's replicated ones. The MoE: the union read with its schedule at the half width (experts_step_table_plan,
// gate||up, the down into the card's fp32 partials [16][11][2560]), the card's own combine (experts_step_table_finish_part: the
// routed sum and the shared partial [16][2][2560]), the two cards' summed by cards_step_send + cards_step_sum over them as one
// [16][2 x 2560] row block (kTpWideMoeFoldG chunks a row), then experts_step_table_finish_sum into y.
// cpu (_TBL only): the card's host-RAM half experts computed on the CPU.
// The 8-row lists under tp (the DFlash drafter's up to 7 drafts; the tp 8-row block) are the same form at M = 5..8
// rows, over the same 16-row landings (TP_MROWS 16: lists of fewer rows advance the counters of the rows they skip).
// Its gate||up as wide_moe_variant's (wide_moe_scalar: the rows form's scalar chain).
inline std::string tp_wide_moe_variant(unsigned M, bool table, bool cpu = false, const ShapeSet& sh = kFlashNext) {
  return "experts_step_table_M" + std::to_string(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden) + "_I" + std::to_string(tp_inter(sh)) + "_SH4" + std::string(table ? "_TBL" : "") +
         "_U_PL" + (cpu ? "_CPU" : "");
}

// the tp card's list over several requests in one 32-row list: the rows form (experts/rows_once.cl PL_ROWS PL_DPAS) with the
// tp finish, grids' y x kRowsMoeChunks
inline std::string tp_rows_moe_variant(unsigned M, bool table, const ShapeSet& sh = kFlashNext) {
  return tp_wide_moe_variant(M, table, false, sh) + "R";
}

// experts_step_table_finish_mail with the next combine and norm (HC_TAIL): (route, part, peer_box, box, state, spin_limit, rank,
// ctrl, H, inj, norm_w, xn), grid (1, M), WG residual::kHcTailWg
inline std::string tp_wide_moe_tail_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return tp_wide_moe_variant(M, false, false, sh) + "_HCT";
}

// the [16][2 x hidden] row block's fold groups (128 columns each): 40 at Flash-Next's hidden 2560
inline constexpr unsigned tp_wide_moe_fold_g(const ShapeSet& sh = kFlashNext) { return 2 * sh.hidden / 128; }
inline constexpr unsigned kTpWideMoeFoldG = tp_wide_moe_fold_g();

// The experts' format as the rows' number (experts/step_fp4.cl / experts/prompt_int4.cl WFMT).
inline constexpr unsigned fp_format(common::ExpertFpFormat format) { return format == common::ExpertFpFormat::Nvfp4 ? 1 : 2; }
inline std::string fp4_route() { return name("route"); }

// The selection the engine binds: only the candidates ranked (ROUTE_CAND), bitwise fp4_route()'s experts_step_fp4_route.
inline std::string fp4_route_select() { return name("route_select"); }

// The fused fp4_route's K split (ROUTE_KS): its work-group is 128 x kFp4RouteSplit.
inline constexpr unsigned kFp4RouteSplit = 8;
inline std::string fp4(unsigned m, common::ExpertFpFormat format) { return name("moe", {m, fp_format(format)}); }

// Their rows are bf16 (each sum rounded once), what the prompt pass's SwiGLU and combine read.
inline std::string prompt_fp4_gemm(common::ExpertFpFormat format, bool gate_up) {
  return name("prefill_expert", {fp_format(format), gate_up});
}

// Two cards' linear::int8_rows prompt pass: the NVFP4 gate||up on the s4 g64 copy (experts/prompt_int8_shared.cl INK_S4, n its columns: a whole
// expert's 2,304, `tp`'s 1,152), with that binary's linear::int8_rows row quantiser and gather; the copy from linear_prompt_int8_rot256_K2304's
// linear_prompt_int8_rot256_weight_int4.
inline std::string prompt_shared_s4(unsigned n) { return name("prefill_expert_s4", {n}); }
inline constexpr unsigned kPromptSharedS4WgN = 64;    // its columns a work-group (NB 2 x 16 x WGN 2)
inline constexpr unsigned kPromptSharedS4Step = 256;  // the s4 copy's k a step (its S4_GK)

// The expert GEMM's work item (the sort's MI) and work-group: 4 x 4 sub-groups, 64 rows by 32 columns each.
inline constexpr unsigned kPromptFp4Rows = 256, kPromptFp4Group = 256;
inline constexpr std::string_view kPromptSort = variant(kVariants, "prefill_sort");
inline constexpr std::string_view kPromptFp4 = variant(kVariants, "prefill_moe");

// A row of experts/step_fp4.cl's fp4_route: u32 words.
inline constexpr unsigned kFp4RouteWords = 32;

// A row step's experts' union with its finish over each row's request (several requests' rows, M 2..16); its attention
// is attention::step_window_rows below.
inline std::string fp4_rows(unsigned m, common::ExpertFpFormat format) { return name("moe_rows", {m, fp_format(format)}); }
inline constexpr unsigned kTpFp4Inter = InklingDesc::inter / 2;
inline std::string tp_fp4(unsigned m, common::ExpertFpFormat format) { return name("tp_moe", {m, fp_format(format)}); }
inline std::string tp_prompt_fp4_gemm(common::ExpertFpFormat format, bool gate_up) {
  return name("tp_prefill_expert", {fp_format(format), gate_up});
}
inline constexpr std::string_view kTpPromptFp4 = variant(kVariants, "tp_prefill_moe");

// `tp`'s linear::int8_rows gate||up: the s4 copy against the rows read in place (linear_prompt_int8_rot256_quant_g64's linear::int8_rows a 64-k group), the
// softcapped SwiGLU in its epilogue; grid (1,152 / its columns a work-group, 4 x the sort's items).
inline constexpr std::string_view kTpPromptGateUpS4 = variant(kVariants, "tp_prefill_expert_i8");
inline constexpr unsigned kTpPromptGateUpS4WgN = 288;
inline constexpr unsigned kTpPromptGateUpS4Wgr = 2;   // two sub-groups of 32 rows each 32 columns (WGR)
inline constexpr unsigned kTpSwigluGroup = 48;

}  // namespace kernels::experts
