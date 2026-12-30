#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/variants.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (residual/) and the shapes their launches take.
namespace kernels::residual {

// The between-GEMV kernels (src/kernels/residual/step.cl). Only `residual_step_fold_norm` varies
// in shape: `residual_step_silu_mul` and `residual_step_gated_head` have the model's dimensions
// (17408 / gate||up S=4, 48x128 / qkv||z S=1) baked into the source, so `M` is
// their whole variant space.
inline std::string prep_res_norm_variant(unsigned M, unsigned K, unsigned S_PREV) {
  return "residual_step_fold_norm_M" + std::to_string(M) + "_K" + std::to_string(K) + "_SP" +
         std::to_string(S_PREV);
}

// **The two-stage split of `residual_step_fold_norm`**. The runtime
// binds this pair at every one of the 129 sites; `prep_res_norm_variant` above
// still names the single-work-group kernel, which stays compiled and stays run
// by tests/kernels/prep_test.cc as the pair's reference.
//
// `G` is stage A's work-group count and therefore the number of fp32 partial
// sums-of-squares it writes; stage B's `G` is how many it folds, and the two
// MUST be the same number - the grid `model::q38::DecodeBuffers::kNormGroups`
// launches, and the size `norm_sumsq` is allocated at. It is in both names for
// that reason: pairing mismatched grids names a binary that does not exist and
// throws at capture rather than reducing the wrong number of slices.
//
// `W` is stage B's own work-group count. W = G spreads the rescale pass over
// the same grid the fold uses; W = 1 is the plan's literal single-work-group
// finish and is compiled as the measurement control (src/kernels/CMakeLists.txt).
inline std::string prep_res_fold_variant(unsigned M, unsigned K, unsigned S_PREV, unsigned G) {
  return "residual_step_fold_M" + std::to_string(M) + "_K" + std::to_string(K) + "_SP" +
         std::to_string(S_PREV) + "_G" + std::to_string(G);
}
inline std::string prep_norm_finish_variant(unsigned M, unsigned K, unsigned G, unsigned W) {
  return "residual_step_norm_M" + std::to_string(M) + "_K" + std::to_string(K) + "_G" +
         std::to_string(G) + "_W" + std::to_string(W);
}

// the MLP intermediate size is baked into residual_step_silu_mul (residual/step.cl's
// SILU_N). Qwen3.8's 17408 carries no suffix; any other
// width is a separate binary named `_I<intermediate>` (model::ModelDesc::
// intermediate_suffix() - the same rule), built with -DINTERMEDIATE=<I>.
inline std::string intermediate_suffix(unsigned I) {
  return I == 17408 ? std::string() : "_I" + std::to_string(I);
}
inline std::string prep_silu_mul_variant(unsigned M, unsigned I) {
  return "residual_step_silu_mul_M" + std::to_string(M) + intermediate_suffix(I);
}

// the kernels below that bake a MODEL shape their other parameters do
// not name take it as trailing arguments - hidden for embedding_step, the GDN heads
// for residual_step_gated_head / delta_step*, the FA heads for the attention kernels - and
// append kernels/shape_suffix.h's suffix: empty at Qwen3.8's shapes, so no
// existing binary is renamed. The defaults are those
// reference shapes, for the kernel tests that bind Qwen3.8's binaries; the
// runtime always passes the model descriptor's.
inline std::string prep_gated_head_variant(unsigned M, unsigned gdn_k = kRefGdnKHeads,
                                           unsigned gdn_v = kRefGdnVHeads) {
  return "residual_step_gated_head_M" + std::to_string(M) + gdn_suffix(gdn_k, gdn_v);
}

// the MTP lists' variants (src/kernels/CMakeLists.txt, B70_MTP).
// `_Z`: residual_step_fold with ZERO_RESID (the residual starts at the fold's partials);
// `_X<stride>`: residual_step_norm writing rows at that pitch; `_S1`: the kernel's baked
// split-K of its producer is 1 (the MTP head's bf16 linears write [M][N] directly).
inline std::string prep_res_fold_zero_variant(unsigned M, unsigned K, unsigned G) {
  return prep_res_fold_variant(M, K, 1, G) + "_Z";
}
inline std::string prep_norm_finish_strided_variant(unsigned M, unsigned K, unsigned G,
                                                    unsigned W, unsigned X) {
  return prep_norm_finish_variant(M, K, G, W) + "_X" + std::to_string(X);
}

// `_P2` (PRE_FC_PAIR) - the head's two pre-fc norms, one fold over both sources (grid 2G) and one finish
// writing both halves of the [M][2K] row (grid 2W).
inline std::string prep_res_fold_pair_variant(unsigned M, unsigned K, unsigned G) {
  return prep_res_fold_variant(M, K, 0, G) + "_P2";
}
inline std::string prep_norm_finish_pair_variant(unsigned M, unsigned K, unsigned G, unsigned W) {
  return prep_norm_finish_strided_variant(M, K, G, W, 2 * K) + "_P2";
}

// The MTP head's bf16 gate||up (SILU_S = 1), at the head's own intermediate (17408 on
// Qwen3.8).
inline std::string prep_silu_mul_s1_variant(unsigned M, unsigned I) {
  return prep_silu_mul_variant(M, I) + "_S1";
}

// the SiLU a decode list binds after gate||up, by the slices gate||up wrote - linear_step_int4's S (SILU_S baked,
// the plain build) or 1 (linear_rows's 2x8 work-group, the _S1 build; built at M 2..8 for I 17408).
inline std::string gemm_sm_silu_variant(unsigned M, unsigned I, unsigned gate_up_s, unsigned gemv_s) {
  return gate_up_s == gemv_s ? prep_silu_mul_variant(M, I) : prep_silu_mul_s1_variant(M, I);
}
inline std::string pf_res_fold_variant(unsigned K, unsigned SP, unsigned G) {
  return "residual_prompt_fold_K" + std::to_string(K) + "_SP" + std::to_string(SP) + "_G" +
         std::to_string(G);
}

// residual/prompt_fused.cl, residual_prompt_fold + residual_prompt_norm (NORM_G = NORM_WGS = G) in one launch.
inline std::string pf_res_norm_variant(unsigned K, unsigned SP, unsigned G) {
  return "residual_prompt_fold_norm_K" + std::to_string(K) + "_SP" + std::to_string(SP) + "_G" + std::to_string(G);
}

// The same with the int8 prompt pass's rotation and quantisation of x inside (NORM_QUANT, entry residual_prompt_fold_norm_quant).
inline std::string pf_res_norm_quant_variant(unsigned K, unsigned SP, unsigned G) {
  return "residual_prompt_fold_norm_quant_K" + std::to_string(K) + "_SP" + std::to_string(SP) + "_G" + std::to_string(G);
}

// residual_prompt_norm over a fold's G group sums, ending in the same rotation and quantisation (entry residual_prompt_norm_quant).
inline std::string pf_norm_finish_quant_variant(unsigned K, unsigned G) {
  return "residual_prompt_norm_quant_K" + std::to_string(K) + "_G" + std::to_string(G);
}
inline std::string pf_norm_finish_variant(unsigned K, unsigned G, unsigned W) {
  return "residual_prompt_norm_K" + std::to_string(K) + "_G" + std::to_string(G) + "_W" +
         std::to_string(W);
}

// SILU_N is baked (residual/prompt.cl); `_I<intermediate>` for any width but
// Qwen3.8's 17408, exactly as prep_silu_mul_variant.
inline std::string pf_silu_mul_variant(unsigned I) {
  return std::string("residual_prompt_silu_mul") + (I == 17408 ? "" : "_I" + std::to_string(I));
}

// the MTP head's prefill KV fill (src/kernels/prefill/CMakeLists.txt).
inline std::string pf_res_fold_zero_variant(unsigned K, unsigned G) {
  return pf_res_fold_variant(K, 1, G) + "_Z";
}
inline std::string pf_norm_finish_strided_variant(unsigned K, unsigned G, unsigned W, unsigned X) {
  return pf_norm_finish_variant(K, G, W) + "_X" + std::to_string(X);
}

// residual/prompt_fused.cl: the head's input norm in one launch (ZERO_RESID), and the embedding gather with both
// pre-fc norms in one (MTP_FRONT, entry residual_prompt_fused_front).
inline std::string pf_res_norm_zero_variant(unsigned K, unsigned G) { return pf_res_norm_variant(K, 1, G) + "_Z"; }
inline std::string pf_mtp_front_variant(unsigned K, unsigned G) {
  return "residual_prompt_fused_front_K" + std::to_string(K) + "_G" + std::to_string(G);
}

// kPfHcWg: residual_hyper_combine_norm's work-group at M >= 2048 (residual/hyper.cl HC_SG: two sub-groups a (stream, row))
inline constexpr unsigned kPfHcWg = 32;
inline constexpr unsigned kHcWg = 256, kUpMixWg = 64, kPrepWg = 128;

// The HC down||inject rows (the low rank + the 4 inject rows, padded to 16-column tiles): 336 at Flash-Next's, 272 at
// q4m's 256, 656 at q4d's 640.
inline constexpr unsigned hc_down_rows(const ShapeSet& s) { return (s.hc_low + s.hc + 15) / 16 * 16; }

// UP_KSL: the one-row up-mix's sub-groups over the low rank's 32-k groups - 5 of Flash-Next's 10, 4 of q4m's 8
inline constexpr unsigned up_mix_ksl(const ShapeSet& s) { return s.hc_low / 32 % 5 == 0 ? 5 : 4; }

// up_mix_kr: the verify rows a work-group of the up-mix at M (_KR<kr>_A: every k-group its own sub-groups, the rows'
// chains side by side, the activations residual_hyper_down_i8 _A wrote; grid (hidden / 16, M / kr)), 0: one work-group of
// kUpMixWg a row. Bitwise at every split. The 2..4-row lists take a work-group a row; at 16 rows sixteen a
// work-group (grid (hidden / 16, 1)) with the down's eight (hc_down_i8_mr).
// At 32 and 64 rows (a tp card's list over eight and sixteen requests) the 16-row form two and four times (grid
// (hidden / 16, M / 16)): each row bitwise its 16-row list's.
inline constexpr unsigned up_mix_kr(unsigned M) {
  return M >= 5 && M <= 8 ? 8 : M == 16 || M == 32 || M == 64 ? 16 : 0;
}

// The _KR forms' sub-groups over the low rank's 32-k groups: one a group up to 16 groups (a work-group of 1024, the
// card's largest), else one every two groups - q4d's 20 groups in 10 sub-groups (a work-group of 640; 20 would be
// 1280). Each row's chain is summed in group order whatever the split, so the bits are the one-row form's.
inline constexpr unsigned up_mix_kr_ksl(const ShapeSet& s) {
  return s.hc_low / 32 <= 16 ? s.hc_low / 32 : s.hc_low / 64;
}
inline constexpr unsigned up_mix_wg(unsigned M, const ShapeSet& s) {
  return M == 1 ? kUpMixWg * up_mix_ksl(s) : up_mix_kr(M) ? kUpMixWg * up_mix_kr_ksl(s) : kUpMixWg;
}
inline constexpr unsigned up_mix_groups(unsigned M) { return up_mix_kr(M) ? (M + up_mix_kr(M) - 1) / up_mix_kr(M) : M; }
inline constexpr unsigned up_mix_wg(unsigned M) { return up_mix_wg(M, kFlashNext); }
static_assert(hc_down_rows(kFlashNext) == 336 && hc_down_rows(kQwen4Moe) == 272 && up_mix_wg(1) == kUpMixWg * 5 &&
              up_mix_wg(1, kQwen4Moe) == kUpMixWg * 4);
static_assert(hc_down_rows(kQwen4Dense) == 656 && up_mix_wg(1, kQwen4Dense) == kUpMixWg * 5 &&
              up_mix_wg(16, kFlashNext) == kUpMixWg * 10 && up_mix_wg(16, kQwen4Moe) == kUpMixWg * 8 &&
              up_mix_wg(16, kQwen4Dense) == kUpMixWg * 10);

// What a residual_hyper_combine_norm folds into H before the norm (the pending H = H0 + y (x) inj of
// the block before, vLLM's fusion).
//   Embed   layer 0: H = the embedding row repeated into the 4 streams (nothing pending)
//   Slices  the mixer's GEMV split-K slices: y = rne(sum_s slices[s]) (S 4 int4, S 1 bf16)
//   Y       the MoE block's bf16 output
//   None    nothing pending (H materialised: after the PLE block, or the hand-off's landing)
//   Halves  a tensor-parallel MoE block's two bf16 partials: y = rne(sum_s f32(slices[s])) (S 2)
enum class HcSrc { Embed, Slices, Y, None, Halves };

// "residual_hyper_combine_norm_M1_E" | "_S4" | "_S1" | "_Y" | "_X" | "_B2", + "_NN" without the norm (combine only).
// `t0`: the decode rows' form before the two-barrier sum (residual/hyper.cl HC_TREE 0), "_T0" (--bench-hc-norm-tree's).
inline std::string hc_combine_norm_variant(unsigned M, HcSrc src, unsigned S, bool norm, const ShapeSet& sh = kFlashNext,
                                           bool t0 = false) {
  std::string v = "residual_hyper_combine_norm" + m_(M);
  switch (src) {
    case HcSrc::Embed: v += "_E"; break;
    case HcSrc::Slices: v += "_S" + std::to_string(S); break;
    case HcSrc::Y: v += "_Y"; break;
    case HcSrc::None: v += "_X"; break;
    case HcSrc::Halves: v += "_B" + std::to_string(S); break;
  }
  return (norm ? v : v + "_NN") + (t0 ? "_T0" : "") + hc_tag(sh);
}

// "residual_hyper_up_mix_M1_I_Q8_B" (a gated residual: 320 + 4 inject rows) | "residual_hyper_up_mix_M1_Q8_B" (the final mixer) over the
// int8 up tiles (`hc8` false: "_B" over bf16 tiles, qwen4exp_kernels_test's comparison form). _B
// the weights by sub-group block reads, one work-group a row at every M. Grid (hidden / 16, M).
// At up_mix_kr(M) rows a work-group "_Q8_B_KR8_A" (the int8 form; work-group up_mix_wg, grid (hidden / 16,
// up_mix_groups(M))). `act1`: the one-row form reading the down's activations, "_Q8_B_A" (up_mix_act).
inline std::string hc_up_mix_variant(unsigned M, bool inject, bool hc8 = true, const ShapeSet& sh = kFlashNext,
                                     bool act1 = false) {
  return "residual_hyper_up_mix" + m_(M) + (inject ? "_I" : "") + (hc8 ? "_Q8_B" : "_B") +
         (hc8 && up_mix_kr(M) ? "_KR" + std::to_string(up_mix_kr(M)) + "_A" : hc8 && act1 ? "_A" : "") + hc_tag(sh);
}

// Whether the lists' down writes the up-mix's activations (_A) at M: at up_mix_kr's rows, and at one row on Flash-Next's
// gated residuals (bitwise the raw-sum pair; it takes the up-mix's 320 SiLUs out of its 160 work-groups). The other
// shape sets and the final mixer keep the raw sums at one row.
inline bool up_mix_act(unsigned M, bool inject, const ShapeSet& sh) {
  return up_mix_kr(M) || (M == 1 && inject && hc_tag(sh).empty());
}

// the int8 down||inject GEMV in linear_step_bf16's place (its arguments, grid N / 16): "residual_hyper_down_i8_M1_N336_KS32".
// KS: the sub-groups splitting a tile's K (DN_KS; its slice and merge order is
// judged). `act` (_A; the lists' at up_mix_kr's rows): it writes the up-mix's activations (the 320 SiLUs and
// the 4 inject values) in place of the raw sums, sub-group m row m's. The kernel bakes K = 4 x hidden: a shape set's
// carries its _D<hidden>.
inline constexpr unsigned kHcDownI8Ks = 32;
inline constexpr unsigned hc_down_i8_wg() { return 16 * kHcDownI8Ks; }

// `mr` (_R<mr>, 0: none): a work-group mr of the M rows, grid (N / 16, M / mr) - bitwise the one-group build.
// hc_down_i8_mr: the lists' split at M. The one-group build is N / 16 = 16..21 work-groups each looping over every
// row. Two rows a work-group at 4 and 6 rows, four at 8, eight at 16 (the down sums on the DPAS); 5 and 7 rows and
// the other M take the one-group build, faster there.
// At 32 and 64 rows the same eight a work-group (four and eight of them).
inline constexpr unsigned hc_down_i8_mr(unsigned M) {
  return M == 4 || M == 6 ? 2 : M == 8 ? 4 : M == 16 || M == 32 || M == 64 ? 8 : 0;
}

// Every build with at most 8 rows a work-group sums on the bf16 DPAS (residual/hyper.cl DN_DPAS), at every row count, so a
// row's bits do not depend on the list. `sc`: the scalar chain's _SC build (qwen4exp_kernels_test --bench-hc-dpas).
inline std::string hc_down_i8_variant(unsigned M, bool inject, bool act = false, const ShapeSet& sh = kFlashNext,
                                      unsigned mr = 0, bool sc = false) {
  return "residual_hyper_down_i8" + m_(M) + "_N" + std::to_string(inject ? hc_down_rows(sh) : sh.hc_low) + "_KS" +
         std::to_string(kHcDownI8Ks) + (act ? "_A" : "") + (mr ? "_R" + std::to_string(mr) : "") + (sc ? "_SC" : "") +
         hc_tag(sh);
}

// the GDN gated head at the set's gate: residual/step.cl's sigmoid build (_SIG), or Qwen3.8's silu one (+ _GK<k>V<v>
// off 16 / 48)
inline std::string gated_head_shape_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return prep_gated_head_variant(M, sh.gdn_k_heads, sh.gdn_v_heads) + (sh.gate_silu ? "" : "_SIG");
}
inline std::string tp_gated_head_shape_variant(unsigned M = 1, bool silu = false, const ShapeSet& sh = kFlashNext) {
  return prep_gated_head_variant(M, sh.gdn_k_heads / 2, sh.gdn_v_heads / 2) + (silu ? "" : "_SIG");
}
inline std::string hc_down_variant(bool inject, const ShapeSet& sh = kFlashNext) {
  return hc_down_i8_variant(1, inject, up_mix_act(1, inject, sh), sh);
}

// Every binary an M = 1 decode list binds, for a head form and
// the PLE scale form. Two-card lists add nothing new (the materialising _Y_NN is in every list: the PLE
// layer's prologue). Capture checks each exists before appending a command;
// tests/kernels/qwen4exp_variant_names_test.cc holds the union to the CMake block's list.
// The split-K slices a mixer GEMV leaves for the combine to sum: the int4 dense form's 8, the bf16 form's 1 (the MTP
// head's layer).
inline constexpr unsigned kHcSlicesInt4 = 8, kHcSlicesBf16 = 1;

// A dense model's MLP binaries - Qwen3.8-27B's dense MLP (linear/step_int4.cl gate||up and down, int4 layout 0, at the
// descriptor's split-K cells; residual/step.cl's residual_step_silu_mul) at the set's width. residual_step_silu_mul's plain name sums Qwen3.8's 8
// slices; a gate||up written as one slice (S 1, or linear_rows's 2x8 work-group) binds the _S1 build.
inline std::string dense_silu_variant(unsigned M, unsigned I, unsigned slices) {
  return slices == 8 ? prep_silu_mul_variant(M, I) : prep_silu_mul_s1_variant(M, I);
}
inline constexpr unsigned kPfHcDownLd = 512;                 // the HC down||inject GEMM's: pf_ld(336)

// A set's down||inject row pitch: pf_ld of its down rows - kPfHcDownLd at Flash-Next's 336 and q4m's 272, 768 at
// q4d's 656 (model::qwen4 sizes it as pf_ld(d.hc_down_rows()))
inline constexpr unsigned pf_hc_down_ld(const ShapeSet& s) { return (hc_down_rows(s) + 255) / 256 * 256; }
static_assert(pf_hc_down_ld(kFlashNext) == kPfHcDownLd && pf_hc_down_ld(kQwen4Moe) == kPfHcDownLd &&
              pf_hc_down_ld(kQwen4Dense) == 768);
inline constexpr unsigned kPfHcUpRows = 4, kPfHcUpCols = 64;  // the up-mix's rows and columns a work-group (residual/hyper.cl _R)

// the int8 down||inject slab in the bf16 slab's place (its arguments and grid): "residual_hyper_slab_i8_N336".
// (+ the set's _D<hidden>: it bakes K = 4 x hidden)
inline std::string pf_hc_slab_variant(const ShapeSet& sh = kFlashNext) {
  return "residual_hyper_slab_i8_N" + std::to_string(hc_down_rows(sh)) + hc_tag(sh);
}

// The prompt pass's down||inject GEMM over the down columns alone with the inject columns as the tail atom
// (linear::pf_gemm_tail_variant) in place of the 512-column slab's linear_prompt_bf16_T0_R: where the down columns fill whole
// 256-column tiles and the inject columns one atom past them (Qwen4-35B-A3B's 256 + 4). The same sums, bitwise;
// bound past linear::kPfSmallMaxRows rows only (the slab's linear_prompt_bf16_short is faster at 1024). Flash-Next's 320 + 4 keep the
// slab; below 4096 rows (linear::pf_gemm_tail_m) its
// 256-row slab GEMM leaves cores idle and the slab takes 64-row work-groups (linear::pf_gemm_m64_variant).
inline constexpr bool pf_hc_down_tail(const ShapeSet& sh) {
  return sh.hc_low % 256 == 0 && hc_down_rows(sh) <= sh.hc_low + 16;
}
static_assert(pf_hc_down_tail(kQwen4Moe) && !pf_hc_down_tail(kFlashNext));

// The hyper-connection's grouped norm folded into the loads of its two GEMMs where the down takes the tail form: the
// combine writes each row's four rstd (residual_hyper_combine_norm _RS) in place of xn, and the down GEMM and the up-mix's fin
// normalise H as they read it (linear/prompt_bf16.cl NORM_A) - the same words, bitwise. Flash-Next keeps
// xn: its 512-column down over H costs as much as its combine saves.
inline constexpr bool pf_hc_norm_load(const ShapeSet& sh) { return pf_hc_down_tail(sh); }

// "linear_prompt_bf16_T0_R_M128_T2_NA2048" (the down) | "linear_prompt_bf16_T0_HCFIN_R_NA2048" (the up-mix with its fin): NORM_A = hidden
inline std::string pf_hc_na_variant(bool fin, const ShapeSet& sh) {
  return (fin ? linear::pf_gemm_hcfin_variant(true) : linear::pf_gemm_tail_variant()) + "_NA" +
         std::to_string(sh.hidden);
}

// the two GEMMs above and the _RS forms of `combines` (the walk's combines on that path)
inline void push_hc_norm_load(std::vector<std::string>& v, std::initializer_list<std::string> combines,
                              const ShapeSet& sh) {
  if (!pf_hc_norm_load(sh)) return;
  v.push_back(pf_hc_na_variant(false, sh));
  v.push_back(pf_hc_na_variant(true, sh));
  for (const std::string& c : combines) v.push_back(c + "_RS");
}

// sources at M = kPfC; the up-mix in the _R form (kPfHcUpRows rows of kPfHcUpCols columns a work-group,
// grid (2560 / kPfHcUpCols, C / kPfHcUpRows)) - each row bitwise the one-row form's.
inline std::string pf_hc_combine_norm_variant(HcSrc src, bool norm, unsigned C = kPfC, const ShapeSet& sh = kFlashNext) {
  return hc_combine_norm_variant(C, src, 1, norm, sh);
}

// "residual_hyper_up_mix_M2048_I_D512_R4C64_Q8": UP_DOWN = the GEMM's pitch; "_Q8" over the int8 up tiles (`hc8`
// false: over bf16 tiles, the kernels tests' comparison form)
inline std::string pf_hc_up_mix_variant(unsigned C = kPfC, bool hc8 = true, const ShapeSet& sh = kFlashNext) {
  return "residual_hyper_up_mix" + m_(C) + "_I_D" + std::to_string(pf_hc_down_ld(sh)) + "_R" + std::to_string(kPfHcUpRows) +
         "C" + std::to_string(kPfHcUpCols) + (hc8 ? "_Q8" : "") + hc_tag(sh);
}

// "residual_hyper_up_gemm_M2048_D512": the chunk walk's up-mix on the matrix engine (residual/hyper.cl UP_GEMM: residual_hyper_up_act,
// residual_hyper_up_slab_i8, residual_hyper_up_fin around linear_prompt_bf16); the head's pass keeps pf_hc_up_mix_variant
inline std::string pf_hc_up_gemm_variant(unsigned C = kPfC, const ShapeSet& sh = kFlashNext) {
  return "residual_hyper_up_gemm" + m_(C) + "_D" + std::to_string(pf_hc_down_ld(sh)) + hc_tag(sh);
}

// linear_prompt_bf16 with the up-mix fin in its epilogue (HC_FIN = the hidden width): Flash-Next's linear_prompt_bf16_T0_HCFIN[_R], a shape
// set's + _D<hidden>.
inline std::string pf_hcfin_variant(bool wide, const ShapeSet& sh = kFlashNext) {
  return linear::pf_gemm_hcfin_variant(wide) + hc_tag(sh);
}
inline std::string pf_hcfin_i8_variant(unsigned hidden) {
  return "linear_prompt_int8_HCFIN_D" + std::to_string(hidden);
}

// the fold of the two cards' partials: the mixers' fp32 (_S2) or the MoE's bf16 (_B2, `halves`)
inline std::string tp_pf_fold_variant(bool norm, unsigned C = kPfC, bool halves = false, const ShapeSet& sh = kFlashNext) {
  return hc_combine_norm_variant(C, halves ? HcSrc::Halves : HcSrc::Slices, 2, norm, sh);
}
inline std::string tp_head_fold_variant(const ShapeSet& sh = kFlashNext) {
  return hc_combine_norm_variant(1, HcSrc::Halves, 2, true, sh);
}

// The wide lists' MoE finish with the next gated residual's combine and norm (experts/rows_once.cl HC_TAIL,
// residual/hyper_tail.h): experts_step_table_finish(route, part, ctrl, H, inj, norm_w, xn), one work-group of kHcTailWg a row,
// grid (1, M) - bitwise experts_step_table_finish + residual_hyper_combine_norm _Y. Its build holds the finish alone.
inline constexpr unsigned kHcTailWg = 1024;

// The 16-row step's embedding (residual_conv_mix_embed_norm): its ids in Control::wide_cur (head::argmax_rows(16) writes wide_out).
inline constexpr std::string_view kConvMixWide = variant(kVariants, "wide_glue");

// The prompt pass's glue (its rows between kernels bf16) and the drafter's context store.
inline constexpr std::string_view kConvMixPrompt = variant(kVariants, "prefill_glue");
inline constexpr std::string_view kConvMix = variant(kVariants, "glue");
inline constexpr std::string_view kConvMixController = variant(kVariants, "controller_glue");

// Decode's mixes and norms, a row over 8 work-groups of one sub-group (residual/conv_mix.cl INK_GLUE_SPLIT, bitwise).
inline constexpr std::string_view kConvMixSplit = variant(kVariants, "split_glue");

// A linear::controller's four launches (the mix and its A row, the down and the up projection, the blend and its norm) as one,
// entry residual_conv_mix_controller on the fused chains' work-group and grid: the file of an m-row list's controllers of `streams`
// streams (3: q, k and v; 1: the experts'). The engine binds it where the build holds it; the same bits.
inline std::string conv_mix_one(unsigned m, unsigned streams) {
  return std::string(kConvMixSplit) + "_ONE_M" + std::to_string(m) + "_S" + std::to_string(streams);
}

// Its work-group a (row, stream) fills an Xe-core, so the launch is for a card with a core a work-group: on fewer
// cores some of them wait for a second turn and the four launches are the faster ones.
inline constexpr bool conv_mix_one_fits(unsigned m, unsigned streams, unsigned xe_cores) {
  return m * streams <= xe_cores;
}
inline constexpr std::string_view kTpConvMix = variant(kVariants, "tp_glue");

// The tp prompt pass's: the glue (with the all-reduce's residual_conv_mix_tp_sum), prep and flash, the experts at 576 columns.
inline constexpr std::string_view kTpConvMixPrompt = variant(kVariants, "tp_prefill_glue");
inline std::string window_fold_variant(bool zero) { return name("fold", {zero}); }
inline std::string window_norm_variant() { return name("norm"); }
inline std::string window_post_add_variant() { return name("post_add"); }

// b16: over the W8A8 GEMM's bf16 store of the linear before (PART_BF16), else its fp32 sums. `segs` (here and below):
// the SEGS build of a pass that holds several sequences, each kernel stopping at a row's sequence (its last argument,
// the row table u32 [rows][4]: first row, end, end of the state rows, spare)
inline std::string window_prep_variant(bool b16, bool segs = false) { return name("window_prep", {b16, segs}); }
inline std::string short_conv_variant(bool b16, bool segs = false) { return name("conv", {b16, segs}); }

// W8A8: the convolution ending in out_proj's rotation and quantisation, at had_sg sub-groups a 1024-block
inline std::string short_conv_quant_variant(unsigned had_sg, bool segs = false) {
  return name("conv_quant", {had_sg, segs});
}

// the fused norms (residual/prompt_fused.cl) at had_sg (1 or 4) sub-groups a 1024-block
inline std::string window_norm_quant_variant(bool sandwich, unsigned had_sg) { return name("norm_quant", {sandwich, had_sg}); }
inline std::string sandwich_norm_variant(unsigned had_sg, bool b16) { return name("sandwich", {had_sg, b16}); }
inline std::string audio_short_conv_variant() { return name("audio_short_conv"); }
inline std::string audio_prep_variant() { return name("audio_attn_prep"); }

// residual_prompt_fold at 768: `fold` a linear's fp32 sums into the residual first, or the residual as it is
inline std::string audio_fold_variant(bool fold) { return name("audio_fold", {fold}); }
inline std::string audio_norm_variant() { return name("audio_norm"); }

}  // namespace kernels::residual
