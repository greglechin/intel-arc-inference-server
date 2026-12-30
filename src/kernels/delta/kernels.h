#pragma once
#include <cstddef>
#include <string>

#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (delta/) and the shapes their launches take.
namespace kernels::delta {

// The GDN decode step (src/kernels/delta/step.cl). Grid (48 heads, 4 state-column
// chunks), work-group 256; `M` is its whole variant space, every other
// dimension being the model's and baked into the source.
inline std::string gdn_step_variant(unsigned M, unsigned gdn_k = kRefGdnKHeads,
                                    unsigned gdn_v = kRefGdnVHeads) {
  return "delta_step_M" + std::to_string(M) + gdn_suffix(gdn_k, gdn_v);
}

// SPEC_SLOT_STRIDE (one slot of MtpBuffers::gdn_spec, gdn_layers x 48 x 128 x 128
// floats) is baked, so a model with another GDN layer count is another binary:
// Qwen3.8's 48 carries no suffix, any other count is `_G<gdn_layers>`; the
// v-head count (in the stride too) and the k-heads follow as the GDN suffix.
// `slots` is the kernel's N_SLOTS (the ring of states row m writes into, (live + m) %
// slots): 4 carries no suffix; the 8-slot build is `_N8` (model::q38::MtpBuffers::slots).
// delta/step.cl's DEFERRED build at M rows (M = 1..8), Qwen3.8's 48 GDN layers and heads only - the
// pending rows' parity stride is baked: kGdnPendParityBytes = 48 layers x kGdnPendLayerBytes.
inline constexpr size_t gdn_pend_layer_bytes(unsigned gdn_k, unsigned gdn_v) {
  return size_t{64} * (gdn_k + gdn_v) * 128 * 2 + size_t{64} * gdn_v * 2 * 4;   // PR = 64 rows
}
inline constexpr size_t gdn_pend_parity_bytes(unsigned gdn_layers, unsigned gdn_k, unsigned gdn_v) {
  return gdn_layers * gdn_pend_layer_bytes(gdn_k, gdn_v);
}
inline constexpr size_t kGdnPendLayerBytes = gdn_pend_layer_bytes(16, 48);
inline constexpr size_t kGdnPendParityBytes = gdn_pend_parity_bytes(48, 16, 48);
static_assert(kGdnPendParityBytes == 51511296, "src/kernels/CMakeLists.txt's PEND_PAR");
static_assert(gdn_pend_parity_bytes(48, 8, 24) == 25755648, "src/kernels/CMakeLists.txt's tp card PEND_PAR");

// The shapes a DEFERRED build exists for: Qwen3.8's and a Qwen3.8 tp card's (the row steps' wide build and the flush).
inline constexpr bool gdn_defer_built(unsigned gdn_layers, unsigned gdn_k, unsigned gdn_v) {
  return (gdn_layers == 48 && gdn_k == 16 && gdn_v == 48) || (gdn_layers == 48 && gdn_k == 8 && gdn_v == 24);
}

// Those builds' state columns a work-group (delta/step.cl GDN_COLS; grid (v-heads, 128 / columns)): 128 where 64
// columns' grid passes one wave of the 256-register file (two 256-lane work-groups an Xe core), else 64. One card's 48
// heads at 64 columns are 96 work-groups, 1.5 waves; at 128 columns they are 48, one wave. A tp
// card's 24 heads at 64 columns are 48 work-groups already.
inline constexpr unsigned gdn_defer_cols(unsigned gdn_v) { return gdn_v * 2 > 2 * kBuiltXeCores ? 128 : 64; }
static_assert(gdn_defer_cols(48) == 128 && gdn_defer_cols(24) == 64, "src/kernels/CMakeLists.txt's GDN_COLS");
inline std::string gdn_step_defer_variant(unsigned M, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads) {
  return "delta_step_defer_M" + std::to_string(M) + (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}

// the 16-row DEFERRED build over a draft tree (delta/step.cl, TREE): its arguments are the DEFERRED build's eight, then
// the saved states, fp32 [kTreeSlots][v-heads][128][128] (gdn_tree_scratch_bytes; every layer reuses it).
inline std::string gdn_step_tree_variant(unsigned M, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                         unsigned gdn_v = kRefGdnVHeads) {
  return gdn_step_defer_variant(M, gdn_layers, gdn_k, gdn_v) + "_TREE";
}
inline constexpr size_t gdn_tree_scratch_bytes(unsigned gdn_v) { return size_t(3) * gdn_v * 128 * 128 * 4; }

// a link of the 32- / 64-row lists' chain (delta/step.cl, ROW0) and its scratch: the conv rows 16.. of a list,
// [48 GDN layers][48 rows][10240] bf16; the ring copy (delta/ring_commit.cl) moves the committed ones into the ring.
// A link is the 16-row DEFERRED build's name with `_R<row0>`.
inline std::string gdn_step_chain_variant(unsigned row0, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads) {
  return gdn_step_defer_variant(16, gdn_layers, gdn_k, gdn_v) + "_R" + std::to_string(row0);
}
inline constexpr size_t kGdnConvXRows = 48;
inline constexpr size_t gdn_conv_x_layer_bytes(unsigned conv_rows) { return kGdnConvXRows * conv_rows * 2; }
inline constexpr size_t kGdnConvXLayerBytes = gdn_conv_x_layer_bytes(10240);
inline std::string gdn_ring_commit_variant(unsigned conv_rows) {
  return conv_rows == 10240 ? std::string("delta_ring_commit") : "delta_ring_commit_C" + std::to_string(conv_rows);
}
inline std::string gdn_step_slots_variant(unsigned M, unsigned gdn_layers,
                                          unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads, unsigned slots = 4) {
  return "delta_step_slots_M" + std::to_string(M) +
         (slots == 4 ? std::string() : "_N" + std::to_string(slots)) +
         (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}
inline std::string pf_gated_head_variant(unsigned gdn_k = kRefGdnKHeads,
                                         unsigned gdn_v = kRefGdnVHeads) {
  return "delta_prompt_head" + gdn_suffix(gdn_k, gdn_v);
}

// --- the recurrent layer's kernels, three files --------------
// One variant per .cl file, several entry points each, because they share the
// same literals (CONV_ROWS, HEADS, DIM, Q_OFF/K_OFF/V_OFF, RING) and a reader
// checking `delta_prompt_A`'s `i > j` mask against `delta_prompt_A2`'s `j <= i` should see
// both on one screen. The layer's last launch is `delta_prompt_head` above
// (the gated head is the GDN mixer's, not the caller's).
inline std::string pf_gdn_conv_variant(unsigned gdn_k = kRefGdnKHeads,
                                       unsigned gdn_v = kRefGdnVHeads) {
  return "delta_prompt_conv" + gdn_suffix(gdn_k, gdn_v);
}
inline std::string pf_gdn_wy_variant(unsigned gdn_k = kRefGdnKHeads,
                                     unsigned gdn_v = kRefGdnVHeads) {
  return "delta_prompt_wy" + gdn_suffix(gdn_k, gdn_v);
}
inline std::string pf_gdn_scan_variant(unsigned gdn_k = kRefGdnKHeads,
                                       unsigned gdn_v = kRefGdnVHeads) {
  return "delta_prompt_scan" + gdn_suffix(gdn_k, gdn_v);
}
inline std::string pf_gdn_gate_gemm_variant(unsigned gdn_k, unsigned gdn_v, unsigned pitch) {
  return pf_gdn_conv_variant(gdn_k, gdn_v) + "_AB" + std::to_string(pitch);
}

// delta/prompt_front.cl, delta_prompt_conv + delta_prompt_l2norm in one launch.
inline std::string pf_gdn_front_variant(unsigned gdn_k = kRefGdnKHeads, unsigned gdn_v = kRefGdnVHeads) {
  return "delta_prompt_front" + gdn_suffix(gdn_k, gdn_v);
}

// delta/prompt_intra.cl, the intra-chunk stages in one launch (replaces delta_prompt_wy's four).
inline std::string pf_gdn_intra_variant(unsigned gdn_k = kRefGdnKHeads,
                                        unsigned gdn_v = kRefGdnVHeads) {
  return "delta_prompt_intra" + gdn_suffix(gdn_k, gdn_v);
}

// delta_step's row build: SPEC_SLOT_STRIDE (one whole-model GDN state) and RING_SLOT_STRIDE (one whole-model conv
// ring) are baked, so the GDN layer count is in the name as in gdn_step_slots_variant (48 keeps none).
inline std::string gdn_step_rows_variant(unsigned M, unsigned gdn_layers, unsigned gdn_k = kRefGdnKHeads,
                                         unsigned gdn_v = kRefGdnVHeads) {
  return "delta_step_rows_M" + std::to_string(M) + (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}

// the DEFERRED row build (BROW_PEND, PEND_SEQ - the shapes gdn_defer_built names).
inline std::string gdn_step_rows_defer_variant(unsigned M, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                               unsigned gdn_v = kRefGdnVHeads) {
  return "delta_step_rows_defer_M" + std::to_string(M) +
         (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) + gdn_suffix(gdn_k, gdn_v);
}

// the 16- and 32-row lists' delta-net step - the M 8 deferred build over chunks of whole runs
// (delta/step.cl, WIDE_ROWS 32), a chunk a sequence a launch at most (grid dimension 2).
inline std::string gdn_step_rows_wide_variant(unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                              unsigned gdn_v = kRefGdnVHeads) {
  return "delta_step_rows_defer_M8_W32" + (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}

// their delta_rows_prep launch: the same command line without GDN_COLS and its 256-register file, which would slow the
// prep kernel
inline std::string gdn_rows_prep_variant(unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                         unsigned gdn_v = kRefGdnVHeads) {
  return gdn_step_rows_wide_variant(gdn_layers, gdn_k, gdn_v) + "_PREP";
}

// partial RoPE over the first 64 dims (sparse_attention/select.cl and attention/step.cl ROT_HALF 32); the GDN conv's 4 taps (delta/step.cl,
// delta/prompt_conv.cl)
inline constexpr unsigned kRopeDims = 64, kConvTaps = 4;
inline std::string tp_gdn_variant(const ShapeSet& sh = kFlashNext) {
  return gdn_step_variant(1, sh.gdn_k_heads / 2, sh.gdn_v_heads / 2);
}

// MTP under tp: the verify's GDN step at the card's heads - DEFERRED build, layer-major as
// gdn_defer_variant (one layer's pending rows at 8 / 24 heads a parity): delta_step_defer_M<M>_GK8V24_G1
inline std::string tp_gdn_defer_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return "delta_step_defer_M" + std::to_string(M) + gdn_suffix(sh.gdn_k_heads / 2, sh.gdn_v_heads / 2) + "_G1";
}
static_assert(gdn_pend_layer_bytes(8, 24) == 536576, "src/kernels/CMakeLists.txt's tp PEND_PAR");

// Qwen3.8's delta_step_M1 at 16 / 48 heads; another set's heads in the name (delta_step_M1_GK16V32 at 16 / 32).
inline std::string gdn_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return gdn_step_variant(M, sh.gdn_k_heads, sh.gdn_v_heads);
}
inline std::string pf_gdn_gate_gemm_shape_variant(const ShapeSet& sh = kFlashNext) {
  return pf_gdn_gate_gemm_variant(sh.gdn_k_heads, sh.gdn_v_heads, linear::kPfAbPitch);
}

// the gated head one sub-group a (position, head) on the scan's bf16 o: sigmoid (delta_prompt_head_SIG_OB) or silu (_OB)
inline std::string pf_gated_head_shape_variant(const ShapeSet& sh = kFlashNext) {
  return pf_gated_head_variant(sh.gdn_k_heads, sh.gdn_v_heads) + (sh.gate_silu ? "_OB" : "_SIG_OB");
}

// the card's GDN scan: 16 state columns a work-group at 24 heads (_OB_V16: 96 work-groups left the card part idle),
// the one-card form below that
inline std::string tp_pf_gdn_scan_variant(const ShapeSet& sh = kFlashNext) {
  const unsigned k = sh.gdn_k_heads / 2, v = sh.gdn_v_heads / 2;
  return pf_gdn_scan_variant(k, v) + (v == kTpGdnV ? "_OB_V16" : "_OB");
}

// The DEFERRED builds' column work-groups a head: GDN_COLS 64 (src/kernels/CMakeLists.txt), a work-item a state column
inline constexpr unsigned kGdnDeferChunks = kGdnHd / 64;
inline std::string gdn_defer_variant(unsigned M, const ShapeSet& sh = kFlashNext) {   // + _GK<k>V<v> off 16 / 48, as tp's
  return "delta_step_defer_M" + std::to_string(M) + gdn_suffix(sh.gdn_k_heads, sh.gdn_v_heads) + "_G1";
}

// The list over several requests' verifies: every request's DEFERRED step in one launch (_RUNS4 / _RUNS8, grid z a request, each
// at its run's rows from the segment table; delta/step.cl's RUNS) - M kMtpVerifyRows when every run is 4 rows, kDfRows
// when one is 8 (beside the drafter). Columns a work-group (GDN_COLS): 128 for two requests at 8 rows (grid (heads, 1,
// 2): qwen4exp_kernels_test --bench-gdn-runs, us a layer at 64 / 128 columns, q4m 31.6 / 29.3, its tp card 18.7 /
// 17.8, Flash-Next 43.4 / 40.5), else 64 (8 + 4 + 4 rows 35.6 / 36.9, 21.7 / 23.3, 48.8 / 50.6; 4-row runs level or
// slower at 128).
inline constexpr unsigned gdn_runs_cols(unsigned M, unsigned runs) { return M == 8 && runs == 2 ? 128 : 64; }   // kDfRows
inline std::string gdn_defer_runs_variant(unsigned M, unsigned runs, const ShapeSet& sh = kFlashNext) {
  return runs_variant(gdn_defer_variant(M, sh), runs) + (gdn_runs_cols(M, runs) == 128 ? "_C128" : "");
}

// the tp card's list over several requests' verifies (the drafter's runs): their DEFERRED steps in one launch
inline std::string tp_gdn_defer_runs_variant(unsigned M, unsigned runs, const ShapeSet& sh = kFlashNext) {
  return runs_variant(tp_gdn_defer_variant(M, sh), runs) + (gdn_runs_cols(M, runs) == 128 ? "_C128" : "");
}
static_assert(gdn_pend_layer_bytes(16, 48) == 1073152, "src/kernels/CMakeLists.txt's PEND_PAR (_G1)");

}  // namespace kernels::delta
