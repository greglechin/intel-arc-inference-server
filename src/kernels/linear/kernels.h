#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/cards/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/int4_offset.h"
#include "kernels/linear/variants.h"
#include "kernels/shapes.h"

// The names of this folder's kernels (linear/) and the shapes their launches take.
namespace kernels::linear {

// linear/step_int4.cl's in-work-group K split (GEMV_KSL) of a shape, at every M. A tensor parallel card's qkv||z (Qwen3.8
// 5120 x 8192 L1, Qwen3.8-Flash-Next 2560 x 8192 L0, both S 1 - delta_step and the gated head read one slice) launches
// N / 16 = 512 sub-groups, a quarter of what the card holds; four K-slice sub-groups a column tile
// make 2,048 on the same grid. The name carries _KS<n> and the work-group is 64 x n (gemv_wg_size), so a binary built
// at another split is a missing file, not a wrong launch. add_gemv_variant (src/kernels/CMakeLists.txt) holds the same
// rule.
// Qwen4-35B-A3B's qkv||z (2048 x N L0 S1) splits K the same way in the unsplit chain's order (GEMV_KSL_ORDER,
// bitwise): _KO<n>. At one row the tp card's N 6144 (384 sub-groups) splits over 4, one card's N 12288 over 2. Up to
// 4 rows: the groups' terms take G x 4 x M x 64 B of SLM.
inline constexpr bool gemv_ksl_ordered(unsigned K, unsigned N, unsigned S, unsigned L, unsigned M) {
  return K == 2048 && (N == 6144 || N == 12288) && S == 1 && L == 0 && M <= 4;
}
inline constexpr unsigned gemv_ksl(unsigned K, unsigned N, unsigned S, unsigned L, unsigned M = 1) {
  if (gemv_ksl_ordered(K, N, S, L, M)) return N == 6144 ? 4 : 2;
  return N == 8192 && S == 1 && ((K == 5120 && L == 1) || (K == 2560 && L == 0)) ? 4 : 1;
}
inline constexpr unsigned gemv_wg_size(unsigned K, unsigned N, unsigned S, unsigned L, unsigned M = 1) {
  return 64 * gemv_ksl(K, N, S, L, M);
}
inline std::string gemv_variant(unsigned M, unsigned K, unsigned N, unsigned S, unsigned L) {
  const unsigned ksl = gemv_ksl(K, N, S, L, M);
  return "linear_step_int4_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N) +
         "_S" + std::to_string(S) + "_L" + std::to_string(L) +
         (ksl > 1 ? (gemv_ksl_ordered(K, N, S, L, M) ? "_KO" : "_KS") + std::to_string(ksl) : "");
}

// **`linear_step_bf16`'s tiling - two compile-time knobs, chosen per shape.** They are
// the kernel's `COLS_PER_WG` and `KSPLIT` (src/kernels/linear/step_bf16.cl); together
// they fix the compiled variant's name, the work-group size
// (`cols * ksplit` lanes) and the grid (`N / cols` work-groups).
//
// **The choice is a function of `N` and lives here** so that the two callers
// that must agree - the runtime (src/model/qwen38/record.cc) and the table check
// (tests/kernels/kernel_table_test.cc) - cannot drift apart. It is not a
// project-wide invariant: tools/probe/probe_gemv.cc builds its own tiling and
// bypasses this function. That is harmless because the probe times `lm_head`
// only, at the default `{64, 1}`, which is what this function would hand it -
// but a probe row for any other shape must be routed through here first.
//
// `lm_head` (N = 248320) takes `{64, 1}`: 3880 work-groups fill the card.
//
// `a‖b` (N = 128) takes `{16, 16}` - 8 work-groups of 16 K-slice subgroups, so
// 128 hardware threads over the launch, and both halves of the
// pair earn their place: the `ksplit` is what creates the threads and the
// `cols` is what spreads them over eight Xe-cores rather than one.
//
// **`ksplit > 1` changes the summation order** (the K slices are merged by a
// fixed SLM tree - linear/step_bf16.cl states the order), so a variant with it is held
// to the reference tolerance and to the golden gate, not to bit-identity.
inline constexpr unsigned kGemvBf16Cols = 64;      // 4 subgroups per work-group
inline constexpr unsigned kGemvBf16TinyCols = 16;  // 1 column tile per work-group

// kBuiltXeCores (kernels/xe_cores.h): a shape whose default grid already puts at least
// one work-group on every core is not the tiny-N case.
struct GemvBf16Tiling {
  unsigned cols;    // COLS_PER_WG: output columns per work-group
  unsigned ksplit;  // KSPLIT: subgroups splitting one tile's K, merged in SLM
};
inline constexpr GemvBf16Tiling gemv_bf16_tiling(unsigned N) {
  return N / kGemvBf16Cols >= kBuiltXeCores ? GemvBf16Tiling{kGemvBf16Cols, 1}
                                             : GemvBf16Tiling{kGemvBf16TinyCols, 16};
}

// Both suffixes are empty at the default tiling, so `{64, 1}` names the
// plain binaries. `_S` is `linear/step_int4.cl`'s letter for a
// split-K width and means the same thing here, one level down (in a work-group
// rather than across them).
// `_RG`: the ROWG build - groups of M rows on grid dimension 0, the column work-groups on dimension 1.
inline std::string gemv_bf16_variant(unsigned M, unsigned K, unsigned N, GemvBf16Tiling t, bool rowg = false) {
  return "linear_step_bf16_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N) +
         (t.cols == kGemvBf16Cols ? "" : "_C" + std::to_string(t.cols)) +
         (t.ksplit == 1 ? "" : "_S" + std::to_string(t.ksplit)) + (rowg ? "_RG" : "");
}

// the int8 `lm_head` GEMV (src/kernels/linear/step_int8.cl). One tiling, linear_step_bf16's
// lm_head one: 64 columns (four 16-lane subgroups) per work-group, no K split, grid
// N / 64. The lm_head's binaries are at M = 1 (decode, prefill's step_head, the MTP
// draft) and, for the Qwen4 family's MTP draft over several requests, M = 2..4; Inkling's tap projections have theirs at
// every row count of its lists.
inline constexpr unsigned kGemvI8wCols = 64;
inline std::string gemv_i8w_variant(unsigned M, unsigned K, unsigned N) {
  return "linear_step_int8_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N);
}

// ---- the small-M GEMM (src/kernels/linear/rows.cl) ------------------------------------
//
// Which kernel a linear at M rows binds is int4_linear_variant's / int8_linear_variant's rule: linear_rows /
// linear_rows_int8 by the shape's row in `kSmallMTuning`, at one row where that row is built at M = 1, else the one-row
// linear_step_int4 / linear_step_int8.

// One row per weight shape: THE source of truth for its linear_rows variant at every M (
// property R needs the same row block, group order, S and work-group shape at every M >= 2 - the
// table has no M column, so it cannot vary by M). `layout` 0 / 1 int4 (linear_step_int4's S and layout, the
// key), 2 int8 (linear_step_int8's: S 1). The knobs are linear/rows.cl's:
//   wg      the in-work-group split-K (2 column x 8 K-slice sub-groups, SLM reduction). It writes
//           ONE slice (gemm_sm_out_s): where linear_step_int4's S is already 1 no consumer changes; gate||up's
//           consumer (residual_step_silu_mul, SILU_S baked) is bound at its _S1 build instead (record.cc,
//           residual::gemm_sm_silu_variant) - "another S with the consumer variant it needs". No other consumer may
//           change S.
//   magic   the magic-exponent dequant (bit-identical output to the shift form; speed only). Layout 3:
//           the codes as 1 + c / 4 and the offset after the DPAS - another rounding, f32-judged.
//   grf256  the variant's ocloc line carries -cl-intel-256-GRF-per-thread.
//   blk2d   layout 0: the 2D block weight read, copied from linear_step_int4's production cell of the shape.
//   ordered the in-work-group split-K in the grid split's order (linear/rows.cl SPLITK 2: wg's 2 x wg_ksl sub-groups,
//           each group's DPAS sum stored and added in group order): bitwise the grid form at its S, for a narrow
//           shape's few work-groups (a tp card's halves).
// src/kernels/CMakeLists.txt builds exactly these rows
// (gemm_sm_names_test holds the two together).
// The M a row is built at (`mset`): the CMake block builds exactly these (gemm_sm_built_m).
enum : unsigned char { kSmAll = 0, kSmVerify4 = 1, kSmDraft8 = 2, kSmDraft7 = 3, kSmVerify8 = 4, kSmDraft8W = 5,
                       kSmDraft7W = 6, kSmVerify16 = 7, kSmWide16 = 8, kSmRows16 = 9, kSmVerify8D31 = 10,
                       kSmTpRows = 11, kSmTpWide32 = 12, kSmPool = 13,
                       kSmTpPool = 14, kSmVerify16Pool = 15, kSmDraft8W16 = 16, kSmDraft7W15 = 17,
                       kSmRows16Pool = 18, kSmVerify8Pool = 19, kSmWide16W64 = 20, kSmDraft8W64 = 21, kSmVerify8D63 = 22,
                       kSmVerify16PoolW32 = 23, kSmDraft7W63 = 24, kSmVerify16PoolW64 = 25,
                       kSmTpPoolW64 = 26 };

// an int4 row's linear_rows_wide shape past 16 rows (src/kernels/linear/rows_wide.cl):
// kWideRc32 - row chunks of 32 a sub-group, a weight prefetch one group ahead, 256 GRF; kWideSwap - one sub-group for
// every row, the prefetch two groups ahead, 128 GRF. The 64-row list: kWideRc32U - kWideRc32 with the K walk unrolled
// by 2 and the scale row by a block read; kWideRc32H - that at 128 GRF with half the A operands held at a time (eight
// threads a vector engine; it loses on the N = 5120 shapes, whose 2,560 sub-groups then run as 1.25 waves).
enum : unsigned char { kWideNone = 0, kWideRc32 = 1, kWideSwap = 2, kWideRc32U = 3, kWideRc32H = 4 };
struct SmallMTuning {
  unsigned K, N, S, layout;
  bool wg, magic, grf256, blk2d;
  // kSmAll: M 2..8 and 16; kSmVerify4: 2..4; kSmDraft8: 8 (the DFlash drafter's block); kSmDraft7: 7 (its draft head);
  // kSmVerify8: 2..8 (a TP card's verify rows with a DFlash drafter). kSmAll also 32 and 64.
  // kSmVerify16: 2..8 and 16 (Qwen3.8-Flash-Next's verify lists, its 8-row DFlash verify lists and its 16-row lookup
  // verify). kSmWide16: 1..8 and 16 (a qwen4_exp tp card's every list: the plain step, the verify lists, the 8-row
  // DFlash verify lists and its 16-row lookup verify, so a row's bits do not depend on the list that computes it).
  // kSmWide16W64: kSmWide16's, 32 and 64 (Flash-Next's and q4m's card: also its 32- and 64-row lists over eight and
  // sixteen requests).
  // kSmDraft8W / kSmDraft7W: the drafter's 8 / 7 and its batched pass of four blocks, 32 / 31; kSmDraft8W16 /
  // kSmDraft7W15: also DSpine's 16-row block and the batched pass's 16 rows / their candidate head's 15 (Qwen3.8-27B's
  // drafter rows).
  // kSmRows16: 2..16 (Inkling's verify rows and its row steps of several requests).
  // kSmVerify8D31: 2..8 and 31 (Inkling's and q4m's 2-bit candidate head: the verify rows and the batched draft's four
  // heads). kSmDraft8W64 / kSmVerify8D63: q4m's drafter rows at 8, 16, 32 and 64 and its candidate head at 2..8, 15, 31
  // and 63 (the batched passes of up to four blocks in 16 rows and of eight blocks across a tp card's eight requests).
  // kSmDraft7W63: 7, 15, 31 and 63 (Flash-Next's 2-bit candidate head: the draft rows and the batched passes' heads).
  // kSmTpRows: 2..8, 16 and 32 (a tp card's verify rows and its row steps of 16 and 32 rows across requests).
  // kSmTpWide32: 32 (a tp card's 32-row step alone, tp_gate_up_s).
  // kSmPool: kSmAll's and 1 (Qwen3.8's linears and head: a several-request server's plain step binds the row lists'
  // form, so a row's bits do not depend on the list that computes it); kSmTpPool: kSmTpRows' and 1 (the same on a
  // tp card); kSmVerify16Pool: kSmVerify16's and 1 (the qwen4_exp shape sets' one-card plain step, the same);
  // kSmVerify16PoolW32: kSmVerify16Pool's and 32 (q4m's one-card 32-row list over five to eight requests, Flash-Next's
  // tp card's head half at its 32-row list); kSmVerify16PoolW64 / kSmTpPoolW64: kSmVerify16PoolW32's / kSmTpPool's and
  // 64 (Flash-Next's / q4m's tp card's head half at its 64-row list);
  // kSmRows16Pool / kSmVerify8Pool: kSmRows16's / kSmVerify8's and 1 (Inkling's one-card plain step, the same).
  unsigned char mset = kSmAll;
  // from this M on the variant carries 256 GRF (0: never; grf256 already means every M). GRF changes who
  // holds a value, not the value, so it is the one knob that may vary with M (property R).
  unsigned g256_from = 0;
  // the linear_rows_wide shape at 32 and at 64 rows (kWideNone: linear_rows, which spills there). Same arguments,
  // output, grid and per-row arithmetic as linear_rows, so every row is bitwise linear_rows's at 16 rows (property R).
  unsigned char wide_32 = kWideNone, wide_64 = kWideNone;
  // wg's K-slice sub-groups a work-group (linear/rows.cl WG_KSL; 8 the default, any other in the name: _wg<n>).
  unsigned char wg_ksl = 8;
  bool ordered = false;   // _ko[<n>]: SPLITK 2 at wg_ksl K sub-groups
  // ordered and the 2D read up to this M alone (0: at every M); past it the grid form with the plain read. Both walk
  // each column's k-groups in one chain, so the rows are bitwise either way (property R), but the work-group and grid
  // then depend on M (gemm_sm_cols(M, t))
  unsigned char ordered_to = 0;
  // linear_rows's thread shape and load path at M <= 16 (linear/rows.cl COLS_SG, NT, WPF, XA2D; linear_rows_wide past 16 keeps its
  // own): cols_sg the column sub-groups a work-group (0: the form's 4 / 2), nt the 16-column tiles a sub-group, wpf the
  // next group's tiles read one iteration ahead, xa2d the rows by 2D block reads. Each keeps every column's chain and
  // order, so a row with them is bitwise the row without (tools/probe/probe_gemv --sm-arms). _c<n>, _t<n>, _pf, _xa
  unsigned char cols_sg = 0, nt = 1;
  bool wpf = false, xa2d = false;
};
inline constexpr SmallMTuning kSmallMTuning[] = {
    // Inkling's row-scale int8 projections. Its K=2304 does not divide the
    // eight-way in-work-group split, so these use the unsplit variant.
    {2304, 3072, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 1024, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 384, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 64, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 200064, 1, 2, false, false, false, false, kSmRows16Pool},   // the head (9..16: several requests' rows)
    {3072, 2304, 1, 2, true, false, false, false, kSmRows16Pool},    // o_proj
    {2304, 200064, 1, 3, false, true, false, false, kSmVerify8D31, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // the head's 2-bit candidate pass
                                                                   // (magic: 1 + c / 4 dequant); the batched draft's
                                                                   // 31 rows at 256 GRF
    {2304, 100032, 1, 3, false, true, false, false, kSmDraft7W, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // its half rows on a `--parallel tp` card (draft,
                                                                       // and the batched draft's 31)
    {2304, 512, 1, 2, false, false, false, false, kSmVerify8Pool},   // and the exact rescore (the full head's knobs)
    {1536, 2304, 1, 2, true, false, false, false, kSmRows16},    // o_proj on a `--parallel tp` card (its 12 heads)
    // Inkling's DFlash 2 drafter's int8 linears - the block's q||k||v, o, gate||up, down, the conv
    // kernel projections and the selector's at 8 rows (kSmDraft8), the context's fc and k||v at 2..16 (a
    // several-request step's rows; kSmRows16); the
    // in-work-group K split at each shape's slice count (the K sum in other order, f32-judged)
    {2304, 6144, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {4096, 2304, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 4},
    {2304, 13824, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {6912, 2304, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {2304, 576, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {2304, 256, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {9216, 2304, 1, 2, true, false, false, false, kSmRows16, 0, kWideNone, kWideNone, 16},
    {2304, 2048, 1, 2, true, false, false, false, kSmRows16, 0, kWideNone, kWideNone, 12},
    // The DFlash drafters' int4 rows at 8 rows take, a shape, the fastest bitwise form
    // (2D-read rows xa2d, the tiles a group ahead wpf, cols_sg, nt), or the plain row.
    // the packed int4 g64 drafter (layout 1) at the same sites, each at drafter::int4_slices' S (the
    // split prep / selector folds); magic dequant (bit-identical to the shift form); also at the batched draft's 32 rows
    // by linear_rows_wide's row chunk (linear_rows spills there at 128 GRF)
    {2304, 6144, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {4096, 2304, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {2304, 13824, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {6912, 2304, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {2304, 576, 12, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {2304, 256, 12, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {9216, 2304, 8, 1, false, true, false, false, kSmRows16},
    {2304, 2048, 4, 1, false, true, false, false, kSmRows16},
    // Qwen3.8-Flash-Next's DFlash 2 drafter, the packed int4 g64 form (layout 1) at its block's 8 rows - q||k||v, o,
    // gate||up, down, the conv kernel projections, the selector's, fc over the five taps and the context's k||v - each
    // the in-work-group split-K writing one slice (drafter_prep / drafter_select then read plain rows: no FOLD build at these
    // shapes), magic dequant; the target head's 2-bit candidate pass at the 7 draft rows. Beside several requests the
    // draft list's rows also at the batched passes' 16, 32 and 64 rows (32 and 64 by linear_rows_wide's row chunk, as
    // Qwen4-35B-A3B's drafter rows), fc at the rows projection's 32, the candidate head at 15, 31 and 63
    {2560, 6144, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {4096, 2560, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, true, true},
    {2560, 15360, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {7680, 2560, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {2560, 640, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {2560, 256, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {12800, 2560, 1, 1, true, true, false, false, kSmDraft8W, 0, kWideRc32},
    {2560, 2048, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    // its bf16 release, which loads as int8, at the block's 8 rows: the form of Qwen4-35B-A3B's int8 rows below
    {2560, 6144, 1, 2, true, false, false, false, kSmDraft8},
    {4096, 2560, 1, 2, true, false, false, false, kSmDraft8},
    {2560, 15360, 1, 2, true, false, false, false, kSmDraft8},
    {7680, 2560, 1, 2, true, false, false, false, kSmDraft8},
    {2560, 640, 1, 2, true, false, false, false, kSmDraft8},
    {2560, 256, 1, 2, true, false, false, false, kSmDraft8},
    {12800, 2560, 1, 2, true, false, false, false, kSmDraft8},
    {2560, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {2560, 248320, 1, 3, false, true, false, false, kSmDraft7W63, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},
    {2560, 124160, 1, 3, false, true, false, false, kSmDraft7, 0, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},     // its half on a `--parallel tp` card
    // Qwen4-35B-A3B's DFlash 2 drafter loaded as int8 (its bf16 release quantised at load) at its block's 8 rows -
    // q||k||v, o, gate||up, down, fc over the five taps and the selector's; the in-work-group split-K, as z-lab's
    // drafter's int8 rows (its conv kernel projections and the context's k||v are 2048 x 512: the K 2048 rescore row below)
    {2048, 2560, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 12288, 1, 2, true, false, false, false, kSmDraft8},
    {6144, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {10240, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 256, 1, 2, true, false, false, false, kSmDraft8},
    // its packed int4 g64 export (urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound, layout 1) at the same 8 rows - the
    // same sites plus the conv kernel projections' and the context's 2048 x 512 - each the in-work-group split-K writing
    // one slice (the plain drafter_prep / drafter_select read them), magic dequant: Flash-Next's int4 drafter rows' form; the
    // draft list's also at the batched pass's 32 rows (four requests' blocks) by linear_rows_wide's row chunk
    {2048, 2560, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {2048, 2048, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {2048, 12288, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {6144, 2048, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    // fc also at the rows projection's 32 rows (several requests' commits in one list)
    {10240, 2048, 1, 1, true, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, true, false},
    {2048, 256, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 1, 1, true, true},
    {2048, 512, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 1, 1, true, true},
    // Qwen3.8
    // (g256_from 32: at 32 rows linear_rows spills at 128 GRF; the int4
    // rows take linear_rows_wide at 32 and 64 rows instead)
    {5120, 16384, 1, 1, false, true, false, false, kSmPool, 0, kWideRc32, kWideRc32H},  // qkv||z      48 layers
    {6144, 5120, 4, 0, false, true, false, true, kSmPool, 0, kWideSwap, kWideRc32U},    // out_proj, o_proj
    {5120, 14336, 2, 0, false, true, false, true, kSmPool, 0, kWideRc32, kWideRc32H},   // q||k||v
    {5120, 34816, 8, 0, true, true, false, true, kSmPool, 0, kWideRc32, kWideRc32H},    // gate||up (2x8 work-group: one
                                                                                   // slice, SiLU at S 1; the 2D read)
    {17408, 5120, 4, 0, false, true, false, true, kSmPool, 0, kWideRc32, kWideRc32U},   // down
    {5120, 248320, 1, 2, true, false, false, false, kSmPool, 32},  // the int8 lm_head (linear_rows_int8 at 32 and 64 too)
    // hidden 2048 (Qwen4-35B-A3B, q4m): its q||gate||k||v and heads at its verify lists' M - linear_step_int4's S / layout,
    // magic dequant; at 32 / 64 rows the int4 row takes linear_rows_wide with the arms of Qwen3.8's row
    // of the same form, the head 256 GRF from 32 rows; also at M = 1 (kSmPool: the one-card plain step's)
    {2048, 9216, 2, 0, false, true, false, false, kSmPool, 0, kWideRc32, kWideRc32H},   // q||gate||k||v
    {2048, 248320, 1, 2, false, false, false, false, kSmPool, 32},                      // the int8 lm_head
    // the head's 2-bit candidate pass, magic dequant; the batched
    // draft's 31 rows at 256 GRF
    {2048, 248320, 1, 3, false, true, false, false, kSmVerify8D63, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},
    {2048, 124160, 1, 3, false, true, false, false, kSmDraft7, 0, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},    // its half on a `--parallel tp` card (the draft)
    {2048, 512, 1, 2, false, false, false, false, kSmVerify8},      // and the exact rescore (the full head's knobs)
    // z-lab/Qwen3.8-27B-DFlash2's int8 linears at its block's M = 8 (the draft and projection lists,
    // mqb/speculation/kinds/dflash) (the full head is Qwen3.8's row above, built at 7). All in-work-group split-K: the int8 form has no grid split-K, and without it a column's
    // K walk is one sub-group's (K up to 25600) - the int8-head measurement chose wg too.
    {5120, 6144, 1, 2, true, false, false, false, kSmDraft8},        // q||k||v
    {4096, 5120, 1, 2, true, false, false, false, kSmDraft8},        // o_proj
    {5120, 34816, 1, 2, true, false, false, false, kSmDraft8},       // gate||up
    {17408, 5120, 1, 2, true, false, false, false, kSmDraft8},       // down
    {25600, 5120, 1, 2, true, false, false, false, kSmDraft8},       // fc (5 taps)
    {5120, 2048, 1, 2, true, false, false, false, kSmDraft8},        // the context's k||v (the projection list)
    {5120, 1280, 1, 2, true, false, false, false, kSmDraft8},        // the conv kernel projections (DFlash 2)
    {5120, 256, 1, 2, true, false, false, false, kSmDraft8},         // the selector's projection (DFlash 2)
    // the RTN int4 g64 drafter, layout 1 and one output slice. Only the block's M 8; other lists keep
    // their existing rows. Groups stay ascending as in linear_step_int4; magic dequant is exact. Device cost gates still apply.
    {5120, 6144, 1, 1, false, true, false, false, kSmDraft8},
    {4096, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 34816, 1, 1, false, true, false, false, kSmDraft8},
    {17408, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {25600, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 2048, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 1280, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 256, 1, 1, false, true, false, false, kSmDraft8},
    // grid split-K; the DF consumers fold the partials without another launch. Also at
    // the batched pass's 32 rows (four blocks), by linear_rows_wide's row-chunk shape - every row linear_rows's (property R).
    {5120, 6144, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 2, true, true},
    {4096, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {5120, 34816, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {17408, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 2, true, true},
    {25600, 5120, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 2, true, true},
    {5120, 2048, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {5120, 1280, 16, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {5120, 256, 16, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    // full int4 candidate head, followed by exact int8-row reranking.
    {5120, 248320, 1, 1, false, true, false, false, kSmDraft7},
    // the 2-bit candidate head (gated at the verify lists' 2..8); and
    // the batched pass's 31 head rows, 256 GRF
    {5120, 248320, 1, 3, false, true, false, false, kSmDraft7W15, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // magic
    {5120, 512, 1, 2, true, false, false, false, kSmVerify8},      // the exact rescore of the main head's
                                                                   // candidates (gated builds; the full head's knobs)
    // Qwen3.8-Flash-Next's dense int4 projections (GPTQ layout 0, model::qwen4exp's S) and its int8 head at
    // its verify lists' M = 2..4, 5..8 (the 8-row lists) and 16 (model/qwen4/record.cc) - magic dequant (bit-identical to the shift
    // form); the head the in-work-group form. Its bf16 linears (a||b, the
    // indexer, the router, the HC and the MTP head's) stay linear_step_bf16. 256 GRF on qkv||z
    // (every M); q||gate||k||v and out_proj are faster at 128.
    {2560, 16384, 1, 0, false, true, true, false, kSmVerify16},      // GDN qkv||z
    {2560, 13312, 2, 0, false, true, false, false, kSmVerify16},     // QSA q||gate||k||v
    {6144, 2560, 8, 0, false, true, false, false, kSmVerify16},      // GDN out_proj, QSA o_proj (S8)
    // the qwen4_exp shape sets' (kShapeSets) int4 linears that no other model's row covers, at
    // Flash-Next's lists' M and its knobs: q4d's qkv||z and out_proj / o_proj (Qwen3.8-27B's rows are layout 1 / S4),
    // q4m's (layout 0 / S1, S8); their q||gate||k||v, dense MLP and heads are Qwen3.8-27B's and the hidden-2048 rows
    {5120, 16384, 1, 0, false, true, false, false, kSmVerify16Pool},   // q4d GDN qkv||z
    {6144, 5120, 8, 0, false, true, false, false, kSmVerify16Pool},    // q4d GDN out_proj, QSA o_proj (S8)
    // q4m at 256 GRF: out_proj / o_proj at every M, qkv||z from 16 rows; q||gate||k||v (S2) is faster at 128;
    // both also at M = 1 (the one-card plain step's)
    // q4m GDN qkv||z (2D read); GDN out_proj and QSA o_proj (S8). At 32 rows (the one-card
    // list over five to eight requests) linear_rows_wide's row chunk, as q||gate||k||v there
    {2048, 12288, 1, 0, false, true, false, true, kSmVerify16PoolW32, 16, kWideRc32},
    {4096, 2048, 8, 0, false, true, true, false, kSmVerify16PoolW32, 0, kWideRc32},
    {2560, 248320, 1, 2, true, false, false, false, kSmVerify16},    // the int8 lm_head
    // the int8 head's vocabulary half on a tp card (Flash-Next's, q4m's) at the verify lists' 2..8 and 16 rows: the
    // one-card head's knobs, and at one row (the plain step's: linear_step_int8's sum order would part every verify list's
    // logits rows from the plain step's)
    {2560, 124160, 1, 2, true, false, false, false, kSmVerify16PoolW64, 32},   // Flash-Next's also at its 32- and
                                                                             // 64-row lists, 256 GRF
    {2048, 124160, 1, 2, false, false, false, false, kSmTpPoolW64, 32},   // q4m's also at its 32- and 64-row lists
    // its tp card's halves at every row count (kSmWide16: one sum order from the plain step to the 8-row lists):
    // the one-card rows' knobs, 256 GRF on both; qkv||z at 5..8 rows the ordered split over 8 K sub-groups and the 2D
    // read at 128 GRF
    // At its 32- and 64-row lists over five to sixteen requests linear_rows_wide's row chunk, as q4m's below.
    {2560, 8192, 1, 0, false, true, false, true, kSmWide16W64, 16, kWideRc32, kWideRc32, 8, true, 8},   // GDN qkv||z
    {2560, 6656, 2, 0, false, true, true, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // QSA q||gate||k||v
    {3072, 2560, 4, 0, true, true, false, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // GDN out_proj, QSA o_proj
    // q4m's card (Qwen4-35B-A3B under tp), its 16-row list and its drafter's 8-row lists: the 2D read and the
    // ordered in-work-group split; 256 GRF: qkv||z at every M, q||gate||k||v from 16 rows
    // At its 32- and 64-row lists the row chunk of linear_rows_wide (property R: each row bitwise the 16-row list's; the
    // grid split at S 1 / S 2 is the ordered split's sum order), out_proj / o_proj with its send (_tp, TP_MROWS 32 /
    // 64).
    {2048, 6144, 1, 0, false, true, true, true, kSmWide16W64, 0, kWideRc32, kWideRc32, 8, true},    // q4m GDN qkv||z
    {2048, 4608, 2, 0, false, true, false, true, kSmWide16W64, 16, kWideRc32, kWideRc32, 8, true},  // q4m QSA q||gate||k||v
    {2048, 2048, 4, 0, true, true, false, true, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m GDN out_proj, QSA o_proj
    // the same lists over the W8A16 export's card (layout 4: int8 g64 GPTQ): the grid and in-work-group forms with the
    // plain read and decode (no magic dequant, 2D read or ordered split at layout 4), 256 GRF for the 16 words a
    // k-group; at 32 and 64 rows linear_rows_wide's row chunk.
    {2048, 6144, 1, 4, false, false, true, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m int8 GDN qkv||z
    {2048, 4608, 2, 4, false, false, true, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m int8 QSA q||gate||k||v
    {2048, 2048, 4, 4, true, false, false, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m int8 out_proj, o_proj (_tp)
    // a tensor-parallel card's shapes (model::tp_card_desc, the folded crossing) at its verify lists'
    // M = 2..4 - each the one-card row's knobs for the per-card cell (linear_step_int4's S / layout, magic dequant, the 2D read
    // where the one-card cell has it); gate||up at linear_step_int4's grid S 8 (its SiLU the S 8 build), the int8 head's
    // vocabulary half in the in-work-group form, as the one-card head's. Built at M = 2..8 (kSmVerify8) -
    // a DFlash drafter's verify rows.
    // Also at the row steps' 16 and 32 rows (kSmTpRows): the int4 rows by linear_rows_wide at 32 (the form of the one-card
    // row), the head 256 GRF from 32 rows.
    {5120, 8192, 1, 1, true, true, false, false, kSmTpPool, 0, kWideRc32},   // qkv||z, a card's heads (the 2x8
                                                                     // work-group, 4,096 sub-groups for linear_step_int4's 512)
    {5120, 7168, 2, 0, false, true, false, true, kSmTpPool, 0, kWideRc32},   // q||k||v
    {5120, 17408, 8, 0, false, true, false, false, kSmTpPool, 0, kWideRc32},   // gate||up, the card's half
    // its 32-row step's gate||up in the 2x8 work-group (one slice, the SiLU's _S1 build): the grid S 8's slices are
    // 8 x 32 x 17408 fp32 a layer, written and read again
    {5120, 17408, 1, 0, true, true, false, false, kSmTpWide32, 0, kWideRc32},
    {3072, 5120, 4, 0, false, true, false, true, kSmTpPool, 0, kWideSwap},   // out_proj, o_proj: the card's K rows
    {8704, 5120, 4, 0, false, true, false, true, kSmTpPool, 0, kWideRc32},   // down
    {5120, 124160, 1, 2, true, false, false, false, kSmTpPool, 32},  // the int8 head's vocabulary half
    // the DFlash drafter's half on a TP card (drafter::kQwen38Tp) at its block's M = 8 - each the
    // one-card drafter row's knobs at the half shape (int8: the in-work-group form; int4 g64 layout 1: the grid
    // split-K the split prep folds); the candidate heads' vocabulary half at its 7 draft rows.
    {5120, 3072, 1, 2, true, false, false, false, kSmDraft8},        // q||k||v (16 q / 4 kv heads)
    {2048, 5120, 1, 2, true, false, false, false, kSmDraft8},        // o (its K rows)
    {5120, 17408, 1, 2, true, false, false, false, kSmDraft8},       // gate||up (the MLP's half)
    {8704, 5120, 1, 2, true, false, false, false, kSmDraft8},        // down (its K rows)
    {5120, 1024, 1, 2, true, false, false, false, kSmDraft8},        // the context's k||v (4 kv heads)
    // the int4 rows also at the batched pass's 32 rows (four blocks under tp), by linear_rows_wide's row chunk, and the 2-bit
    // candidate head's half at its 31 rows at 256 GRF - the one-card batched pass's forms at the half's shapes; also at
    // DSpine's block of 16 and its candidate head's 15 rows (its halves under tp).
    {5120, 3072, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, true, true},
    {2048, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {5120, 17408, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {8704, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, true, true},
    {5120, 1024, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {5120, 124160, 1, 1, false, true, false, false, kSmDraft7},      // the int4 candidate head's half
    {5120, 124160, 1, 3, false, true, false, false, kSmDraft7W15, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // the 2-bit candidate head's half
};

// The row of a shape, or null (that shape keeps linear_step_int4 / linear_step_int8 at every M). int8: layout 2, S 1.
inline constexpr const SmallMTuning* small_m_tuning(unsigned K, unsigned N, unsigned S, unsigned layout) {
  for (const SmallMTuning& t : kSmallMTuning)
    if (t.K == K && t.N == N && t.S == S && t.layout == layout) return &t;
  return nullptr;
}

// Every one-row target list (the plain step and verify(0), one card's or a tp card's, one sequence or a several-request
// server's slot): the shape's row where it is built at M = 1 (kSmPool, kSmTpPool), else null (linear_step_int4 / linear_step_int8) - the
// row lists' form, so a row's bits do not depend on the list that computes it, and a plain greedy run's text is a
// speculative one's (linear_step_int4's out_proj / o_proj and down at one row parted a row from the 2..8-row lists' every ~10
// positions; probe_small_m m1 has them 1.017 / 1.010 a launch against linear_step_int4).
inline constexpr const SmallMTuning* pool_plain_tuning(unsigned K, unsigned N, unsigned S, unsigned layout) {
  const SmallMTuning* t = small_m_tuning(K, N, S, layout);
  return t && (t->mset == kSmPool || t->mset == kSmTpPool || t->mset == kSmVerify16Pool || t->mset == kSmRows16Pool ||
               t->mset == kSmVerify8Pool || t->mset == kSmVerify16PoolW32 || t->mset == kSmVerify16PoolW64 ||
               t->mset == kSmTpPoolW64)
             ? t
             : nullptr;
}

// The output's split-K slices (what the consumer folds): linear_step_int4's S, or 1 under wg.
inline constexpr unsigned gemm_sm_out_s(const SmallMTuning& t) { return t.wg ? 1 : t.S; }

// Work-group size and grid (N / cols, S): grid split-K 4 x 16 columns, wg and ordered 2 x 16 columns x wg_ksl (8)
// slices (ordered: grid y the S slices); cols_sg column sub-groups instead of 4 / 2, nt x 16 columns each.
// the column sub-groups a work-group of linear_rows (not linear_rows_wide): cols_sg, else the form's
inline constexpr unsigned gemm_sm_col_sgs(const SmallMTuning& t) {
  return t.cols_sg ? t.cols_sg : t.wg || t.ordered ? 2 : 4;
}
inline constexpr unsigned gemm_sm_wg_size(const SmallMTuning& t) {
  return 16u * gemm_sm_col_sgs(t) * (t.wg || t.ordered ? t.wg_ksl : 1u);
}
inline constexpr unsigned gemm_sm_cols(const SmallMTuning& t) { return 16u * gemm_sm_col_sgs(t) * t.nt; }
inline constexpr unsigned gemm_sm_grid_y(const SmallMTuning& t) { return t.wg ? 1 : t.S; }

// whether the row runs the ordered split / the 2D read at M (ordered_to)
inline constexpr bool gemm_sm_ordered(unsigned M, const SmallMTuning& t) {
  return t.ordered && (!t.ordered_to || M <= t.ordered_to);
}
inline constexpr bool gemm_sm_blk2d(unsigned M, const SmallMTuning& t) {
  return t.blk2d && (!t.ordered_to || M <= t.ordered_to);
}
inline constexpr unsigned char gemm_sm_wide_arm(unsigned M, const SmallMTuning& t);

// linear_rows_wide's columns a work-group are the form's (16 x 2 or 4); linear_rows's take cols_sg and nt
inline constexpr unsigned gemm_sm_cols(unsigned M, const SmallMTuning& t) {
  if (gemm_sm_wide_arm(M, t)) return t.wg ? 32 : 64;   // linear_rows_wide has no ordered split (its grid split is bitwise it)
  return t.wg || gemm_sm_ordered(M, t) ? gemm_sm_cols(t) : 16u * (t.cols_sg ? t.cols_sg : 4u) * t.nt;
}

// Every row keeps the rules below or the build stops, the error naming the row (its index, K, N, S, layout) and the rule.
inline constexpr bool small_m_table_ok() {
  for (size_t i = 0; i < std::size(kSmallMTuning); ++i) {
    const SmallMTuning& t = kSmallMTuning[i];
    const auto bad = [&](const char* rule) {
      throw std::logic_error("kSmallMTuning[" + decimal(i) + "] (K " + decimal(t.K) + ", N " + decimal(t.N) + ", S " +
                             decimal(t.S) + ", layout " + decimal(t.layout) + "): " + rule);
    };
    // wg writes one slice: only where linear_step_int4's S is 1, Qwen3.8's gate||up (the SiLU has an _S1 build) or a
    // tp card's 16-row out_proj / o_proj (Flash-Next's, q4m's: its crossing sums the one slice)
    if (t.wg && t.S != 1 && !(t.layout == 0 && t.K == 5120 && t.N == 2 * 17408) &&
        !((t.layout == 0 || t.layout == 4) && (t.mset == kSmWide16 || t.mset == kSmWide16W64)))
      bad("wg writes one slice: S 1, Qwen3.8's gate||up or a tp card's 16-row out_proj / o_proj only");
    if (t.layout == 2 && (t.S != 1 || t.magic || t.blk2d)) bad("layout 2 takes S 1, no magic and no 2D read");
    if (t.blk2d && t.layout != 0) bad("the 2D read is layout 0's");
    if (t.K % 64 != 0 || (t.K / 64) % t.S != 0 || (t.wg && (t.K / 64) % t.wg_ksl != 0))
      bad("K's 64-blocks do not split evenly over S (with wg, over wg_ksl)");
    if (t.wg_ksl != 8 && (!(t.wg || t.ordered) || t.wg_ksl == 0 || 32u * t.wg_ksl > 1024))
      bad("a wg_ksl other than 8 needs wg or ordered and is 1..32");
    if (t.ordered && (t.wg || t.layout > 1 || (t.K / 64 / t.S) % t.wg_ksl != 0))
      bad("ordered is not wg, is layout 0 / 1, and splits a slice's 64-blocks evenly over wg_ksl");
    if (t.ordered_to && (!t.ordered || t.S != 1))   // the grid form past it: S 1, the same grid y
      bad("ordered_to needs ordered at S 1");
    if (t.N % gemm_sm_cols(t) != 0) bad("N is not whole work-groups of columns");
    if ((t.wide_32 || t.wide_64) && t.layout > 1 && t.layout != 4) bad("linear_rows_wide is int4 layouts 0 / 1 and the int8 layout 4");
    if (t.layout == 4 && t.magic) bad("layout 4 has no magic dequant (DEQ)");
    // linear/rows.cl's guards: cols_sg / nt the int4 grid and in-work-group forms, wpf layout 1; a whole work-group a WG
    if ((t.cols_sg || t.nt != 1) && ((t.layout > 1 && t.layout != 4) || t.ordered))
      bad("cols_sg / nt are the int4 grid and in-work-group forms' and layout 4's");
    if (t.wpf && (t.layout != 1 || t.ordered)) bad("wpf is layout 1's, not ordered");
    if (t.nt == 0 || gemm_sm_wg_size(t) > 1024) bad("nt is 0 or the work-group is over 1024");
  }
  return true;
}
static_assert(small_m_table_ok(), "kSmallMTuning: a row breaks linear/rows.cl's #error guards or changes a consumer's S");

// linear_rows_M<M>_K<K>_N<N>_S<S>_L<L>[_wg|_ko][_mg][_g256][_b2d][_c<n>][_t<n>][_pf][_xa] (int4; S the OUTPUT's slices,
// the binary's S define) / linear_rows_int8_M<M>_K<K>_N<N>[_wg[<ksl>]][_xa] (int8): every knob is in the name, so a table row CMake does not build is a
// missing file at capture.
// linear_rows_wide_M<M>_K<K>_N<N>_S<S>_L<L>[_wg][_mg][_b2d]_rc32_pf1_g256 | _sw_pf2 | _rc32_u2_sb_pf1_g256 |
// _rc32_ah_u2_sb_pf1 where a row binds the wide form at M.
inline constexpr unsigned char gemm_sm_wide_arm(unsigned M, const SmallMTuning& t) {
  return M == 64 ? t.wide_64 : M == 32 ? t.wide_32 : (unsigned char)kWideNone;
}

// The 2-bit candidate head (layout 3, magic dequant) past 8 rows: its rows' DPAS(a, ones) sums - the same for every
// column - run once by the binary's linear_rows_rowsum entry into a [K / 64][rows] table the column tiles read (linear/rows.cl
// ROWSUM, _rs; bitwise).
inline constexpr bool gemm_sm_rowsum(unsigned M, const SmallMTuning& t) { return t.layout == 3 && t.magic && M > 8; }
inline std::string gemm_sm_variant(unsigned M, const SmallMTuning& t) {
  const std::string mk = "_M" + std::to_string(M) + "_K" + std::to_string(t.K) + "_N" + std::to_string(t.N);
  if (const unsigned char a = gemm_sm_wide_arm(M, t))
    return "linear_rows_wide" + mk + "_S" + std::to_string(gemm_sm_out_s(t)) + "_L" + std::to_string(t.layout) +
           (t.wg ? "_wg" : "") + (t.magic ? "_mg" : "") + (t.blk2d ? "_b2d" : "") +
           (a == kWideRc32    ? "_rc32_pf1_g256"
            : a == kWideRc32U ? "_rc32_u2_sb_pf1_g256"
            : a == kWideRc32H ? "_rc32_ah_u2_sb_pf1"
                              : "_sw_pf2");
  const bool ko = gemm_sm_ordered(M, t);
  const std::string knobs = std::string(t.wg ? "_wg" : "") + (ko ? "_ko" : "") +
                            ((t.wg || ko) && t.wg_ksl != 8 ? std::to_string(t.wg_ksl) : "") +
                            (t.magic ? "_mg" : "") + (t.grf256 || (t.g256_from && M >= t.g256_from) ? "_g256" : "") +
                            (gemm_sm_blk2d(M, t) ? "_b2d" : "") +
                            (t.cols_sg ? "_c" + std::to_string(t.cols_sg) : "") +
                            (t.nt != 1 ? "_t" + std::to_string(t.nt) : "") + (t.wpf ? "_pf" : "") +
                            (t.xa2d ? "_xa" : "") + (gemm_sm_rowsum(M, t) ? "_rs" : "");
  if (t.layout == 2) return "linear_rows_int8" + mk + knobs;
  return "linear_rows" + mk + "_S" + std::to_string(gemm_sm_out_s(t)) + "_L" + std::to_string(t.layout) + knobs;
}

// The M each row is built at (src/kernels/CMakeLists.txt's block; gemm_sm_names_test holds the two
// together): 2..8 and 16 for Qwen3.8's linears and head; the hidden-2048 rows at 2..8,
// Flash-Next's at its verify lists' 2..8 and 16; the DFlash drafter's linears at its block's 8 and its draft heads at 7
inline std::vector<unsigned> gemm_sm_built_m(const SmallMTuning& t) {
  switch (t.mset) {
    case kSmVerify4: return {2, 3, 4};
    case kSmVerify16: return {2, 3, 4, 5, 6, 7, 8, 16};
    case kSmVerify16Pool: return {1, 2, 3, 4, 5, 6, 7, 8, 16};
    case kSmVerify16PoolW32: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32};
    case kSmWide16: return {1, 2, 3, 4, 5, 6, 7, 8, 16};
    case kSmWide16W64: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmVerify16PoolW64: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmTpPoolW64: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmVerify8: return {2, 3, 4, 5, 6, 7, 8};
    case kSmRows16: return {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    case kSmRows16Pool: return {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    case kSmVerify8Pool: return {1, 2, 3, 4, 5, 6, 7, 8};
    case kSmDraft8: return {8};
    case kSmDraft7: return {7};
    case kSmDraft8W: return {8, 32};
    case kSmDraft7W: return {7, 31};
    case kSmDraft8W16: return {8, 16, 32};
    case kSmDraft7W15: return {7, 15, 31};
    case kSmVerify8D31: return {2, 3, 4, 5, 6, 7, 8, 31};
    case kSmVerify8D63: return {2, 3, 4, 5, 6, 7, 8, 15, 31, 63};
    case kSmDraft8W64: return {8, 16, 32, 64};
    case kSmDraft7W63: return {7, 15, 31, 63};
    case kSmTpRows: return {2, 3, 4, 5, 6, 7, 8, 16, 32};
    case kSmTpWide32: return {32};
    case kSmPool: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmTpPool: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32};
    default: return {2, 3, 4, 5, 6, 7, 8, 16, 32, 64};   // 32 / 64: deep verify lists
  }
}

// a build with head/gate.h's extra argument - gate 1 the full head, 2 the candidate pass's kernels.
inline std::string gated_variant(const std::string& v, unsigned gate) { return v + "_gate" + std::to_string(gate); }
inline constexpr const char* gemm_sm_entry(const SmallMTuning& t) { return t.layout == 2 ? "linear_rows_int8" : "linear_rows"; }

// The entry and work-group size of the variant at M rows: linear_rows's, or linear_rows_wide's (the row-chunk shape's work-group
// holds M / 32 chunks of linear_rows's); the grid is linear_rows's at every M (gemm_sm_cols, gemm_sm_grid_y).
inline constexpr const char* gemm_sm_entry(unsigned M, const SmallMTuning& t) {
  return gemm_sm_wide_arm(M, t) ? "linear_rows_wide" : gemm_sm_entry(t);
}
inline constexpr unsigned gemm_sm_wg_size(unsigned M, const SmallMTuning& t) {
  const unsigned char a = gemm_sm_wide_arm(M, t);
  if (a)
    return (t.wg ? 32u * t.wg_ksl : 64) *
           (a == kWideRc32 || a == kWideRc32U || a == kWideRc32H ? M / 32 : 1);
  return t.wg || gemm_sm_ordered(M, t) ? gemm_sm_wg_size(t) : 16u * (t.cols_sg ? t.cols_sg : 4u);
}

// The int4 / int8 linear a capture binds at M rows - the one naming rule the captures and the names tests share: the
// shape's linear_rows, at one row where it is built at M = 1 (pool_plain_tuning), else linear_step_int4.
inline std::string int4_linear_variant(unsigned M, unsigned K, unsigned N, unsigned S, unsigned L) {
  const SmallMTuning* t = M == 1 ? pool_plain_tuning(K, N, S, L) : small_m_tuning(K, N, S, L);
  return t ? gemm_sm_variant(M, *t) : gemv_variant(M, K, N, S, L);
}

// linear_rows's build with the residual norm's finish in the activation load (linear/rows.cl NORM_X): one card's q||k||v at
// one row, the one site where it beats the finish + linear pair: the build normalizes x again in each work-group, an
// ALU cost that grows with the rows. The site then leaves its residual_step_norm out: the x is bitwise
// the finish's, so a list may bind this or the pair at any M.
inline constexpr bool gemm_sm_norm_x(unsigned M, const SmallMTuning& t) {
  return M == 1 && t.K == 5120 && t.layout == 0 && t.mset == kSmPool && t.N == 14336;
}

// qkv||z's build also writes the normed x, which a||b reads next (NORM_X_OUT, _xo); one card's gate||up (the 2x8
// work-group) writes silu(g) x u in place of its slice, so the list leaves residual_step_silu_mul out too (SILU_OUT, _silu).
inline constexpr bool gemm_sm_norm_x_out(const SmallMTuning& t) { return t.N == 16384 || t.N == 8192; }
inline constexpr bool gemm_sm_silu_out(unsigned M, const SmallMTuning& t) {
  return gemm_sm_norm_x(M, t) && t.wg && t.N == 2 * 17408;
}

// <the row's name>_nx<G>[_xo][_silu]: G the fold's sums of squares a row (residual_step_fold's G, DecodeBuffers::kNormGroups)
inline std::string gemm_sm_norm_x_variant(unsigned M, const SmallMTuning& t, unsigned G) {
  return gemm_sm_variant(M, t) + "_nx" + std::to_string(G) + (gemm_sm_norm_x_out(t) ? "_xo" : "") +
         (gemm_sm_silu_out(M, t) ? "_silu" : "");
}
inline std::string int8_linear_variant(unsigned M, unsigned K, unsigned N) {
  const SmallMTuning* t = M == 1 ? pool_plain_tuning(K, N, 1, 2) : small_m_tuning(K, N, 1, 2);
  return t ? gemm_sm_variant(M, *t) : gemv_i8w_variant(M, K, N);
}

// One int4 linear expanded into the bf16 [K][N] scratch (P3's kernel).
// `TRANSPOSED` is 0 on the production path: `gemm_bf16` takes B row-major
// [K][N] with ldb = N, the only orientation the walk asks for (T1 is built for the probe).
inline std::string pf_dequant_variant(unsigned K, unsigned N, unsigned layout,
                                      unsigned transposed = 0) {
  return "linear_unpack_int4_tile_K" + std::to_string(K) + "_N" + std::to_string(N) + "_L" +
         std::to_string(layout) + "_T" + std::to_string(transposed);
}
inline std::string pf_bf16_slab_variant(unsigned K) { return "linear_unpack_bf16_1024_K" + std::to_string(K); }

// The a||b projection, mirroring linear_step_bf16's {COLS_PER_WG 16, KSPLIT 16}
// tiling so that at M = 1 it is BIT-IDENTICAL to the binary record.cc binds.
inline std::string pf_ab_proj_variant(unsigned hidden = kRefHidden) {
  return "linear_prompt_rows_bf16" + hidden_suffix(hidden);
}

// A MoE router and the a||b by the dense GEMM. linear/prompt_rows_bf16_wide.cl's linear_prompt_rows_bf16_wide_slab
// re-lays the tiled bf16 [N][K] weight as linear_prompt_bf16's B [K][P], P = N padded to whole 256-column tiles; the two
// consumers read the GEMM's rows at pitch P: experts/step.cl's experts_step_route built at ROUTER_N = P (decode's binary keeps 272)
// and delta/prompt_conv.cl's delta_prompt_gate at AB_STRIDE = P.
inline unsigned pf_route_slab_pitch(unsigned N) { return (N + 255) / 256 * 256; }
inline std::string pf_route_slab_variant(unsigned K, unsigned N) {
  return "linear_prompt_rows_bf16_wide_slab_K" + std::to_string(K) + "_N" + std::to_string(N) + "_P" +
         std::to_string(pf_route_slab_pitch(N));
}

// the Level Zero prefill GEMM (linear/prompt_bf16.cl) and the slab dequant it pairs with.
// `raster`: the work-groups numbered N-fastest (RASTER=1), untransposed only.
inline std::string pf_gemm_variant(bool transB, bool raster = false) {
  return transB ? "linear_prompt_bf16_T1" : raster ? "linear_prompt_bf16_T0_R" : "linear_prompt_bf16_T0";
}

// The same GEMM with residual_prompt_silu_mul fused into its epilogue.
// Only gate||up is ever launched with it -- the fusion is a statement about that
// linear's INTERLEAVED gate/up column layout, not about the GEMM.
inline std::string pf_gemm_silu_variant(bool raster = false) {
  return raster ? "linear_prompt_bf16_T0_SILU_R" : "linear_prompt_bf16_T0_SILU";
}

// The same GEMM storing C as bf16 (rne of each sum): qkv||z partials (delta_prompt_front / delta_prompt_head _PB).
inline std::string pf_gemm_bf16c_variant(bool raster = false) {
  return raster ? "linear_prompt_bf16_T0_B16_R" : "linear_prompt_bf16_T0_B16";
}

// The same GEMM with Qwen3.8-Flash-Next's up-mix fin in the epilogue (HC_FIN): bf16 x out, the sums never stored, the
// gate read from a table (HC_SIG: one more argument after xn, model::qwen4::q4_hc_sig_table on the device).
// Its work-group is 128 rows (WG_M 128): the grid's M is rows / kPfGemmHcFinM.
inline constexpr unsigned kPfGemmHcFinM = 128;
inline std::string pf_gemm_hcfin_variant(bool raster = false) {
  return raster ? "linear_prompt_bf16_T0_HCFIN_R" : "linear_prompt_bf16_T0_HCFIN";
}

// The raster form at 128 rows a work-group (WG_M 128) whose last column block's work-groups also take the 16 columns
// past N in two more sub-groups (TAIL_ATOM 2): a hyper-connection down's 256 columns and its inject columns, the grid
// (pad(M, 128) / 128, N / 256). Bitwise linear_prompt_bf16_T0_R's sums.
// The same at 64 rows a work-group (WG_M 64) where the 128-row blocks put fewer work-groups than cores on the card (a
// 2048-row chunk: 16 of 32); the same sums.
inline constexpr unsigned kPfGemmTailM = 128;
inline constexpr unsigned pf_gemm_tail_m(unsigned M) { return M / kPfGemmTailM < kBuiltXeCores ? 64 : kPfGemmTailM; }
inline std::string pf_gemm_tail_variant(unsigned wg_m = kPfGemmTailM) {
  return "linear_prompt_bf16_T0_R_M" + std::to_string(wg_m) + "_T2";
}

// The raster form at 64 rows a work-group over every column (Qwen3.8-Flash-Next's 512-column hyper-connection down
// slab where pf_gemm_tail_m picks 64): the same sums.
inline std::string pf_gemm_m64_variant() { return "linear_prompt_bf16_T0_R_M64"; }

// linear_prompt_bf16 for a chunk of few rows (linear/prompt_bf16_short.cl) - NA 8-row blocks x NB 16-column
// atoms a sub-group, SN sub-groups a work-group; bit-identical to linear_prompt_bf16_T0 / linear_prompt_bf16_T0_SILU.
inline std::string pf_gemm_small_variant(unsigned NA, unsigned NB, unsigned SN, bool silu) {
  return "linear_prompt_bf16_short_A" + std::to_string(NA) + "_B" + std::to_string(NB) + "_S" + std::to_string(SN) +
         (silu ? "_SILU" : "");
}

// linear_prompt_bf16_short reading the int4 weights directly (linear/prompt_int4.cl), one launch per
// linear at the weight's layout; bit-identical to the slab walk (linear_unpack_int4_1024 + the above).
inline std::string pf_gemm_q4_variant(unsigned NA, unsigned NB, unsigned SN, unsigned layout, bool silu) {
  return "linear_prompt_int4_A" + std::to_string(NA) + "_B" + std::to_string(NB) + "_S" + std::to_string(SN) + "_L" +
         std::to_string(layout) + (silu ? "_SILU" : "");
}

// Probe controls: NB1 gate/up passes share bf16 X between their launches.
inline std::string pf_gemm_q4_split_variant(unsigned NA, unsigned SN, bool up) {
  return pf_gemm_q4_variant(NA, 1, SN, 0, false) + (up ? "_UP_SILU" : "_GATE");
}
inline std::string pf_gemm_q4_slm_variant(unsigned NA, unsigned SN) {
  return pf_gemm_q4_variant(NA, 1, SN, 0, false) + "_SLM_SILU";
}

// The most rows a GEMM runs as linear_prompt_bf16_short (pf_small_tile).
inline constexpr uint32_t kPfSmallMaxRows = 1024;

// The most rows an int4 linear runs as linear_prompt_int4 (pf_q4_tile) - plain, and with
// gate||up's SiLU epilogue.
inline constexpr uint32_t kPfQ4MaxRows = 384, kPfQ4SiluMaxRows = 320;

// The linear_prompt_bf16_short tile (src/kernels/linear/prompt_bf16_short.cl) an untransposed,
// unbatched GEMM of M rows binds - NA 8-row blocks x NB 16-column atoms a sub-group, SN sub-groups
// a work-group - or null: linear_prompt_bf16's 256 x 256 tile. linear_prompt_bf16 gives a 1024-column slab 4 to 16
// work-groups up to 1024 rows, each walking a whole tile, so a short chunk paid a full chunk's
// GEMM time; the small tiles spread the rows that exist over every core. Bit-identical output
// (the same DPAS chain per accumulator), so the choice is speed only - tools/probe/
// probe_small_chunk.cc's measurement on Qwen3.8's linears. `max_rows` lowers the cut for a caller whose
// linear_prompt_bf16 wins sooner (LFM3's bf16 linears over their whole N).
struct PfSmallTile {
  uint32_t na, nb, sn;
  uint32_t rows() const { return 8 * na; }         // the rows a sub-group (and a work-group) owns
  uint32_t cols() const { return 16 * nb * sn; }   // the columns a work-group owns
};
inline const PfSmallTile* pf_small_tile(uint32_t M, uint32_t max_rows = kPfSmallMaxRows)
  pre(max_rows <= kPfSmallMaxRows) {
  // The fastest tile by row count (each slab's dequant, then its GEMM): A2_B2_S4 to 896 rows, A4_B2_S4 to 1024;
  // above 1024 no tile beats linear_prompt_bf16.
  static constexpr PfSmallTile kTo896{2, 2, 4}, kTo1024{4, 2, 4};
  if (M == 0 || M > max_rows) return nullptr;
  return M <= 896 ? &kTo896 : &kTo1024;
}

// The linear_prompt_int4 tile (src/kernels/linear/prompt_int4.cl) an int4 linear of M rows
// runs as - linear_prompt_bf16_short reading the int4 words and converting them in registers, one launch over
// the weight's whole N, no bf16 slab - or null: the slab walk (linear_unpack_int4_1024, then gemm_l0, per
// 1024 columns). `silu`: gate||up's fused epilogue (paired atoms, NB even, or paired NB1
// sub-groups exchanging gate bf16 through SLM at 193-320 rows). The slab's dequant costs the same
// whatever the rows; the fused kernel converts each weight once per row tile,
// so it wins for few rows only. Bit-identical to the slab walk (the same conversion, the same
// DPAS chain per accumulator), so the choice is speed only - tools/probe/probe_fused_small.cc.
inline const PfSmallTile* pf_q4_tile(uint32_t M, bool silu) {
  // The plain linears take A4_B1_S1 to 32 rows and A8_B1_S2 to 384 (a 64-row
  // tile a sub-group: the conversion repeats once per 64 rows),
  // gate||up's SiLU form A1_B2_S4 to 8 rows and A4_B2_S1 to 192.
  static constexpr PfSmallTile kPlainTo32{4, 1, 1}, kPlain{8, 1, 2}, kSiluTo8{1, 2, 4}, kSilu{4, 2, 1};
  // 193-320 rows: paired A8_B1_S4 sub-groups exchange gate bf16 in
  // SLM, then up folds SiLU into the output, all in one launch, bitwise.
  static constexpr PfSmallTile kSiluSlm{8, 1, 4};
  if (M == 0) return nullptr;
  if (silu) {
    if (M > kPfQ4SiluMaxRows) return nullptr;
    if (M > 192) return &kSiluSlm;
    return M <= 8 ? &kSiluTo8 : &kSilu;
  }
  if (M > kPfQ4MaxRows) return nullptr;
  return M <= 32 ? &kPlainTo32 : &kPlain;
}
inline constexpr unsigned kPfSlabWidth = 1024;   // columns per linear_unpack_int4_1024 / slab GEMM

// `block_store`: the same values stored as 2D block messages (BLOCK_STORE=1).
inline std::string pf_dequant_slab_variant(unsigned K, unsigned N, unsigned layout, bool block_store = false) {
  return "linear_unpack_int4_1024_K" + std::to_string(K) + "_N" + std::to_string(N) + "_L" +
         std::to_string(layout) + (block_store ? "_BS" : "");
}

// the int8 prefill linears (linear/prompt_int8.cl).
inline std::string pf_quant_had_variant(unsigned K) { return "linear_prompt_int8_quant_K" + std::to_string(K); }
inline std::string pf_requant_rot_variant(unsigned layout, bool padded = false) {
  return "linear_prompt_int8_requant_L" + std::to_string(layout) + (padded ? "_PAD" : "");
}
inline std::string pf_gemm_i8_variant(bool silu, bool resid = false) {
  return silu ? "linear_prompt_int8_SILU" : resid ? "linear_prompt_int8_RES" : "linear_prompt_int8";
}

// linear_prompt_int8's work-group columns (its I8_WIDE tile, 256 x 256): grid (M / 256, N / kPfGemmI8WgN).
inline constexpr unsigned kPfGemmI8WgN = 256;

// The same GEMM in 128-row work-groups with every weight column prefetched (linear_prompt_int8_M128[_B16|_RES|_SILU]: I8_WG_M
// 128, I8_B_PF_ALL; the same int32 sums in the same order, so the 256-row form's bytes): `v` a linear_prompt_int8 binary.
inline std::string pf_gemm_i8_m128_variant(const std::string& v) { return "linear_prompt_int8_M128" + v.substr(sizeof "linear_prompt_int8" - 1); }

// The 128-row form over groups of 8 row blocks (linear_prompt_int8_M128_RG8[_SILU]: I8_RASTER_G 8; the same sums): a launch
// over more than the 8 column blocks a wave holds in a row block (d1-Omni-2B's one launch over N).
inline std::string pf_gemm_i8_m128_rg8_variant(const std::string& v) { return "linear_prompt_int8_M128_RG8" + v.substr(sizeof "linear_prompt_int8" - 1); }

// linear_prompt_int8's work-group rows (128: pf_gemm_i8_m128_variant, grid Mp / 128) for a linear of rotated K `Kq` and N
// columns at `Mp` rows (a multiple of 256): 128 at the linears and row counts where tools/probe/probe_i8_tile timed it
// at least 0.5 % under the 256-row form (card 0, 7 interleaved rounds, medians, the walk's slabs and the linear's own
// epilogue, every multiple of 256 rows up to 16384; a shape two linears share: where both were faster), else 256.
// Bit i of a mask is Mp = 256 (i + 1).
inline unsigned pf_gemm_i8_wg_m(unsigned Kq, unsigned N, unsigned Mp) {
  struct Row {
    unsigned K, N;
    unsigned long long rows;
  };
  static constexpr Row kM128[] = {
      // q4 Qwen4-35B-A3B, fn Qwen3.8-Flash-Next, q38 Qwen3.8-27B, ink Inkling, d1 d1-Omni-2B (card 1); tp: a
      // tensor-parallel card's half
      {2048, 12288, 0xfffffefdba48326full},   // q4.qkvz
      {4096, 2048, 0xffffff3efcf80c0full},   // q4.gdn_out / q4.o
      {2048, 9216, 0xfffffffff7dfbeefull},   // q4.qkvg
      {2048, 6144, 0xfffffffa48fc7f6full},   // q4tp.qkvz
      {2048, 2048, 0xfffffdbfe6fc7e0full},   // q4tp.gdn_out / q4tp.o
      {2048, 4608, 0xffffffffffbbfdffull},   // q4tp.qkvg
      {3072, 16384, 0xfffbfff7bffe7fafull},   // fn.qkvz
      {6144, 2560, 0xffffffff7fff7cffull},   // fn.gdn_out / fn.o
      {3072, 13312, 0xabfffffffffffdafull},   // fn.qkvg
      {3072, 8192, 0xfffffffffdff7befull},   // fntp.qkvz
      {3072, 2560, 0xfffffffdbfde76ffull},   // fntp.gdn_out / fntp.o
      {3072, 6656, 0xfffffffffffffeffull},   // fntp.qkvg
      {5120, 16384, 0xffffffffffb3ff5full},   // q38.qkvz
      {6144, 5120, 0xfffffffff37b766full},   // q38.out / q38.o
      {5120, 14336, 0xfffffffffdfeffc3ull},   // q38.qkv
      {5120, 34816, 0xffffbf000004768bull},   // q38.gate_up
      {17408, 5120, 0x001e00017200308full},   // q38.down
      {5120, 8192, 0xffffeeefff7ffe6full},   // q38tp.qkvz
      {3072, 5120, 0xffffffffffffff73ull},   // q38tp.out / q38tp.o
      {5120, 7168, 0xfffffffffffff9efull},   // q38tp.qkv
      {5120, 17408, 0x0101413bff9f736full},   // q38tp.gate_up
      {9216, 5120, 0x7fff290f7f7ffb0full},   // q38tp.down
      {2304, 3072, 0xfffffffffdfea481ull},   // ink.wq / ink.gate
      {2304, 1024, 0xfffffbffa37fcf0full},   // ink.wk / ink.wv
      {3072, 2304, 0xf7f7ef489d058409ull},   // ink.wo
      {2304, 384, 0xbf3b91c7ffff80ffull},   // ink.wr
      {2304, 1536, 0xffffffffcf888483ull},   // inktp.wq / inktp.gate
      {2304, 512, 0xfc3f907fffff00ffull},   // inktp.wk / inktp.wv
      {1536, 2304, 0xfffffffff1d7ac11ull},   // inktp.wo
      {2304, 192, 0xf9ffffffc000ffffull},   // inktp.wr
      {8192, 2048, 0x15fc2bffffff3173ull},   // d1.w2
  };
  if (Mp == 0 || Mp % 256 != 0 || Mp > 256u * 64u) return 256;
  for (const Row& r : kM128)
    if (r.K == Kq && r.N == N) return (r.rows >> (Mp / 256 - 1)) & 1u ? 128 : 256;
  return 256;
}

// --- a mixture-of-experts model's prefill (Qwen4-35B-A3B, Flash-Next, Inkling 2 Mini) ---
// The router || shared-gate GEMV over the chunk: linear/prompt_rows_bf16.cl (entry `linear_prompt_rows_bf16`) at
// K = hidden, N = MoeDesc::router_n(), the {16, 16} tiling decode's linear_step_bf16 binds there,
// so each row is bit-identical to decode's router GEMV (linear/prompt_rows_bf16.cl's header).
inline std::string pf_moe_router_variant(unsigned hidden, unsigned router_n) {
  return "linear_prompt_rows_bf16_K" + std::to_string(hidden) + "_N" + std::to_string(router_n);
}

// The split-K S a tp card's gate||up (its shape's `s`) is looked up and bound at in a list of M rows: 1 at the 32-row
// step (its kSmallMTuning row in the 2x8 work-group, the SiLU's _S1 build), else the shape's; the shape's at every M
// under --deterministic (`one_form`: the 32-row step's rows then sum as every other list's).
inline unsigned tp_gate_up_s(unsigned M, unsigned s, bool one_form = false) {
  return M == cards::kTpWideMRows && !one_form ? 1 : s;
}

// a row-parallel linear of the folded crossing with cards_step_send as its tail (linear/step_int4.cl / linear/rows.cl TP_FOLD_SEND,
// cards/fold_send.h): its linear_step_int4 / linear_rows variant name + this suffix, arguments (w, scales, x, out, peer_land, send_ctr,
// own). Its arrival counters follow the send's call counters: tp::Layout::fold_g words more in send_ctr (TP_FOLD_G is
// the layout's fold_g, 20).
inline std::string tp_fold_send_variant(const std::string& linear, bool gemm_sm) {
  return linear + (gemm_sm ? "_tf" : "_TF");
}

// A tp card's out_proj / o_proj at every M (the plain step, the verify lists, the 8- and 16-row lists): its linear_rows row
// (kSmWide16, the in-work-group split-K: one slice) with the send as its tail (linear/rows.cl GEMV_TP_SEND, TP_MROWS 16: a
// 16-row landing), linear_rows(w, scales, x, out, peer_land, send_ctr); a chunk is a work-group's 32 columns,
// cards::kTpWideOutChunks a row; cards::tp_wide_sum_variant sums the one slice of each card.
inline std::string tp_wide_out_variant(unsigned K, unsigned M = 16, const ShapeSet& sh = kFlashNext, unsigned layout = 0) {
  return gemm_sm_variant(M, *small_m_tuning(K, sh.hidden, cards::kTpOutS, layout)) + "_tp";
}
inline std::string bf16_variant(unsigned K, unsigned N) { return gemv_bf16_variant(1, K, N, gemv_bf16_tiling(N)); }

// The indexer's index_qk_proj: 2560 -> 640 at 4 heads, -> 1152 at 8.
inline std::string idx_variant(const ShapeSet& s = kFlashNext) { return bf16_variant(s.hidden, s.idx_n()); }
inline std::string router_variant(const ShapeSet& sh = kFlashNext) { return bf16_variant(sh.hidden, router_n(sh)); }
inline std::string ab_variant(const ShapeSet& sh = kFlashNext) { return bf16_variant(sh.hidden, kAbN); }
inline std::string ple_kv_variant(const ShapeSet& sh = kFlashNext) { return bf16_variant(sh.ple_e(), sh.ple_kv_n()); }
inline std::string lm_head_variant(bool int8, const ShapeSet& sh = kFlashNext) {
  return int8 ? gemv_i8w_variant(1, sh.hidden, sh.vocab) : bf16_variant(sh.hidden, sh.vocab);
}

// The dense arms (model::Qwen4ExpDesc's {S, layout}: int4 layout 0 qkv||z S 1, q||gate||k||v S 2 PROVISIONAL, out / o
// S 8; the MTP head's QSA layer: bf16 tiles).
inline std::string qkvg_variant(bool int4, unsigned S = 2, const ShapeSet& sh = kFlashNext) {
  return int4 ? gemv_variant(1, sh.hidden, sh.qkvg_n(), S, 0) : bf16_variant(sh.hidden, sh.qkvg_n());
}
inline std::string out_variant(bool int4, unsigned S = 8, const ShapeSet& sh = kFlashNext) {   // out_proj / o_proj: 6144 x 2560
  return int4 ? gemv_variant(1, sh.z_n(), sh.hidden, S, 0) : bf16_variant(sh.z_n(), sh.hidden);
}
inline constexpr unsigned kPfDequantWg = 16;

// linear/unpack_bf16.cl's bf16 slab at this family's shapes (its entry point keeps the name linear_unpack_bf16).
inline std::string pf_bf16_slab_shape_variant(unsigned K, unsigned N) {
  return "linear_unpack_bf16_K" + std::to_string(K) + "_N" + std::to_string(N);
}

// The int4 (layout 0) slabs: whole 1024-column slabs through linear/unpack_int4_1024.cl (qkv||z, q||gate||k||v), a
// zero-padded tail through linear/unpack_int4.cl (out_proj / o_proj: 2560 = 1024 + 1024 + 512).
inline bool pf_int4_slab_tail(unsigned N) { return N % kPfSlab != 0; }

// a chunk wider than kPfC rows (`wide`) dequantises the whole slabs with the block-store form (_BS) and runs
// linear_prompt_bf16_T0_R (the N-fastest order) - Qwen3.8's wide-chunk pair, both bit-identical to the plain pair.
inline std::string pf_int4_slab_variant(unsigned K, unsigned N, bool wide = false, unsigned layout = 0) {
  return pf_int4_slab_tail(N) ? "linear_unpack_int4_K" + std::to_string(K) + "_N" + std::to_string(N) + (layout ? "_L4" : "")
                              : pf_dequant_slab_variant(K, N, layout, wide);
}
inline std::string pf_ab_variant(const ShapeSet& sh = kFlashNext) { return pf_ab_proj_variant(sh.hidden); }        // linear_prompt_rows_bf16_D2560
inline std::string pf_router_variant(const ShapeSet& sh = kFlashNext) { return pf_moe_router_variant(sh.hidden, router_n(sh)); }

// MoE-model prefill what the walk binds for the router and a||b now - their weights re-laid as
// linear_prompt_bf16_T0's B slabs each chunk, the GEMM's rows at pitch P read by experts_step_table_route (ROUTE_LN = P) and delta_prompt_gate
// (AB_STRIDE = P). The two GEMVs above stay for the kernel tests' decode-row references.
inline constexpr unsigned kPfRouterPitch = 768, kPfAbPitch = 256;   // pf_route_slab_pitch(528 / 128)
inline std::string pf_router_slab_variant(const ShapeSet& sh = kFlashNext) {
  return pf_route_slab_variant(sh.hidden, router_n(sh));
}
inline std::string pf_ab_slab_variant(const ShapeSet& sh = kFlashNext) { return pf_route_slab_variant(sh.hidden, 128); }

// The 16-row lists (kWideRows) bind their bf16 GEMVs as ROWG groups on linear/step_bf16.cl's scalar chain (every row bitwise
// the 16-row build's), G rows a group so a launch holds about 64 work-groups: Qwen4-35B-A3B a||b 2 rows a group, the
// router 4, the indexer and q||k||v 8; Flash-Next a||b 2, the router and the indexer 8. src/kernels/CMakeLists.txt's
// add_gemv_bf16_rowg holds the rule too.
// `_RGS`: ROWG on the scalar chain (gemv_bf16_variant's `_RG` builds are Qwen3.8's, on the DPAS).
inline constexpr unsigned bf16_rowg_rows(unsigned N) {
  const unsigned wgs = N / gemv_bf16_tiling(N).cols;
  return wgs <= 8 ? 2 : wgs <= 20 ? 4 : 8;
}

// A tp card's 32- and 64-row lists run the same groups (grid (M / G, N / cols)).
inline std::string bf16_m_variant(unsigned M, unsigned K, unsigned N) {
  return M == 16 || M == 32 || M == 64 ? gemv_bf16_variant(bf16_rowg_rows(N), K, N, gemv_bf16_tiling(N)) + "_RGS"
                 : gemv_bf16_variant(M, K, N, gemv_bf16_tiling(N));
}

// a||b at M rows: one card's even lists from 4 rows run it as the 16-row lists' row groups (the _RGS build at
// bf16_rowg_rows(kAbN) rows, grid (M / rows, column tiles)) - more sub-groups on the same per-row chains, every row
// bitwise the M-row build's; tp's 2..8-row lists keep the M-row build.
inline bool ab_rowg(unsigned M) { return M >= 4 && M % bf16_rowg_rows(kAbN) == 0; }
inline std::string ab_m_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return bf16_m_variant(ab_rowg(M) ? 16 : M, sh.hidden, kAbN);
}
inline std::string fc_variant(unsigned M, const ShapeSet& sh = kFlashNext) {   // linear_step_bf16_M<M>_K2560_N2560
  return bf16_m_variant(M, sh.hidden, sh.hidden);
}

// The dense / head linears at M rows (M = 1 helpers above are these at M = 1). The int4 / int8 forms
// by int4_linear_variant's rule.
inline std::string qkvz_m_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return int4_linear_variant(M, sh.hidden, sh.qkvz_n(), 1, 0);
}
inline std::string qkvg_m_variant(unsigned M, bool int4, const ShapeSet& sh = kFlashNext) {
  return int4 ? int4_linear_variant(M, sh.hidden, sh.qkvg_n(), 2, 0) : bf16_m_variant(M, sh.hidden, sh.qkvg_n());
}
inline std::string out_m_variant(unsigned M, const ShapeSet& sh = kFlashNext) {
  return int4_linear_variant(M, sh.z_n(), sh.hidden, 8, 0);
}
inline std::string lm_head_m_variant(unsigned M, bool int8, const ShapeSet& sh = kFlashNext) {
  return int8 ? int8_linear_variant(M, sh.hidden, sh.vocab) : bf16_m_variant(M, sh.hidden, sh.vocab);
}

// A tp card's int8 head half at M rows: linear_rows_int8 at every M (kSmallMTuning's row; the plain step's too, so its
// logits rows are the verify lists').
inline std::string tp_head_variant(unsigned M, unsigned hidden, unsigned vocab) {
  return gemm_sm_variant(M, *small_m_tuning(hidden, vocab, 1, 2));
}
inline std::string int8_rows(unsigned m, unsigned k, unsigned n) {
  return int8_linear_variant(m, k, n);   // one row: linear_rows where its row is built at M 1
}

// o_proj at one row on linear_rows's in-work-group K split (36 column work-groups alone read at ~290 GB/s), the output
// convolution and partial sum in its epilogue (linear/rows.cl INK_ATTN_POST): 256 work-items, grid N / 32.
inline std::string o_proj_conv() { return name("attn_post"); }

// The same at a row step's 2..16 rows (INK_ATTN_POST with the row table: a row's convolution over its run's earlier
// rows and its request's history, the one-row build's values): the row table and the histories' stride after `next`.
inline std::string o_proj_conv_rows(unsigned m) { return name("attn_post_rows", {m}); }
inline constexpr unsigned kTapColumns = 64;   // the full visits' k / v tap projections (linear_step_int8 at every width)
inline constexpr unsigned kTapKSplit = 16;    // their verify rows' K split (linear_step_int8 GEMV_KSPLIT, M > 1)
inline std::string qkv_relative(unsigned m) { return name("qkv", {m}); }

// The down projection (K 4608, N 64): a 16-column tile a work-group, K in 16 slices (256 work-items, grid N / 16);
// the up projection: linear_step_bf16's 64 columns a work-group.
inline constexpr GemvBf16Tiling kControllerDown{16, 16};
inline std::string controller(unsigned m, bool down) {
  const GemvBf16Tiling t = down ? kControllerDown : GemvBf16Tiling{64, 1};
  return name("controller", {m, down, t.cols, t.ksplit});
}

// The bf16 linears (the drafter's): outputs up to 3072 wide split K in 16 slices (a 16-column tile a work-group), so
// the launch has the work-groups to keep memory busy; the 9216-wide gate / up keep linear_step_bf16's 64 columns.
inline constexpr GemvBf16Tiling bf16_tiling(unsigned n) {
  return n <= 3072 ? GemvBf16Tiling{16, 16} : GemvBf16Tiling{64, 1};
}
inline std::string bf16_linear(unsigned m, unsigned k, unsigned n) { return gemv_bf16_variant(m, k, n, bf16_tiling(n)); }
inline std::string markov_linear() { return bf16_linear(1, 2 * (InklingDesc::markov_rank + InklingDesc::hidden), 3 * InklingDesc::markov_rank); }
inline std::string tp_qkv_relative(unsigned m) { return name("tp_qkv", {m}); }
inline std::string tp_o_proj(unsigned m) { return name("tp_o_proj", {m}); }
inline constexpr std::string_view kTpDraftHead = variant(kVariants, "tp_draft_head");
inline constexpr std::string_view kTpDraftFold = variant(kVariants, "tp_draft_fold");
inline std::string quant_fma_variant(unsigned K) { return name("quant", {K}); }

}  // namespace kernels::linear
