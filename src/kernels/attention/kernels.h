#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "kernels/attention/variants.h"
#include "kernels/kernels.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"

// The names of this folder's kernels (attention/) and the shapes their launches take.
namespace kernels::attention {

// The decode-attention trio (src/kernels/attention/step.cl), the 16 full-attention
// layers. `attention_step_prep` runs a grid of (28, M) - 24 q-heads then 4 kv-heads - and
// indexes the KV caches by absolute position, so `M` is its whole variant
// space. `attention_step` (grid (4 kv-heads, max_len/BLOCK blocks)) and
// `attention_step_reduce` (grid (24, M)) additionally bake `MAXLEN` **and** `BLOCK`,
// because `attn_part` is strided `[24][MAXLEN/BLOCK][M][258]` and the stride
// has to be a compile-time constant; the grid itself is set at capture from
// `buffers.max_len`, which must therefore equal the `MAXLEN` of the variant
// bound to it.
//
// `BLOCK` is in the name - `attention_step_M1_L16384_B64` - for the reason
// `residual_step_fold`'s `G` is: it is the ONE number the host and the device must
// agree on that neither can check against the other. The host's copy is
// `model::q38::DecodeBuffers::kAttnBlock`, and it sizes `attn_part` and sets the
// grid; the device's is `-DATTN_BLOCK` in src/kernels/CMakeLists.txt. Putting
// it in the name turns a disagreement into "no such binary" at capture instead
// of a buffer strided one way and written another. The block cut from 256 to 64 moved
// it from 256 to 64 and is why it is a parameter at all.
// `mr`: the M-RoPE build (`_MR`, -DMROPE, attention/mrope.h): the target's attention writer, roped at p + Control::rope_shift
// (the row table's shift with the `_ROWS` builds) - the Qwen family's images. Every binary a model with a tower binds
// for the target's layers is this one; the MTP head's (`_S1`) and the plain name are index positions.
inline std::string attn_prep_variant(unsigned M, unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads,
                                     bool mr = false) {
  return "attention_step_prep_M" + std::to_string(M) + fa_suffix(q, kv) + (mr ? "_MR" : "");
}
inline std::string attn_decode_variant(unsigned M, unsigned MAXLEN, unsigned BLOCK,
                                       unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_step_M" + std::to_string(M) + "_L" + std::to_string(MAXLEN) + "_B" +
         std::to_string(BLOCK) + fa_suffix(q, kv);
}
inline std::string attn_reduce_variant(unsigned M, unsigned MAXLEN, unsigned BLOCK,
                                       unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_step_reduce_M" + std::to_string(M) + "_L" + std::to_string(MAXLEN) + "_B" +
         std::to_string(BLOCK) + fa_suffix(q, kv);
}

// decode attention v2 (src/kernels/attention/step_walk.cl) - `attention_step_walk`
// and `attention_step_walk_reduce` in ONE binary per M. No MAXLEN: the grid is (4, T) and
// `attn_part` is strided [24][T][M][258] whatever max_len is. `T` (work-groups per kv
// head, the stride target) is in the name for the reason `B` is above: the host's copy
// is `model::q38::DecodeScratch::kAttnV2Blocks`, the device's `-DTGT`.
inline std::string attn_v2_variant(unsigned M, unsigned T, unsigned q = kRefFaQHeads,
                                   unsigned kv = kRefFaKvHeads) {
  return "attention_step_walk_M" + std::to_string(M) + "_T" + std::to_string(T) + fa_suffix(q, kv);
}
inline std::string attn_prep_s1_variant(unsigned M, unsigned q = kRefFaQHeads,
                                        unsigned kv = kRefFaKvHeads) {
  return attn_prep_variant(M, q, kv) + "_S1";
}

// `--kv-cache int8`, src/kernels/attention/cache_int8.cl: the int8 KV cache's writer and
// decode reader, each the `_KV8` twin of the bf16 binary it replaces - same grid, two
// more arguments (the K and V scales). Additive: no existing binary's name or command
// line moves, and a bf16 engine binds none of these.
inline std::string attn_prep_kv8_variant(unsigned M, unsigned q = kRefFaQHeads,
                                         unsigned kv = kRefFaKvHeads, bool mr = false) {
  return attn_prep_variant(M, q, kv, mr) + "_KV8";
}
inline std::string attn_prep_s1_kv8_variant(unsigned M, unsigned q = kRefFaQHeads,
                                            unsigned kv = kRefFaKvHeads) {
  return attn_prep_s1_variant(M, q, kv) + "_KV8";
}
inline std::string attn_v2_kv8_variant(unsigned M, unsigned T, unsigned q = kRefFaQHeads,
                                       unsigned kv = kRefFaKvHeads) {
  return attn_v2_variant(M, T, q, kv) + "_KV8";
}

// src/kernels/attention/rows.cl: the verify attention on DPAS - entry
// `attention_rows` (`attention_rows_kv8` in the `_KV8` binary) - writing v2's partials, so
// the reduce stays attn_v2_variant(M, T)'s (or attn_v2_kv8_variant's) attention_step_walk_reduce[_kv8].
// Built at Qwen3.8's heads only (fa_suffix is empty there); M = 2..8 bf16 and int8, and M = 1 at the pool's key
// blocks (model/qwen38/verify_attn.h, kPoolAttnBlocks: a several-request server's plain step).
// The work-groups a block's key slices run over (attention/rows.cl SLICE_WG): 2 for a tp card's 8-row line at 8
// key blocks, whose 2 kv heads x 8 blocks are 16 work-groups for the card's 32 Xe cores; the binary's second entry
// attention_rows_slice_merge(ctrl, attn_part), grid (q heads, blocks), adds the second work-group's slices to the
// partials before the reduce, so the partials are the one-work-group build's bit for bit. 1 everywhere else (one
// card's 4 kv heads x 8 blocks fill its cores).
inline constexpr unsigned attn_verify_slice_wgs(unsigned M, unsigned T, unsigned q, unsigned kv) {
  return M == 8 && T == 8 && q == 12 && kv == 2 ? 2 : 1;
}
inline std::string attn_verify_dpas_variant(unsigned M, unsigned T, bool kv8, unsigned q = kRefFaQHeads,
                                            unsigned kv = kRefFaKvHeads) {
  const unsigned sw = attn_verify_slice_wgs(M, T, q, kv);
  return "attention_rows_M" + std::to_string(M) + "_T" + std::to_string(T) + fa_suffix(q, kv) +
         (kv8 ? "_KV8" : "") + (sw > 1 ? "_SW" + std::to_string(sw) : "");
}

// A draft tree in the one-card 16-row tap list (src/kernels/drafter/tree_desc.h): the attention's and attention_step_prep's TREE builds,
// the same arguments as the one form's attn_verify_dpas_variant(16, 8, false) (the 8-row line in row chunks of 8, at
// model::q38::kPoolAttnBlocks) / attn_prep_variant(16), which they equal on a chain. Unpaged: one sequence. The attention
// takes a sixth argument, `tfix` (attn_tree_fix_bytes), and its binary a second entry, attention_rows_tree_pv(ctrl, kv_v,
// tfix, attn_part), grid (32, 24) - the rows off the top-1 chain - launched between it and the reduce.
inline std::string attn_verify_dpas_tree_variant() { return attn_verify_dpas_variant(16, 8, false) + "_TREE"; }

// tfix at up to 8 key slices: per (24 q heads, 16 rows, 2 block slots, slice) a row's O and maximum (fp32), per (q head,
// 2 chunks, 2 row groups, 2 block slots, slice) the list tile's P (bf16 [4][8][16])
inline constexpr size_t attn_tree_fix_bytes() { return size_t(24) * 16 * 2 * 8 * (256 + 1) * 4 + size_t(24) * 8 * 8 * 1024; }
inline std::string attn_prep_tree_variant() { return attn_prep_variant(16) + "_TREE"; }

// the tree list's reduce: attn_v2_variant(16, 8)'s attention_step_walk_reduce alone (no attention_step_walk in it)
inline std::string attn_v2_tree_variant() { return attn_v2_variant(16, 8) + "_TREE"; }

// The rows of one work-group's chunk where a list's DPAS attention runs in row chunks (attention/rows.cl, RCHUNK):
// 16 at groups of 6 heads (Qwen3.8's deep lists).
inline constexpr unsigned attn_verify_chunk_rows(unsigned, unsigned) { return 16; }

// So are the prompt pass's flash attention over int8 K/V rows and the split one, and at a tensor-parallel card's half.
inline constexpr bool split_flash_built(unsigned q_heads, unsigned kv_heads) {
  return (q_heads == 24 && kv_heads == 4) || (q_heads == 12 && kv_heads == 2);
}
inline std::string pf_attn_prep_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_prep" + fa_suffix(q, kv);
}

// Every prompt-pass writer (attention/prompt_prep.cl, attention/cache_int8.cl PF = 1) runs one sub-group a (head, row): its work-group size,
// grid (q-heads + kv-heads, C) unchanged.
constexpr unsigned kPfPrepWg = 16;

// The kv8 gate (attention/cache_int8.cl KV8_GATE) likewise: one sub-group a (head, row), grid (q-heads, C) unchanged.
constexpr unsigned kPfGateWg = 16;

// The bf16-`attn_q` build of the SAME source, bound by the composed
// attention path. It writes no `attn_gate`: `attention_prompt_gate` reads
// the gate columns straight out of `qkv_partials`.
// `mr` (here and on the int8-KV writers below): the M-RoPE build (`_MR`, -DMROPE_ROWS, attention/mrope.h): a last argument holds
// the chunk's (t, h, w) rotary positions (model::qwen_vision::ChunkRows) - what the target's prompt pass binds; the MTP
// head's kv-only writer keeps index positions.
inline std::string pf_attn_prep_q16_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads, bool mr = false) {
  return "attention_prompt_prep_q16" + fa_suffix(q, kv) + (mr ? "_MR" : "");
}

// the same build over the kv heads only (KV_ONLY, grid (kv-heads, C)) - its name after kv_paged's suffix.
inline std::string kv_only(const std::string& variant) { return variant + "_KVO"; }

// The composed path's own two kernels, one binary: `attention_prompt_composed_softmax` (the
// causal row softmax between the QK^T and PV GEMMs) and `attention_prompt_gate` (the
// output gate that lived in decode's `attention_step_reduce`).
inline std::string pf_attn_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_composed" + fa_suffix(q, kv);
}

// the fused flash attention (pfa_KT64_R16_H6_Q0), the default prefill
// attention on the L0 backends; the composed path above is the tests' reference.
// It bakes HPW = 6, the GQA group (q-heads per kv-head), so it carries the FA suffix.
inline std::string pf_flash_attn_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt" + fa_suffix(q, kv);
}

// The same source's PAIR form (bitwise the above): two sub-groups share 16 rows of a head, kPfFlashPairHeads heads a
// work-group; built at Qwen3.8's 24 / 4 (the TP card keeps attention_prompt); grid
// (ceil(C / kPfFlashPairRows), kv-heads, GQA / kPfFlashPairHeads).
constexpr unsigned kPfFlashPairRows = 16;
constexpr unsigned kPfFlashPairHeads = 2;
inline std::string pf_flash_attn_pair_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_pair" + fa_suffix(q, kv);
}

// `--kv-cache int8`, src/kernels/attention/cache_int8.cl: the prefill path over the int8 KV
// cache - the writer (attention_prompt_prep_q16's chain, then rotate and quantise), the flash
// attention reading int8 + scales, and the gate that un-rotates first. Additive.
inline std::string pf_attn_prep_kv8_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads, bool mr = false) {
  return "attention_prompt_prep_kv8" + fa_suffix(q, kv) + (mr ? "_MR" : "");
}
inline std::string pf_flash_attn_kv8_variant(unsigned q = kRefFaQHeads,
                                             unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8" + fa_suffix(q, kv);
}
inline std::string pf_attn_gate_kv8_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_gate_kv8" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_raw_variant(unsigned q = kRefFaQHeads,
                                                 unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8_raw" + fa_suffix(q, kv);
}

// ... its pair form (attention/cache_int8.cl KV8_PAIR, bitwise the above): kPfFlashPairRows rows, kPfFlashPairHeads heads a work-group;
// built at Qwen3.8's 24 / 4 (the TP card keeps the above); grid
// (ceil(C / kPfFlashPairRows), kv-heads, GQA / kPfFlashPairHeads).
inline std::string pf_flash_attn_kv8_raw_pair_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8_raw_pair" + fa_suffix(q, kv);
}

// the int8 prompt pass, attention/cache_int8.cl KV8_I8S: the writer with int8 q and fp32 q scales, and the pair (with its attention_cache_widen)
// scoring by int8 DPAS; at Qwen3.8's 24 / 4 and the tensor-parallel card's 12 / 2.
inline std::string pf_attn_prep_kv8_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads,
                                                bool mr = false) {
  return "attention_prompt_prep_kv8_I8S" + fa_suffix(q, kv) + (mr ? "_MR" : "");
}
inline std::string pf_flash_attn_kv8_raw_pair_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8_raw_pair_I8S" + fa_suffix(q, kv);
}

// The split-K forms for short chunks deep in the cache (attention/prompt.cl SPLIT,
// attention/cache_int8.cl KV8_SPLIT) and the merge that folds their spans into pf_o (FLASH_MERGE).
inline std::string pf_flash_attn_split_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_split" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_split_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8_split" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_raw_split_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8_raw_split" + fa_suffix(q, kv);
}
inline std::string pf_flash_merge_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_merge" + fa_suffix(q, kv);
}

// The span-fold build (attention/prompt_fold.h, -DFOLD=1) of a flash variant above - the r8, pair, split and merge
// forms, paged or not: fixed absolute key spans and one fold, so a row's output is the same in every chunk. Its name
// after every other suffix (kv_paged's too). The walks take `span` after `rows`, the merge `pos, span` after `nsp`.
inline std::string span_fold(const std::string& variant) { return variant + "_FOLD"; }

// The split forms scoring by int8 DPAS as the int8-score pair does (attention/cache_int8.cl KV8_I8S with KV8_SPLIT; span-fold builds
// only): the short chunk of an int8 prompt pass, in place and over attention_cache_widen's rows (K kept int8).
inline std::string pf_flash_attn_kv8_split_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8_split_I8S" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_raw_split_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attention_prompt_kv8_raw_split_I8S" + fa_suffix(q, kv);
}

// the 16- and 32-row lists' attention - attention/rows.cl's M 8 line (BATCH_ROWS: a run a
// work-group's grid dimension 2) writing the partials of attn_v2_rows_variant(8, ...)'s groups for its reduce. Paged
// only (kv_paged's _PG suffix after it).
inline std::string attn_verify_dpas_rows_variant(unsigned T, bool kv8, unsigned q = kRefFaQHeads,
                                                 unsigned kv = kRefFaKvHeads) {
  return "attention_rows_M8_T" + std::to_string(T) + fa_suffix(q, kv) + (kv8 ? "_KV8" : "") + "_ROWS";
}

// attention/step.cl's attention_step_prep (`s1`: the MTP head's QKV_S = 1 build) and attention/cache_int8.cl's writer (`kv8`), row builds.
// `mr`: the M-RoPE build (never the MTP head's: it keeps index positions).
inline std::string attn_prep_rows_variant(unsigned M, bool s1, bool kv8, unsigned q = kRefFaQHeads,
                                          unsigned kv = kRefFaKvHeads, bool mr = false) {
  return "attention_step_prep_M" + std::to_string(M) + fa_suffix(q, kv) + (mr ? "_MR" : "") + (s1 ? "_S1" : "") +
         (kv8 ? "_KV8" : "") + "_ROWS";
}

// attention/step_walk.cl's pair (or attention/cache_int8.cl's KV8_DEC twin), row builds: groups are a slot's rows of one stride.
inline std::string attn_v2_rows_variant(unsigned M, unsigned T, bool kv8, unsigned q = kRefFaQHeads,
                                        unsigned kv = kRefFaKvHeads) {
  return "attention_step_walk_M" + std::to_string(M) + "_T" + std::to_string(T) + fa_suffix(q, kv) + (kv8 ? "_KV8" : "") + "_ROWS";
}
inline std::string tp_attn_prep_variant(unsigned M = 1, const ShapeSet& sh = kFlashNext) {
  return attn_prep_variant(M, sh.q_heads / 2, sh.kv_heads / 2) + mr_tag(sh);
}

// S: the fused q||gate||k||v GEMV's split-K (2 in the int4 arm, 1 in the bf16 arm: linear_step_bf16 writes [M][N]).
inline std::string attn_prep_shape_variant(unsigned M, unsigned S, const ShapeSet& sh = kFlashNext) {
  return S == 1 ? attn_prep_s1_variant(M, sh.q_heads, sh.kv_heads)
                : attn_prep_variant(M, sh.q_heads, sh.kv_heads) + mr_tag(sh);
}

// evidence only (qwen4exp_kernels_test --bench-attn): attention v2 at the QSA shape, dense.
inline std::string attn_v2_shape_variant(unsigned M) { return attn_v2_variant(M, sparse_attention::kAttnTgt, kFlashNext.q_heads, kFlashNext.kv_heads); }
inline constexpr unsigned kPfFlashRpw = 8, kPfFlashHpw = 6;  // attention_prompt_Q24KV2: rows a work-group, heads (GQA 12)

// The flash's heads a work-group at a GQA: 6 where it divides (12: Flash-Next and tp's card), else the whole group (8,
// HPW 8).
inline constexpr unsigned pf_flash_hpw(unsigned gqa) { return gqa % kPfFlashHpw == 0 ? kPfFlashHpw : gqa; }
static_assert(pf_flash_hpw(12) == 6 && pf_flash_hpw(8) == 8);

// `head`: the MTP head's kv-only writer (index positions: no _MR twin).
inline std::string pf_attn_prep_shape_variant(const ShapeSet& sh = kFlashNext, bool head = false) {
  return pf_attn_prep_q16_variant(sh.q_heads, sh.kv_heads) + (head ? "" : mr_tag(sh));
}
inline std::string pf_flash_shape_variant(const ShapeSet& sh = kFlashNext) { return pf_flash_attn_variant(sh.q_heads, sh.kv_heads); }
inline std::string pf_gate_shape_variant(const ShapeSet& sh = kFlashNext) { return pf_attn_variant(sh.q_heads, sh.kv_heads); }
inline std::string tp_pf_attn_prep_variant(const ShapeSet& sh = kFlashNext) {
  return pf_attn_prep_q16_variant(sh.q_heads / 2, sh.kv_heads / 2) + mr_tag(sh);
}
inline std::string tp_pf_flash_variant(const ShapeSet& sh = kFlashNext) {
  return pf_flash_attn_variant(sh.q_heads / 2, sh.kv_heads / 2);
}
inline std::string tp_pf_gate_variant(const ShapeSet& sh = kFlashNext) { return pf_attn_variant(sh.q_heads / 2, sh.kv_heads / 2); }
inline constexpr unsigned kWindowPartitions = 32;

// tp's verify rows' attention: a (kv head, block)'s rows over this many work-groups (attention/step_window.cl
// ATTN_RSPLIT, the `_RS2` builds at 2..8 rows; grid z), so its half heads keep one card's work-group count. One card
// splits from 4 rows (2 rows are faster whole).
inline constexpr unsigned kTpAttnRowSplit = 2, kOneCardAttnRowSplitFrom = 4;
inline constexpr unsigned kWindowRing = 4096;
inline std::string step_window(unsigned m, bool local) { return name("attn", {m, local, kWindowPartitions}); }

// A row step's decode attention over the row table (attention/step_window.cl BATCH_ROWS, M 2..16; kv8: the full visits' linear::int8_rows
// cache): each row's bits the one-request step_window(m, local) gives it. Under --deterministic a request's own verify takes
// the full visits' form too.
inline std::string step_window_rows(unsigned m, bool local, bool kv8) { return name("attn_rows", {m, local, kv8}); }
inline std::string prompt_window(bool local) { return name("prefill_attn", {local}); }

// The bound form is prompt_window's `_PAIR`: a kv head's three q heads, two sub-groups each, on
// 16 rows - grid (ceil(rows / 16), kv heads, 1).
inline constexpr uint32_t kPromptWindowGroup = 16 * 2 * (InklingDesc::q_heads / InklingDesc::kv_heads);
inline constexpr std::string_view kPromptPrepRelative = variant(kVariants, "prefill_prep");

// The prompt prep (and tp's) runs one sub-group a (head, row): grid (heads, rows).
inline constexpr uint32_t kPromptPrepRelativeGroup = 16;
inline constexpr std::string_view kPrepRelative = variant(kVariants, "prep");

// `--parallel tp`: a card's half of every visit's heads and of every expert's width. The fused attention
// projections at its rows (q / gate 1,536, k / v 512, relative 192, the sinks' 64 whole), o_proj at its K (linear_rows's
// in-work-group K split at every row count), the 12 q / 4 kv head attention and prep, the 576-wide experts, the
// commit's 512 k / v channels, and the all-reduce (cards/step.cl's slices form at one slice: cards_step_send, then cards_step_sum) a rank.
inline constexpr unsigned kTpWindowQHeads = InklingDesc::q_heads / 2, kTpWindowKvHeads = InklingDesc::kv_heads / 2;
inline std::string tp_step_window(unsigned m, bool local) { return name("tp_attn", {m, local, kWindowPartitions}); }
inline std::string tp_step_window_rows(unsigned m, bool local, bool kv8) { return name("tp_attn_rows", {m, local, kv8}); }
inline constexpr std::string_view kTpPrepRelative = variant(kVariants, "tp_prep");
inline constexpr std::string_view kTpPromptPrepRelative = variant(kVariants, "tp_prefill_prep");

// The flash's stem: only its forms are built (the engine binds `+ "_PAIR"`).
inline std::string tp_prompt_window(bool local) {
  return std::string("attention_prompt_window_Q12KV4_REL16_SINK_GATE_") + (local ? "W1024_R4096" : "F");
}
inline std::string window_flash_variant(bool sliding, bool segs = false) { return name("flash", {sliding, segs}); }

// the full layers' `set` mask with the query in the lane (attention/prompt_window.cl QLANE): P hi + lo, or one bf16 (pv_one)
inline std::string window_flash_set_variant(bool pv_one, bool segs = false) { return name("flash_set", {pv_one, segs}); }

// the sliding layers' window on the query-in-the-lane walk (QLANE, P hi + lo)
inline std::string window_flash_rows_variant(bool segs = false) { return name("flash_window", {segs}); }
inline std::string audio_flash_variant() { return name("audio_flash"); }

}  // namespace kernels::attention
