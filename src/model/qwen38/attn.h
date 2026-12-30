#pragma once
#include <cstddef>
#include <cstdint>

#include "model/qwen38/buffers.h"
#include "mqb/blocks/attention.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/prefill_backend.h"

namespace model::q38 {

// Qwen3.8's prompt attention on the attention block (mqb/blocks/attention.h): the writer, the causal walk over the cache and
// the output's gate at the model's heads - the descriptor's, 24 q / 4 kv on one card and 12 / 2 on a card of two - and
// here the measured rule of which form of the walk a chunk takes at which depth.
namespace attn {
inline constexpr uint32_t kHeadDim = model::Qwen35::kFaHeadDim;   // 256
}  // namespace attn

// A layer's cache as the attention block binds it.
inline mqb::blocks::CacheRows rows_of(const KvLayer& kv) { return {kv.k, kv.v, kv.ks, kv.vs}; }

// The rows of a head's slot of the attention's output (PrefillScratch::pf_o) for a chunk of C rows: padded to 256.
inline uint32_t attn_rows(uint32_t C) { return mqb::prefill::pad256(C); }

// The split-K flash for a short chunk deep in the cache. `flash_split_span` is the rule: 0 runs the one-pass walk;
// otherwise the keys [0, pos + C) are cut into flash_split_count(pos, C, span) spans of `span` keys, one work-group
// each per 8 rows and kv head, folded by attention_prompt_merge (attn.cc has the rule's reasons). Built at Qwen3.8's heads
// (24 / 4) and a tensor-parallel card's (12 / 2); any other model keeps its one launch. Auto is the engine's; Off / On
// are a test seam (the timing pairs and the f32 judge's two runs): On splits from pos 0. The spans' partials live in
// their own scratch (PrefillScratch::pf_split_buffer), planned for every span of the deepest chunk of kSplitMaxRows
// rows, so the split never turns off for room.
//
// At those heads every flash launch is the span-fold build (kernels::attention::span_fold, attention/prompt_fold.h): a row's keys
// fall in fixed absolute spans of kFoldSpan keys, each span's softmax from fresh accumulators, folded in ascending
// order, in the walks (which fold at every span boundary they cross) and in the split (whose spans the merge folds) -
// so a row's attention is the same bits in a whole chunk, in a short split chunk and at any chunk start. That is what
// lets a prefix cache hit's tail from the 64-grid round as the same rows of a cold run.
enum class FlashSplit { Auto, Off, On };
FlashSplit flash_split_mode();
void set_flash_split_for_test(FlashSplit m);
// The one span of every span-fold launch of the engine, walks and splits alike: never a function of the chunk, so a
// row folds the same spans in every chunk. Whole 64-key tiles.
inline constexpr uint32_t kFoldSpan = model::q38::PrefillScratchDims::kFoldSpan;
// The most rows a split chunk has; larger chunks walk (attn.cc has the rule).
inline constexpr uint32_t kSplitMaxRows = model::q38::PrefillScratchDims::kSplitMaxRows;
static_assert(kFoldSpan > 0 && kFoldSpan % 64 == 0, "a fold span is whole 64-key tiles");
// The span-fold flash forms exist at these heads (Qwen3.8 one card, a tp card): the split and its count apply here only.
inline bool flash_fold_heads(const model::ModelDesc& d) {
  return (d.fa_q_heads == 24 && d.fa_kv_heads == 4) || (d.fa_q_heads == 12 && d.fa_kv_heads == 2);
}
uint32_t flash_split_span(const model::ModelDesc& d, uint32_t pos, uint32_t C);
// The spans of a split chunk of C rows at `pos`: every span that holds one of its keys [0, pos + C).
inline uint32_t flash_split_count(uint32_t pos, uint32_t C, uint32_t span) {
  return span ? (pos + C - 1) / span + 1 : 1;
}
// int8 KV: a split chunk of few rows reads the int8 rows in place (no attention_cache_widen launch); a larger one
// widens and runs the raw split.
bool kv8_split_in_place(const model::ModelDesc& d, uint32_t pos, uint32_t C);

// (1) q/k RMSNorm, partial RoPE, and the chunk's K/V written into the cache `kv` (one layer's rows, bf16 or int8 with
//     their fp16 scales) at absolute positions [pos, pos + C). Reads `pos` and `n_active` out of the shared `Control`
//     block, which the caller has already set (and waited for). Writes `s.pf_q`: bf16 [C][q-heads][256], over the int8
//     cache rotated as its rows are. One launch.
//     `heads`: whose heads the products hold, the scratch's model or the MTP head's.
//     `pages` (a sequence slot's KV page table, its first entry - mqb/mnemosyne/kv_form.h) set, `kv` is the layer's whole
//     cache and the paged twin writes the slot's rows through the table; the same for attn_chunk.
//     `kv_only`: the K / V alone, `s.pf_q` not at all - for a caller that never reads it (the MTP head's prompt pass).
//     `int8_q` (kv8_int8_scores): q into pf_q as int8 [C][q-heads][256], its fp32 scales after the chunk cap's rows.
//     `rpos` (qwen_vision::ChunkRows::pos3, the walk's chunk): the M-RoPE build (`_MR`), which ropes each row at its (t, h, w) from
//     device memory u32 [pos % 4 + C][3] from token pos - pos % 4 instead of at pos + m; null is the plain build.
//     Not with `kv_only`: the MTP head keeps index positions.
void attn_prep_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::ModelDesc& heads, uint32_t C,
                     const void* ctrl, const float* qkv_partials, const float* fa_small, const float* rope,
                     const model::q38::KvLayer& kv, const void* pages, bool kv_only, bool int8_q, const uint32_t* rpos);

// l0-int8 over the int8 cache: whether the chunk at `pos` scores by int8 DPAS (attention/cache_int8.cl KV8_I8S) - every chunk on
// Qwen3.8's heads or a tensor-parallel card's 12 / 2: a whole chunk by the int8-score pair, a split chunk by the
// int8-score split (in place, or over attention_cache_widen's rows with K kept int8), so a row scores alike in any chunk. The
// writer then stores q as int8 with its fp32 scales and attn_chunk reads them: both ask this with the same backend, pos
// and C.
bool kv8_int8_scores(const model::ModelDesc& d, mqb::prefill::PrefillBackend b, uint32_t pos, uint32_t C);

// (2) Causal attention of the C queries `q` over the cache rows [0, pos + C) into `s.pf_o`, fp32
//     [q-heads][attn_rows(C)][256]: the int8 cache's rows widened once where the form does not read them in place, then
//     the split (flash_split_span) or the walk in attn_launch_rows' launches.
void attn_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t pos, uint32_t C, const uint16_t* q,
                const model::q38::KvLayer& kv, mqb::prefill::PrefillBackend backend, const void* pages);

// (3) The output gate: `out[m][h*256+d] = rne_bf16(f32(rne_bf16(o)) . sigmoid(f32(rne_bf16(gate))))`, with the gate read
//     straight out of `qkv_partials`; `int8_cache`: the walk was over int8 rows, and each head is turned back first.
//     `xq` (the int8 pass): the rows rotated and quantised - o_proj's int8 activations, the words and scales
//     linear_prompt_int8_quant makes of `out` - at xq / xs (`sgn` the rotation's signs over q-heads x 256), not `out`.
void attn_gate_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t C, bool int8_cache,
                     const float* qkv_partials, uint16_t* out, const float* sgn, void* xq, float* xs);

// The rows of the next flash launch of a whole chunk: `left` of its rows are not launched yet and the first of them is
// at position `pos`. A chunk runs as launches of its rows (rows r.. as their own chunk at pos + r, q and the outputs
// offset by r: every row's walk, value and order is the one launch's, bitwise), so the size is speed alone. Fewer
// launches keep the card full between them; over a long causal walk the many work-groups of a large launch drift
// apart and share fewer of the cache's rows. Device time of a 4096-row chunk against 2048-row launches:
//   one card's pairs   one launch 0.94-0.98 up to 32k; from 64k 1024-row launches 0.91-0.99 with bf16 scores. With
//                      int8 scores (an 8192-row chunk against 2048-row launches) 4096 rows 0.98-0.99 at 41k-57k,
//                      1024 rows 0.98 at 90k and 0.94 at 123k
//   the 8-row walks    one launch: 0.92-0.98 over one card's paged cache, 0.86-0.93 on a tp card. Over one card's paged
//                      int8 cache a 4096-row launch at 128k now and then takes two to three times as long, 2048-row
//                      launches never: 2048 rows from kPagedInt8Pos
//   int8-score pairs   2048 rows on a tp card and over one card's paged cache: one launch 1.1-1.2 from 32k. Over the
//                      paged cache 1024 rows 0.96 at 29k, 0.95 at 61k, 0.91 at 127k (1.07 at 0)
inline constexpr uint32_t kDeepLaunchPos = 36864, kPagedInt8Pos = 81920;
inline constexpr uint32_t kDeepInt8Pos = 90112, kPagedPairPos = 24576;   // 1024 rows from here on, with int8 scores
// Launches of one wave (kWaveRows: the work-groups the card holds at once, 40 a kv head) of the 8-row walk over one
// card's paged cache, by the walk's second binary for the use "wave" (kernels::variant_for): the position they start at,
// kWavePos, or kPagedInt8Pos for a chunk under 4096 rows, whose last wave is short; none (~0) where the build holds no
// such binary.
inline constexpr uint32_t kWaveRows = 320, kWavePos = 32768;
inline uint32_t attn_wave_from(bool built, uint32_t C) { return !built ? ~0u : C < 4096 ? kPagedInt8Pos : kWavePos; }
uint32_t attn_wave_from(const model::ModelDesc& d, mqb::mnemosyne::KvCache kv, uint32_t C);
inline uint32_t attn_launch_rows(const model::ModelDesc& d, uint32_t pos, uint32_t left, mqb::mnemosyne::KvCache kv, bool int8_scores,
                                 bool paged, uint32_t wave_from = ~0u) {
  const bool one = d.fa_q_heads == 24 && d.fa_kv_heads == 4, tp = d.fa_q_heads == 12 && d.fa_kv_heads == 2;
  uint32_t rows = left;   // a tp card's 8-row walks, any other model's one launch
  if (one && int8_scores && paged && pos >= kPagedPairPos) rows = 1024;
  else if ((one || tp) && int8_scores && (tp || paged)) rows = 2048;
  else if (one && paged && pos >= wave_from) rows = kWaveRows;
  else if (one && paged) rows = kv == mqb::mnemosyne::KvCache::Int8 && pos >= kPagedInt8Pos ? 2048 : 4096;
  else if (one) rows = pos < kDeepLaunchPos ? 8192 : int8_scores && pos < kDeepInt8Pos ? 4096 : 1024;
  return rows < left ? rows : left;
}
// What attn_chunk's attention appends: a split chunk its spans and the merge, a whole chunk attn_launch_rows' launches
// (the widening of an int8 cache is not counted). `paged`: a sequence slot's cache.
inline size_t attn_chunk_launches(const model::ModelDesc& d, uint32_t C, mqb::prefill::PrefillBackend b, uint32_t pos, mqb::mnemosyne::KvCache kv,
                                  bool paged) {
  if (flash_split_span(d, pos, C)) return 2;
  const bool int8_scores = kv == mqb::mnemosyne::KvCache::Int8 && kv8_int8_scores(d, b, pos, C);
  const uint32_t wave_from = paged && !int8_scores ? attn_wave_from(d, kv, C) : ~0u;
  size_t n = 0;
  for (uint32_t r = 0; r < C; r += attn_launch_rows(d, pos + r, C - r, kv, int8_scores, paged, wave_from)) ++n;
  return n;
}

}  // namespace model::q38
