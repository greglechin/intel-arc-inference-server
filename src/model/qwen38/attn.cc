#include "model/qwen38/attn.h"

#include <atomic>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/attention/kernels.h"
#include "kernels/kernels.h"
#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/fp32_operands.h"
#include "mqb/prefill/profile.h"

namespace model::q38 {
namespace {

using attn::kHeadDim;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("model::q38::attn_chunk: " + what);
}

std::atomic<int> g_split{int(FlashSplit::Auto)};  // the rule unless a test sets Off / On

// The split-K rule. The one-pass grid is ceil(C / 8)
// x kv-heads work-groups, each walking every key; the card keeps ~5 of these 96-lane 256-GRF work-groups per Xe core
// resident (32 cores), so a short chunk deep in the cache leaves most of the card idle. The split runs a work-group a
// span of kFoldSpan keys over [0, pos + C) - the walk's own spans (attn.h), so the split changes no bit of a row - and
// attention_prompt_merge folds them. It is taken for C <= kSplitMaxRows (attn.h) at pos >= kSplitMinPos (shallower the split
// is slower), its partials in PrefillScratch::pf_split_buffer at any depth; larger chunks take the one-pass walk.
constexpr uint32_t kSplitMinPos = 1024;
// int8 KV: up to this many rows the split reads the int8 rows in place (no attention_cache_widen of pos + C rows); above it,
// attention_cache_widen + the raw split (its tiles convert nothing).
constexpr uint32_t kSplitInPlaceMaxRows = 64;


// attention/cache_int8.cl KV8_I8S's q scales, fp32 [C][q-heads], in pf_q past its int8 rows at the chunk cap (pf_q is
// bf16 [kC][q-heads][256], so its second half is free once q is int8).
float* kv8_q_scales(model::q38::PrefillScratch& s) {
  return reinterpret_cast<float*>(s.pf_q.as<int8_t>() + size_t(s.chunk_cap()) * s.desc().fa_q_heads * kHeadDim);
}

// A split chunk of C rows at `pos` by `binary`: its spans' partials in PrefillScratch::pf_split_buffer - the
// unnormalised O [count][q-heads][C to 8][256], then m and l [count][q-heads][C to 8] each.
mqb::blocks::FlashSpans spans_of(model::q38::PrefillScratch& s, std::string binary, uint32_t pos, uint32_t C, uint32_t span,
                            bool int8_scores) {
  const uint32_t q_heads = s.desc().fa_q_heads, n = flash_split_count(pos, C, span);
  const size_t head_rows = size_t(n) * q_heads * mqb::blocks::round_up(C, 8);
  l0::Mem& m = s.pf_split_buffer();
  // the split's partials fit their scratch (planned for one sequence's deepest chunk of kSplitMaxRows rows)
  contract_assert(head_rows * (kHeadDim + 2) <= m.size() / sizeof(float));
  return {.binary = std::move(binary),
          .merge = kernels::attention::span_fold(kernels::attention::pf_flash_merge_variant(q_heads, s.desc().fa_kv_heads)),
          .span = span,
          .count = n,
          .int8_scores = int8_scores,
          .parts = m.as<float>(),
          .sums = m.as<float>() + head_rows * kHeadDim};
}

// The binary of a split chunk, before its span-fold and paged forms.
std::string split_binary(const model::ModelDesc& d, bool int8, bool int8_scores, bool in_place) {
  const uint32_t q = d.fa_q_heads, kv = d.fa_kv_heads;
  if (!int8) return kernels::attention::pf_flash_attn_split_variant(q, kv);
  if (int8_scores)
    return in_place ? kernels::attention::pf_flash_attn_kv8_split_i8s_variant(q, kv)
                    : kernels::attention::pf_flash_attn_kv8_raw_split_i8s_variant(q, kv);
  return in_place ? kernels::attention::pf_flash_attn_kv8_split_variant(q,
      kv) : kernels::attention::pf_flash_attn_kv8_raw_split_variant(q, kv);
}
// The same of a whole chunk's walk. `pair`: two sub-groups share 16 rows of a head, else 8 rows a work-group.
std::string walk_binary(const model::ModelDesc& d, bool int8, bool int8_scores, bool pair) {
  const uint32_t q = d.fa_q_heads, kv = d.fa_kv_heads;
  if (int8_scores) return kernels::attention::pf_flash_attn_kv8_raw_pair_i8s_variant(q, kv);
  if (int8) return pair ? kernels::attention::pf_flash_attn_kv8_raw_pair_variant(q,
      kv) : kernels::attention::pf_flash_attn_kv8_raw_variant(q, kv);
  return pair ? kernels::attention::pf_flash_attn_pair_variant(q, kv) : kernels::attention::pf_flash_attn_variant(q, kv);
}

}  // namespace

uint32_t attn_wave_from(const model::ModelDesc& d, mqb::mnemosyne::KvCache kv, uint32_t C) {
  if (d.fa_q_heads != 24 || d.fa_kv_heads != 4) return attn_wave_from(false, C);   // Qwen3.8's walk on one card
  const auto built = [&](const std::string& walk) {
    const std::string v = kernels::attention::span_fold(kernels::kv_paged(walk));
    return kernels::variant_for("wave", v) != v;
  };
  static const bool bf16 = built(kernels::attention::pf_flash_attn_variant(d.fa_q_heads, d.fa_kv_heads)),
                    int8 = built(kernels::attention::pf_flash_attn_kv8_raw_variant(d.fa_q_heads, d.fa_kv_heads));
  return attn_wave_from(kv == mqb::mnemosyne::KvCache::Int8 ? int8 : bf16, C);
}

bool kv8_int8_scores(const model::ModelDesc& d, mqb::prefill::PrefillBackend b, uint32_t, uint32_t) {
  return b == mqb::prefill::PrefillBackend::L0Int8 && flash_fold_heads(d);
}

bool kv8_split_in_place(const model::ModelDesc& d, uint32_t pos, uint32_t C) {
  return C <= kSplitInPlaceMaxRows && flash_split_span(d, pos, C) != 0;
}

FlashSplit flash_split_mode() { return FlashSplit(g_split.load(std::memory_order_relaxed)); }

void set_flash_split_for_test(FlashSplit m) { g_split.store(int(m)); }

uint32_t flash_split_span(const model::ModelDesc& d, uint32_t pos, uint32_t C) {
  const FlashSplit mode = flash_split_mode();
  if (mode == FlashSplit::Off || !flash_fold_heads(d) || C > kSplitMaxRows) return 0;
  if (mode == FlashSplit::Auto && pos < kSplitMinPos) return 0;
  return kFoldSpan;   // the spans' partials have their own scratch, planned for any depth (spans_of)
}

void attn_prep_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::ModelDesc& heads, uint32_t C,
                     const void* ctrl, const float* qkv_partials, const float* fa_small, const float* rope,
                     const model::q38::KvLayer& kv, const void* pages, bool kv_only, bool int8_q, const uint32_t* rpos) {
  const uint32_t q = heads.fa_q_heads, k = heads.fa_kv_heads;
  require(!(kv_only && rpos), "attn_prep_chunk: the head's kv-only writer keeps index positions (no rotary positions)");
  require(!int8_q || kv.int8(), "int8 queries are scored over the int8 cache");
  const bool mr = rpos != nullptr;   // the M-RoPE build
  std::string binary = !kv.int8() ? kernels::attention::pf_attn_prep_q16_variant(q, k, mr)
                       : int8_q   ? kernels::attention::pf_attn_prep_kv8_i8s_variant(q, k, mr)
                                  : kernels::attention::pf_attn_prep_kv8_variant(q, k, mr);
  if (pages) binary = kernels::kv_paged(binary);
  if (kv_only) binary = kernels::attention::kv_only(binary);
  mqb::blocks::ArgList more;
  if (pages) more.ptr(pages);
  if (rpos) more.ptr(rpos);
  // No gate rows: the gate reads the products. Null rather than a spare buffer, so a build that did write them would
  // fault at once.
  mqb::blocks::AttentionWriter{.binary = std::move(binary), .groups = kv_only ? k : q + k, .prompt = true}.record(
      mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx), ctrl, qkv_partials, fa_small, rope, s.pf_q.ptr(), nullptr, rows_of(kv),
      int8_q ? kv8_q_scales(s) : nullptr, more.all(), C);
}

void attn_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t pos, uint32_t C, const uint16_t* q,
                const model::q38::KvLayer& kv, mqb::prefill::PrefillBackend backend, const void* pages) {
  const model::ModelDesc& d = s.desc();
  const uint32_t q_heads = d.fa_q_heads, kv_heads = d.fa_kv_heads;
  require(flash_fold_heads(d), "the flash attention is built at 24 / 4 and 12 / 2 heads");
  require(C > 0 && C <= s.chunk_cap(), "C = " + std::to_string(C) + " is outside (0, " + std::to_string(s.chunk_cap()) + "], the scratch's chunk cap");
  require(pos + C <= s.max_len, "pos + C = " + std::to_string(pos + C) + " exceeds max_len " + std::to_string(s.max_len));
  // The kernels read the cache rows [0, pos + C) only and mask past them, so stale rows cannot reach the output: pf_o,
  // fp32 [q-heads][rows][256].
  const uint32_t rows = attn_rows(C);
  contract_assert(s.pf_o.size() >= size_t(q_heads) * rows * kHeadDim * sizeof(float));

  const bool int8 = kv.int8(), scores = int8 && kv8_int8_scores(d, backend, pos, C);
  const uint32_t span = flash_split_span(d, pos, C);
  const bool in_place = span && int8 && kv8_split_in_place(d, pos, C);
  // Pairs on one card's 24 / 4 heads over a cache in order, and wherever the scores are int8; they are bitwise the 8-row
  // walk, which a cache in pages and a tp card's 12 / 2 keep.
  const bool pair = scores || (!pages && q_heads == 24);
  std::string binary = span ? split_binary(d, int8, scores, in_place) : walk_binary(d, int8, scores, pair);
  binary = kernels::attention::span_fold(pages ? kernels::kv_paged(binary) : binary);

  const mqb::blocks::PromptFlash flash{{q_heads, kv_heads}};
  const auto kernel = mqb::prefill::block_kernels(kc);
  const auto launch = mqb::prefill::block_launches(cx);
  mqb::blocks::CacheRows cache = rows_of(kv);
  if (int8 && !in_place) {
    // The int8 rows as bf16 words once for all query tiles, K's then V's. pos is slot-relative (the layer's K / V are at
    // the slot's kv_base), so they fit one sequence's positions - kv8_len, the longest slot.
    require(pos + C <= s.kv8_len, "pos + C = " + std::to_string(pos + C) + " exceeds the widening scratch's " +
                                      std::to_string(s.kv8_len) + " positions");
    uint16_t* const k = s.kv8_raw_buffer().as<uint16_t>();
    cache = flash.widen(kernel, launch, binary, cache, pages, k, k + size_t(s.kv8_len) * kv_heads * kHeadDim, pos + C);
  }
  const float* const q_scales = scores ? kv8_q_scales(s) : nullptr;
  if (span) {   // a short chunk deep in the cache
    flash.spans(kernel, launch, spans_of(s, binary, pos, C, span, scores), q, q_scales, cache, pages, s.pf_o.ptr(), pos, C,
                rows);
  } else {
    const mqb::mnemosyne::KvCache form = int8 ? mqb::mnemosyne::KvCache::Int8 : mqb::mnemosyne::KvCache::Bf16;
    const uint32_t wave_from = pages && !scores ? attn_wave_from(d, form, C) : ~0u;
    const mqb::blocks::FlashWalk walk =
        pair ? mqb::blocks::FlashWalk{binary, kernels::attention::kPfFlashPairRows,
            q_heads / kv_heads / kernels::attention::kPfFlashPairHeads,
                                 kFoldSpan, scores}
             : mqb::blocks::FlashWalk{binary, 8, 1, kFoldSpan};
    mqb::blocks::FlashWalk wave = walk;
    if (wave_from != ~0u) wave.binary = kernels::variant_for("wave", binary);
    flash.walks(kernel, launch,
                [&](uint32_t at, uint32_t left) {
                  return std::pair<const mqb::blocks::FlashWalk&, uint32_t>{
                      at >= wave_from ? wave : walk,
                      attn_launch_rows(d, at, left, form, scores, pages != nullptr, wave_from)};
                },
                q, q_scales, cache, pages, s.pf_o.ptr(), pos, C, rows);
  }
  mqb::prefill::profile_wait(cx, mqb::prefill::Phase::kAttnFlash);
}

void attn_gate_chunk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, uint32_t C, bool int8_cache,
                     const float* qkv_partials, uint16_t* out, const float* sgn, void* xq, float* xs) {
  const uint32_t q = s.desc().fa_q_heads, k = s.desc().fa_kv_heads;
  const std::string binary = int8_cache ? kernels::attention::pf_attn_gate_kv8_variant(q,
      k) : kernels::attention::pf_attn_variant(q, k);
  const auto kernel = mqb::prefill::block_kernels(kc);
  const auto launch = mqb::prefill::block_launches(cx);
  if (xq)
    mqb::blocks::AttentionGate{kernels::fp32_form(binary, mqb::prefill::fp32_operands()), q, int8_cache}.values(
        kernel, launch, s.pf_o.ptr(), qkv_partials, sgn, xq, xs, C, attn_rows(C));
  else
    mqb::blocks::AttentionGate{binary, q, int8_cache}.record(kernel, launch, s.pf_o.ptr(), qkv_partials, out, C, attn_rows(C));
}

}  // namespace model::q38
