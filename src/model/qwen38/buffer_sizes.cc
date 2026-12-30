#include "model/qwen38/buffer_sizes.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include "kernels/attention/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/shape_suffix.h"
#include "mqb/blocks/control.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/prefill/int8_sizes.h"

// Every size here is derived from `model::Qwen35` (the shared head dims and
// vocab), the model descriptor (layer counts, intermediate, the GEMV
// table; hidden, the head counts and their derived widths) and `max_len`; the only
// literals are element sizes and the two shapes the kernels fix rather than
// the model (the attention partial's `+2` and argmax's chunk), both named.
// Sizes that disagree with the kernels are silent corruption on token 2 -
// tests/model/qwen38/buffers_test.cc pins the totals with the arithmetic spelled
// out, so a change has to be argued for there. The constructors in buffers.cc allocate
// what these return.
namespace model::q38 {
namespace {
using Q = model::Qwen35;

constexpr size_t kBf16 = 2, kFp32 = 4;

// the per-model widths are the descriptor's - desc.gdn_conv_dim() (GDN
// conv1d channels, 10240 on Qwen3.8), desc.gdn_value_dim() and desc.fa_value_dim()
// (6144 each on Qwen3.8), desc.hidden (5120), the head counts.

// `x` holds three things - prep's normed hidden row (K = hidden), the
// MTP head's two concatenated pre-fc norms ([M][2 x hidden], the pair norm's stride)
// and SiLU(gate) x up ([M][intermediate]) - so it is the widest of them. On
// Qwen3.8 the MLP is (17408 > 10240), which is the size it
// has.
uint32_t x_width(const model::ModelDesc& d) { return std::max(d.intermediate, 2 * d.hidden); }
// Prefill's `mixer_out` is the out_proj / o_proj input (GDN value dim, FA value
// dim) AND, on the fused-SiLU path, the normed [C][hidden] rows (step.cc): 6144
// on Qwen3.8 (both value dims).
uint32_t mixer_width(const model::ModelDesc& d) {
  return std::max({d.gdn_value_dim(), d.fa_value_dim(), d.hidden});
}


// attention_step writes a running (m, l) pair plus the head accumulator for each
// (q head, KV block, token); attention_step_reduce combines them.
constexpr uint32_t kAttnPartStride = Q::kFaHeadDim + 2;  // 258

// head_argmax_stage1 gives one work-group 1024 logits and writes one (max, index)
// pair per group.
constexpr uint32_t kArgmaxChunk = 1024;
constexpr uint32_t kArgmaxGroups = (Q::kVocab + kArgmaxChunk - 1) / kArgmaxChunk;  // 243

// `partials` is the S-split accumulator every int4 GEMV writes before its prep
// kernel sums it. It is the conservative max-S x max-N rectangle over the int4
// rows of the model table (Qwen3.8: [S_max=8][8][34816]), not the max of
// S*N: one buffer has to fit whichever row is running. The bf16 rows are
// excluded because they do not use it - a||b writes ab_out, lm_head writes
// logits directly.
//
// `rows` is DecodeScratch::kM for decode. The prefill path passes its own
// chunk width and **S = 1**: split-K exists to buy hardware
// threads at M = 1, and at M = C the M tile axis already saturates the grid,
// so an [S][C][N] rectangle at S = 8 would be 1.14 TB at C = 2048 for nothing.
size_t max_int4_n(const model::ModelDesc& desc) {
  uint32_t max_n = 0;
  for (uint32_t i = 0; i < static_cast<uint32_t>(mqb::blocks::LinearId::kCount); ++i) {
    const mqb::blocks::FusedLinear& fl = desc.linear(static_cast<mqb::blocks::LinearId>(i));
    if (fl.kind != mqb::blocks::WeightKind::Int4) continue;
    if (fl.shape.N > max_n) max_n = fl.shape.N;
  }
  return max_n;
}

size_t partials_bytes(const model::ModelDesc& desc, uint32_t rows) {
  uint32_t max_s = 1;
  for (uint32_t i = 0; i < static_cast<uint32_t>(mqb::blocks::LinearId::kCount); ++i) {
    const mqb::blocks::FusedLinear& fl = desc.linear(static_cast<mqb::blocks::LinearId>(i));
    if (fl.kind != mqb::blocks::WeightKind::Int4) continue;
    if (fl.shape.S > max_s) max_s = fl.shape.S;
  }
  return size_t{max_s} * rows * max_int4_n(desc) * kFp32;
}

// One GDN state slot: fp32 [gdn_layers][v-heads][128 k][128 v] (150.99 MB on Qwen3.8).
size_t gdn_state_bytes(const model::ModelDesc& desc) {
  return size_t{desc.gdn_layers} * desc.gdn_v_heads * Q::kGdnHeadDim * Q::kGdnHeadDim * kFp32;
}
}  // namespace

KvLayer KvLayout::layer(void* k_base, void* v_base, uint32_t l) const {
  auto at = [](void* base, size_t off) {
    return static_cast<void*>(static_cast<uint8_t*>(base) + off);
  };
  KvLayer r;
  r.k = at(k_base, rows_offset(l));
  r.v = at(v_base, rows_offset(l));
  if (form == KvCache::Int8) {
    r.ks = at(k_base, scales_offset(l));
    r.vs = at(v_base, scales_offset(l));
  }
  return r;
}

KvLayer KvLayout::at_base(KvLayer l, uint32_t base) const {
  if (base == 0) return l;
  auto at = [](void* p, size_t off) { return p ? static_cast<void*>(static_cast<uint8_t*>(p) + off) : nullptr; };
  l.k = at(l.k, size_t(base) * row_bytes());
  l.v = at(l.v, size_t(base) * row_bytes());
  l.ks = at(l.ks, size_t(base) * scale_row_bytes());
  l.vs = at(l.vs, size_t(base) * scale_row_bytes());
  return l;
}

// One K (or V) allocation of `layers` FA layers in the given form (KvLayout).
KvLayout kv_layout(uint32_t max_len, const model::ModelDesc& desc, uint32_t layers, KvCache kv) {
  KvLayout l;
  l.form = kv;
  l.max_len = max_len;
  l.kv_heads = desc.fa_kv_heads;
  l.head_dim = Q::kFaHeadDim;
  l.layers = layers;
  return l;
}

PersistentSizes PersistentDims::sizes(uint32_t max_len, const model::ModelDesc& desc,
                                      KvCache kv) {
  PersistentSizes s{};
  s.control = sizeof(mqb::blocks::Control);
  s.gdn_state = gdn_state_bytes(desc);
  s.conv_ring = size_t{desc.gdn_layers} * kConvRing * desc.gdn_conv_dim() * kBf16;
  // bf16 [fa_layers][max_len][kv-heads][256], or the int8 rows + fp16 scales.
  s.kv_k = kv_layout(max_len, desc, desc.fa_layers, kv).bytes();
  s.kv_v = s.kv_k;
  return s;
}

DecodeScratchSizes DecodeScratchDims::sizes(uint32_t /*max_len*/, const model::ModelDesc& desc, uint32_t rows) {
  DecodeScratchSizes s{};
  s.resid = size_t{rows} * desc.hidden * kBf16;
  s.x = size_t{rows} * x_width(desc) * kBf16;
  s.partials = partials_bytes(desc, rows);
  s.ab_out = size_t{rows} * desc.shape(mqb::blocks::LinearId::AB).N * kFp32;
  // residual_step_fold's chunk sums-of-squares, one fp32 per (work-group,
  // token): 20 x 16 x 4 = 1280 B, one allocation reused by all 129 sites
  // because the list is in-order and each site's stage B consumes what its
  // own stage A wrote before the next site's stage A overwrites it.
  s.norm_sumsq = size_t{kNormGroups} * rows * kFp32;
  s.gdn_o = size_t{rows} * desc.gdn_value_dim() * kFp32;
  s.attn_q = size_t{rows} * desc.fa_value_dim() * kFp32;
  s.attn_gate = size_t{rows} * desc.fa_value_dim() * kFp32;
  // v2 never has more than kAttnV2Blocks per row, [q-heads][32][M][258], whatever max_len
  // is - 6.34 MB on Qwen3.8 (the removed v1 strided every block of the cache: 405.8 MB at
  // 131072).
  s.attn_part = size_t{desc.fa_q_heads} * kAttnV2Blocks * rows * kAttnPartStride * kFp32;
  s.attn_out = size_t{rows} * desc.fa_value_dim() * kBf16;
  s.logits = size_t{rows} * Q::kVocab * kFp32;
  s.argmax_part = size_t{rows} * kArgmaxGroups * 2 * kFp32;
  return s;
}

uint32_t PrefillScratchDims::rows(uint32_t chunk) { return std::max(kRowsLeast, std::bit_ceil(chunk)); }

PrefillScratchSizes PrefillScratchDims::sizes(uint32_t max_len, const model::ModelDesc& desc,
                                              uint32_t chunk_cap) {
  const uint32_t kC = chunk_cap;   // the rows of every per-chunk buffer below
  PrefillScratchSizes s{};
  s.ids = size_t{kC} * sizeof(uint32_t);
  s.resid = size_t{kC} * desc.hidden * kBf16;
  s.x = size_t{kC} * x_width(desc) * kBf16;
  // S = 1, so the rectangle is [C][max int4 N] and not
  // [S][C][N] - the sole reason a 2048-row chunk fits at all.
  s.partials = size_t{kC} * max_int4_n(desc) * kFp32;
  // Qwen3.8 on one card: the a||b's dense GEMM rows, fp32 [pad256(kC)][pf_route_slab_pitch(N)].
  s.ab_out = prefill_ab_on_gemm(desc)
                 ? size_t{kC +
                     255} / 256 * 256 * kernels::linear::pf_route_slab_pitch(desc.shape(mqb::blocks::LinearId::AB).N) * kFp32
                 : size_t{kC} * desc.shape(mqb::blocks::LinearId::AB).N * kFp32;
  s.norm_sumsq = size_t{kNormGroups} * kC * kFp32;
  s.mixer_out = size_t{kC} * mixer_width(desc) * kBf16;
  // lm_head runs on the chunk's LAST position only, so one row.
  s.logits = size_t{Q::kVocab} * kFp32;
  s.argmax_part = size_t{kArgmaxGroups} * 2 * kFp32;
  const auto delta = mqb::blocks::PromptDelta::scratch_bytes({desc.gdn_k_heads, desc.gdn_v_heads}, kC);
  s.gdn_xb = delta.rows;
  s.gdn_seed = delta.seed;
  s.gdn_g = delta.gates;
  s.gdn_beta = delta.beta;
  s.gdn_A2 = delta.a2;
  s.gdn_w = delta.w;
  s.gdn_u = delta.u;
  s.gdn_o = delta.out;
  s.pf_q = size_t{kC} * desc.fa_value_dim() * kBf16;
  s.pf_attn = size_t{kC} * desc.fa_value_dim() * kBf16;
  s.pf_o = size_t{desc.fa_q_heads} * kC * Q::kFaHeadDim * kFp32;
  s.pf_rowsum = size_t{desc.fa_q_heads} * kC * kFp32;
  // The lazy buffers: the L0 slab [intermediate][1024] (one linear_prompt_bf16
  // slab of the widest K); the composed attention's S and P, [one GQA group][kC][max_len]
  // fp32 and bf16, int8 attention's exact raw K/V widening for one layer, and the split flash's partials.
  s.slab = size_t{desc.intermediate} * kernels::linear::kPfSlabWidth * kBf16;
  s.pf_s = size_t{desc.fa_gqa()} * kC * max_len * kFp32;
  s.pf_p = size_t{desc.fa_gqa()} * kC * max_len * kBf16;
  // Where they are built, the int8 flash path's widening and the split flash (flash_split_span): its unnormalised O [n][q-heads][c8][256], then m and l
  // [n][q-heads][c8] each, for the most spans a chunk at most max_len deep holds, (max_len - 1) / kFoldSpan + 1, at
  // kSplitMaxRows rows - Qwen3.8 one card 101 MB at 65536, 406 MB at 262144; a tp card half that.
  if (kernels::attention::split_flash_built(desc.fa_q_heads, desc.fa_kv_heads)) {
    s.kv8_raw = size_t{max_len} * desc.fa_kv_n() * kBf16 * 2;
    if (max_len != 0)
      s.pf_split = size_t{(max_len - 1) / kFoldSpan + 1} * desc.fa_q_heads * kSplitMaxRows * (Q::kFaHeadDim + 2) * kFp32;
  }
  return s;
}

MtpSizes MtpDims::sizes(uint32_t max_len, const model::ModelDesc& desc,
                       KvCache kv, uint32_t seqs, uint32_t shared) {
  contract_assert(seqs <= mqb::mnemosyne::SlotDims::kMaxTpSeqs);
  MtpSizes s{};
  s.hctl = sizeof(mqb::blocks::Control);
  s.kv_k = kv_layout(max_len, desc, 1, kv).bytes();   // the head's own (17th) KV layer
  s.kv_v = s.kv_k;
  s.hh = size_t{hh_rows(seqs, shared)} * desc.hidden * kBf16;
  s.dh = size_t{desc.hidden} * kBf16;
  s.logits = size_t{kMaxK} * Q::kVocab * kFp32;
  return s;
}

MtpSizes MtpDims::tp_sizes(uint32_t max_len, const model::ModelDesc& card, const model::ModelDesc& head, KvCache kv,
                           uint32_t seqs, uint32_t shared) {
  MtpSizes s = sizes(max_len, card, kv, seqs, shared);
  s.kv_k = kv_layout(max_len, head, 1, kv).bytes();   // the head's layer at its own kv heads
  s.kv_v = s.kv_k;
  return s;
}

uint32_t MtpDims::hh_rows(uint32_t seqs, uint32_t shared) {
  if (shared == 0) return DecodeScratchDims::kDeepM + 1;
  return seqs * (DecodeScratchDims::kM + 1) + 2 * shared + DecodeScratchDims::kM;
}

ChainSizes deep_chain_sizes(const model::ModelDesc& desc) {
  return {.gdn_x = gdn_state_bytes(desc), .conv_x = size_t{desc.gdn_layers} * MtpDims::kGdnConvXLayer};
}

std::vector<std::vector<uint32_t>> tap_sites(const model::ModelDesc& desc,
                                             const std::vector<uint32_t>& layers) {
  if (layers.empty()) throw std::invalid_argument("model::q38::tap_sites: no tapped layer");
  std::vector<std::vector<uint32_t>> sites(size_t{desc.layers} + 1);
  for (size_t t = 0; t < layers.size(); ++t) {
    if (layers[t] >= desc.layers)
      throw std::invalid_argument("model::q38::tap_sites: layer " + std::to_string(layers[t]) + " is not one of " +
                                  desc.name + "'s " + std::to_string(desc.layers));
    if (t > 0 && layers[t] <= layers[t - 1])
      throw std::invalid_argument("model::q38::tap_sites: the tapped layers are not strictly ascending");
    sites[layers[t] + 1].push_back(static_cast<uint32_t>(t));
  }
  return sites;
}

size_t int8_scale_bytes(const model::ModelDesc& desc) {
  return int8_scale_bytes(desc, 0, desc.layers);
}

size_t int8_scale_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last) {
  size_t b = 0;
  for (const mqb::blocks::LayerDesc& ld : desc.layer_descs()) {
    if (ld.index < first || ld.index >= last) continue;
    for (const mqb::blocks::FusedLinear& fl : ld.linears)
      if (fl.kind == mqb::blocks::WeightKind::Int4) b += 2 * size_t{fl.shape.N} * kFp32;   // ws, 1/ws
  }
  return b;
}

uint32_t prefill_int8_max_k(const model::ModelDesc& desc) {
  return mqb::prefill::int8_padded_k(desc.intermediate);
}

bool prefill_gdn_bundle(const model::ModelDesc& desc) {
  const bool one = desc.gdn_k_heads == kernels::kRefGdnKHeads && desc.gdn_v_heads == kernels::kRefGdnVHeads;
  return one || (desc.gdn_k_heads * 2 == kernels::kRefGdnKHeads && desc.gdn_v_heads * 2 == kernels::kRefGdnVHeads);
}

bool prefill_ab_on_gemm(const model::ModelDesc& desc) {
  return prefill_gdn_bundle(desc);
}

size_t route_slab_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last) {
  if (!prefill_ab_on_gemm(desc)) return 0;
  const size_t ab =
      size_t{desc.hidden} * kernels::linear::pf_route_slab_pitch(desc.shape(mqb::blocks::LinearId::AB).N) * kBf16;
  size_t b = 0;
  for (const mqb::blocks::LayerDesc& L : desc.layer_descs())
    if (L.index >= first && L.index < last && L.kind == mqb::blocks::LayerKind::GDN) b += ab;
  return b;
}

}  // namespace model::q38
