#include "model/qwen4/sizes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <random>
#include <stdexcept>

#include "mqb/blocks/experts.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/prefill/fp32_operands.h"
#include "kernels/cards/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/lists.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"
#include "model/qwen4/layout.h"
#include "mqb/blocks/control.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/int8_sizes.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/fiber/tp_protocol.h"   // tp::Layout (header-only)

namespace model::qwen4 {
static_assert(kTpOutSlices == kernels::cards::kTpOutS, "the out crossing's landing holds the send-folded linear_step_int4's slices");
namespace {

constexpr size_t kLine = 64;   // an empty group's allocation
size_t line(size_t b) { return b ? b : kLine; }

uint32_t count_qsa(const model::Qwen4ExpDesc& d, uint32_t first, uint32_t end) {
  uint32_t n = 0;
  for (uint32_t l = first; l < end; ++l) n += d.is_qsa(l) ? 1 : 0;
  return n;
}

std::string gb(size_t b) {
  std::string s;
  s = std::format("{:.3f} GB", double(b) / 1e9);
  return s;
}

}  // namespace

size_t gdn_state_bytes_per_layer(const model::Qwen4ExpDesc& d) {
  return size_t(d.gdn_v_heads) * d.gdn_head * d.gdn_head * 4;
}
size_t conv_ring_bytes_per_layer(const model::Qwen4ExpDesc& d) { return size_t(kConvRing) * d.conv_rows() * 2; }
size_t ple_state_bytes(const model::Qwen4ExpDesc& d) { return kPleConvOff + size_t(kPleRing) * d.hc_n() * 2; }

PersistentSizes persistent_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t /*max_len*/) {
  const uint32_t qsa = d.qsa_before(p.layers), gdn = p.layers - qsa;
  PersistentSizes s;
  s.control = sizeof(mqb::blocks::Control);
  // the K / V, scales and keys are the pool's (pool_sizes): a line each here
  s.kv = line(0);
  s.kv_scale = line(0);
  s.idx_keys = line(0);
  s.idx_tail = line(size_t(qsa) * kIdxTail * d.idx_dim * 2);
  s.gdn_state = line(size_t(gdn) * gdn_state_bytes_per_layer(d));
  s.conv_ring = line(size_t(gdn) * conv_ring_bytes_per_layer(d));
  s.ple = line(d.has_ple() ? ple_state_bytes(d) : 0);
  return s;
}

size_t kv_row_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.kv_n()) * (d.kv8 ? 1 : 2); }
size_t kv_scale_row_bytes(const model::Qwen4ExpDesc& d) { return d.kv8 ? size_t(d.kv_heads) * 2 : 0; }
size_t idx_key_slot_bytes(const model::Qwen4ExpDesc& d) {
  return size_t(d.idx_dim) / 2 + 4 * (d.idx_dim / 64);   // the packed key: nibbles, then a group's fp32 scale a 64
                                                         // dims (sparse_attention/select.cl I4_KEY_BYTES: 72 at 128, 144 at 256)
}

// --- the decode list ----------------------------------------------------------------------------------
static size_t partials_floats(const model::Qwen4ExpDesc& d, uint32_t rows) {
  size_t m = 0;
  for (model::Q4LinearId id : {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut, model::Q4LinearId::QsaQkvg,
                               model::Q4LinearId::QsaO}) {
    const model::Q4Linear l = d.linear(id);
    m = std::max(m, size_t(l.shape.S) * l.shape.N);
  }
  if (d.dense())   // the MLP's gate||up and down (the MTP head's bf16 rows write one slice of the same N)
    for (model::Q4LinearId id : {model::Q4LinearId::MlpGateUp, model::Q4LinearId::MlpDown}) {
      const model::Q4Linear l = d.linear(id);
      m = std::max(m, size_t(l.shape.S) * l.shape.N);
    }
  return m * rows;
}

ScratchSizes scratch_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows) {
  const size_t M = rows, qsa = std::max<uint32_t>(1u, d.qsa_before(d.layers));
  ScratchSizes s;
  s.H = M * d.hc_n() * 2;
  s.xn = M * d.hc_n() * 2;
  s.x = M * d.hidden * 2;
  s.partials = partials_floats(d, rows) * 4;
  s.down_f32 = M * d.hc_down_rows() * 4;
  s.inj = line(0);
  s.ab = M * model::Qwen4ExpDesc::kAbPaddedN * 4;
  s.gdn_o = M * d.gdn_v_heads * d.gdn_head * 4;
  s.idx_f32 = M * d.idx_n() * 4;
  s.idx_q = M * d.idx_heads * d.idx_dim * 4;
  // + the deep select's candidates; d.pool_long: the pool's
  s.scores = line(d.pool_long ? 0 : M * (max_len / d.idx_compress + kernels::sparse_attention::kSelCandRow) * 4);
  s.list = qsa * M * kListRow * 4;
  s.diag = line(qsa * M * 2 * 4);
  s.attn_q = M * d.q_n() * 4;
  s.attn_gate = M * d.q_n() * 4;
  s.attn_part = size_t(d.q_heads) * kAttnTgt * M * kAttnPart * 4;
  s.attn_out = M * d.q_n() * 2;
  s.logits_r = M * d.router_n() * 4;
  s.routes = size_t(d.layers) * M * kRouteWords * 4;
  s.moe_h = d.dense() ? M * d.dense_inter * 2 : M * (d.top_k + 1) * d.moe_inter * 2;
  if (d.forms.any_int3()) s.moe_h += M * d.hidden * 2;   // the rotated gate||up input after the rows (x_rot_offset)
  s.y = M * d.hidden * 2;
  if (d.has_ple()) {   // a model without a PLE layer: none of its rows
    s.ple_e = M * d.ple_e() * 2;
    s.ple_kv = M * d.ple_kv_n() * 4;
    s.ple_ids = line(M * d.ple_heads * 8);
    s.ple_consts = line(size_t(kPleConsts) * 8);
  } else {   // one line each: a buffer is never allocated empty
    s.ple_e = s.ple_kv = s.ple_ids = s.ple_consts = line(0);
  }
  s.logits = M * d.vocab * 4;
  s.argmax_part = M * ((d.vocab + 1023) / 1024) * 2 * 4;
  return s;
}

// --- the prefill chunk -----------------------------------------------------------------------------------
namespace {
constexpr uint32_t kPfHdrWords = (4 + 512 + 1 + 15) / 16 * 16;   // kernels::experts::pf_hdr::words()
}  // namespace

GdnScratchSizes gdn_scratch_sizes(uint32_t C) {   // at the family's heads, Qwen3.8's
  const auto b = mqb::blocks::PromptDelta::scratch_bytes({.k = 16, .v = 48}, C);
  return {b.rows, b.seed, b.gates, b.beta, b.a2, b.w, b.u, b.out};
}

mqb::blocks::ExpertShape expert_shape(const model::Qwen4ExpDesc& d) {
  return {.experts = d.experts, .per_row = d.top_k, .tile = kPfTm, .item = kernels::experts::pf_moe::kItemM, .shared = true};
}
uint32_t pf_tiles(const model::Qwen4ExpDesc& d, uint32_t C) {
  return expert_shape(d).tiles(C);
}
uint32_t pf_items(const model::Qwen4ExpDesc& d, uint32_t C) {
  return expert_shape(d).items(C);
}
// pf_items padded to a multiple of the int8 down's WGM: experts_prompt_int8_down pairs that many items a work-group (grid y
// items / WGM) and reads the padding, so the sort's ibound and the items buffer carry it (NONE items; the q4gemm
// launches read only the first pf_items).
uint32_t pf_items_padded(const model::Qwen4ExpDesc& d, uint32_t C) {
  const uint32_t ib = pf_items(d, C), wgm = kernels::experts::kPfMoeI8Wgm;
  return (ib + wgm - 1) / wgm * wgm;
}

PrefillSizes prefill_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows) {
  const size_t C = rows, T = pf_tiles(d, rows), R = T * kPfTm, qsa = std::max<uint32_t>(1u, d.qsa_before(d.layers));
  size_t pn = 0, kslab = 0;
  std::vector<model::Q4LinearId> ids = {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut,
                                        model::Q4LinearId::QsaQkvg, model::Q4LinearId::QsaO};
  if (d.dense()) ids.push_back(model::Q4LinearId::MlpDown);   // (gate||up writes h, not the partials)
  for (model::Q4LinearId id : ids) {
    const model::Q4Linear l = d.linear(id);
    pn = std::max<size_t>(pn, pf_ld(l.shape.N));
    kslab = std::max<size_t>(kslab, size_t(l.shape.K) * kPfSlab);
  }
  if (d.has_ple()) pn = std::max<size_t>(pn, pf_ld(d.ple_kv_n()));
  pn = std::max<size_t>(pn, size_t(d.hc) * d.hidden);   // the MTP head pass's fh rows (Qwen4-27B: past its linears)
  kslab = std::max<size_t>(kslab, size_t(d.hidden) * kPfSlab);                   // the indexer / PLE kv slabs
  kslab = std::max<size_t>(kslab, size_t(d.hc_n()) * pf_ld(d.hc_down_rows()));   // the HC down's one slab
  kslab = std::max<size_t>(kslab, size_t(2) * d.hc_low * d.hc_n());   // the HC up's (past 1024 rows)
  PrefillSizes s;
  s.H = C * d.hc_n() * 2;
  s.xn = C * d.hc_n() * 2;
  s.x = pf_x_rows(d, rows).bytes;
  s.down_f32 = C * pf_ld(d.hc_down_rows()) * 4;   // kernels::residual::pf_hc_down_ld: 512, 768 at q4d's 656 rows
  s.inj = C * d.hc * 4;
  s.partials = C * pn * 4;
  s.slab = kslab * 2;
  s.idx_f32 = C * pf_ld(d.idx_n()) * 4;
  s.idx_q = C * d.idx_heads * d.idx_dim * 4;
  s.scores = (C * (first_len(d, max_len) / d.idx_compress) + std::min<size_t>(C, kernels::sparse_attention::kPfSelDeepRows) *
                                                                 kernels::sparse_attention::kSelCandRow) * 4;   // + the deep select's
  if (d.pool_long) s.scores += sizeof(mqb::blocks::Control);   // the Control of a part of a chunk's rows
  s.lists = qsa * C * kListRow * 4;
  s.diag = qsa * C * 2 * 4;
  s.q16 = C * d.q_n() * 2;
  s.o = size_t(d.q_heads) * pf_head_rows(rows) * d.head_dim * 4;
  s.attn_out = C * d.q_n() * 2;
  s.ab = C * kernels::linear::pf_route_slab_pitch(model::Qwen4ExpDesc::kAbPaddedN) * 4;   // the GEMM's rows, pitch 256
  s.gdn = gdn_scratch_sizes(rows).total();
  s.logits = C * kernels::linear::pf_route_slab_pitch(d.router_n()) * 4;                  // ... and the router's, pitch 768
  s.routes = size_t(d.layers) * C * kRouteWords * 4;
  s.hdr = size_t(kPfHdrWords) * 4;
  s.tiles = T * 2 * 4;
  s.row_tok = R * 4;
  s.pair_row = line(C * d.top_k * 4);
  s.xg = std::max(R * d.hidden * 2, 2 * C * d.hc_n() * 2);   // also the PLE gate's gated / gn rows
  s.h = d.dense() ? C * d.dense_inter * 2 : R * d.moe_inter * 2;   // a dense MLP's h [C][I]
  // an int3 layer's SwiGLU rows fp32 under q4_int3 (the gate||up writes them, experts_rotate_int3_h_quant reads them)
  if (pf_fp32(d, mqb::prefill::kQ4Int3)) s.h = R * d.moe_inter * 4;
  s.y = C * d.hidden * 2;
  s.ple_ids = line(C * d.ple_heads * 8);   // one line without a PLE layer
  s.cnt = line((C + 63) / 64 * d.experts * 4);
  s.items = size_t(pf_items_padded(d, rows)) * 16;
  return s;
}

bool pf_fp32(const model::Qwen4ExpDesc& d, uint32_t op, bool tp) {
  const bool by_default =
      !(tp && d.name == "qwen4-35b-a3b" && (op & (mqb::prefill::kQ4Head | mqb::prefill::kQ4Gate | mqb::prefill::kQ4ExpertH)));
  return d.pf_int8 && !d.dense() && (op != mqb::prefill::kQ4Int3 || d.forms.any_int3()) &&
         mqb::prefill::fp32_op(mqb::prefill::Fp32Op(op), by_default);
}

PfXRows pf_x_rows(const model::Qwen4ExpDesc& d, uint32_t rows) {
  const size_t R = rows, H = d.hidden;
  PfXRows x;
  x.bytes = R * H * 2;
  if (!pf_fp32(d, mqb::prefill::kQ4MixerX) && !pf_fp32(d, mqb::prefill::kQ4ExpertX) && !pf_fp32(d, mqb::prefill::kQ4Int3))
    return x;
  x.xf = x.bytes;
  x.q = x.xf + R * H * 4;
  x.s = x.q + R * std::max<size_t>(mqb::prefill::int8_padded_k(d.hidden), H);
  x.bytes = x.s + R * (H / 64) * 4;
  if (pf_fp32(d, mqb::prefill::kQ4Int3)) {
    x.qr = x.bytes;
    x.sr = x.qr + R * H;
    x.bytes = x.sr + R * (H / 64) * 4;
  }
  return x;
}

bool pf_select_deep(uint32_t pos, uint32_t C) {
  return C <= kernels::sparse_attention::kPfSelDeepRows && (pos + C) / kernels::sparse_attention::kBlock >=
      kernels::sparse_attention::kSelDeep;
}

namespace {
constexpr model::Q4LinearId kMixerLinears[] = {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut,
                                              model::Q4LinearId::QsaQkvg, model::Q4LinearId::QsaO};
}  // namespace
uint32_t pf_int8_max_k(const model::Qwen4ExpDesc& d) {
  uint32_t k = 0;
  for (model::Q4LinearId id : kMixerLinears) k = std::max(k, mqb::prefill::int8_padded_k(d.linear(id).shape.K));
  return k;
}
size_t pf_int8_bytes(const model::Qwen4ExpDesc& d, uint32_t rows) {
  if (!d.pf_int8) return 0;
  const mqb::prefill::Int8ScratchSizes sc = mqb::prefill::int8_scratch_sizes(pf_int8_max_k(d), rows);
  size_t b = sc.xq + sc.xs + sc.w8 + hc_up_i8_bytes(d, 0, d.layers);
  std::vector<uint32_t> ks;
  for (model::Q4LinearId id : kMixerLinears) {
    const mqb::blocks::GemvShape sh = d.linear(id).shape;
    const bool qsa = id == model::Q4LinearId::QsaQkvg || id == model::Q4LinearId::QsaO;
    uint32_t layers = 0;
    for (uint32_t l = 0; l < d.layers; ++l) layers += d.is_qsa(l) == qsa;
    b += size_t(layers) * sh.N * 8;   // ws + inv, fp32
    const uint32_t kq = mqb::prefill::int8_padded_k(sh.K);
    if (std::find(ks.begin(), ks.end(), kq) == ks.end()) ks.push_back(kq);
  }
  for (uint32_t kq : ks) b += size_t(kq) * 4 + size_t(kq / 32) * 4;   // the signs, fp32 and bits
  return b;
}
size_t prefill_state(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows) {
  return prefill_sizes(d, max_len, rows).total() + mqb::experts::table_bytes(d.layers, d.experts) + pf_int8_bytes(d, rows);
}

size_t mixer_slab_bytes(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end) {
  if (card.forms.dense != model::Q4Form::Int4) return 0;
  size_t bytes = 0;
  const uint32_t qa = count_qsa(card, first, end);
  for (const model::Q4LinearId id : kMixerLinears) {
    const bool qsa = id == model::Q4LinearId::QsaQkvg || id == model::Q4LinearId::QsaO;
    const uint32_t layers = qsa ? qa : end - first - qa;
    const mqb::blocks::GemvShape shape = card.linear(id).shape;
    // the int8 pass: each slab's rotated int8 columns (linear_prompt_int8_requant's [Kq / 4][slab] words, the slabs back to back)
    bytes += card.pf_int8 ? size_t(layers) * mqb::prefill::int8_padded_k(shape.K) * shape.N
                          : size_t(layers) * shape.K * pf_ld(shape.N) * sizeof(uint16_t);
  }
  return bytes;
}

size_t hc_slab_bytes(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end) {
  const size_t up = card.pf_int8 ? 0 : size_t(2) * card.hc_low;
  return size_t(end - first) * 2 * card.hc_n() * (pf_ld(card.hc_down_rows()) + up) * 2;
}
size_t hc_up_i8_bytes(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end) {
  return card.pf_int8 ? size_t(end - first) * 2 * card.hc_n() * (card.hc_low + sizeof(float)) : 0;
}

namespace {
// Per device `size(card, its plan)` where it still fits, added to its prompt scratch; else 0.
template <class Size>
std::array<size_t, model::kQ4TpCards> reserve(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                              std::vector<DevicePlan>& plan,
                                              const std::array<size_t, model::kQ4TpCards>& capacity, Size&& size) {
  std::array<size_t, model::kQ4TpCards> bytes{};
  for (DevicePlan& dp : plan)
    if (const size_t n = size(p.tp ? model::q4_tp_card(d, dp.device) : d, dp); dp.total() + n <= capacity[dp.device]) {
      dp.prefill_scratch += n;
      bytes[dp.device] = n;
    }
  return bytes;
}
}  // namespace

std::array<size_t, model::kQ4TpCards> reserve_mixer_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                          std::vector<DevicePlan>& plan,
                                                          const std::array<size_t, model::kQ4TpCards>& capacity) {
  return reserve(d, p, plan, capacity, [](const model::Qwen4ExpDesc& card, const DevicePlan& dp) {
    return mixer_slab_bytes(card, dp.first, dp.end);
  });
}

std::array<size_t, model::kQ4TpCards> reserve_hc_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                       std::vector<DevicePlan>& plan,
                                                       const std::array<size_t, model::kQ4TpCards>& capacity) {
  return reserve(d, p, plan, capacity, [](const model::Qwen4ExpDesc& card, const DevicePlan& dp) {
    return hc_slab_bytes(card, dp.first, dp.end);
  });
}

std::array<size_t, model::kQ4TpCards> resident_slab_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                          const std::vector<DevicePlan>& plan) {
  std::array<size_t, model::kQ4TpCards> bytes{};
  for (const DevicePlan& dp : plan) {
    const model::Qwen4ExpDesc card = p.tp ? model::q4_tp_card(d, dp.device) : d;
    bytes[dp.device] = mixer_slab_bytes(card, dp.first, dp.end) + hc_slab_bytes(card, dp.first, dp.end);
  }
  return bytes;
}

bool fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes) {
  for (const DevicePlan& dp : p)
    if (dp.total() > device_bytes[dp.device]) return false;
  return true;
}

void require_fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes) {
  if (fits(p, device_bytes)) return;
  size_t host = 0;
  std::string per;
  for (const DevicePlan& dp : p) {
    host += dp.host_experts;
    per += std::format("; device {}: {} B ({}: weights {}, KV {}, state {}) against {} B ({})", dp.device, dp.total(),
                       gb(dp.total()), gb(dp.weights), gb(dp.kv), gb(dp.state), device_bytes[dp.device],
                       gb(device_bytes[dp.device]));
  }
  throw std::runtime_error(std::format("the model does not fit {} card(s){}: its weights, KV and scratch need more than "
                                       "the cards hold{} - use a shorter --max-len or fewer requests",
                                       p.size(),
                                       host ? " even with " + gb(host) + " of routed experts in pinned host memory" : "",
                                       per));
}

// --- the routed experts ------------------------------------------------------------------------------------
mqb::experts::Budget expert_budget(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, const std::vector<DevicePlan>& plan,
                                   const std::array<size_t, model::kQ4TpCards>& device_bytes) {
  const model::Qwen4ExpDesc c = p.tp ? model::q4_tp_card(d, 0) : d;
  mqb::experts::Budget b;
  b.experts = d.experts;
  size_t each = 0, int3 = 0, reads = 0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    const size_t expert = d.experts ? q4_expert_bytes(c, l) : 0;
    each += expert;
    if (d.forms.int3(l)) int3 += expert;
    b.first.push_back(d.forms.int3(l));
    reads += q4_layer_read_per_token(c, l);
  }
  const size_t routed = each * d.experts;
  b.read_routed = each * d.top_k;
  b.read_other = reads - b.read_routed + q4_final_mixer_bytes(c) + q4_lm_head_bytes(c, true);
  for (uint32_t r = 0; r < p.devices; ++r) {
    const size_t total = plan[r].total();
    if (routed > total) throw std::logic_error("qwen4exp::expert_budget: the routed blocks exceed the device's plan");
    b.add(device_bytes[r], total - routed, each, int3, q4_expert_bytes_max(c));   // counted by the largest layer's
  }
  return b;
}

size_t host_bytes(const mqb::experts::Tier& t, const model::Qwen4ExpDesc& card) {
  return t.host_bytes([&](uint32_t l) { return q4_expert_bytes(card, l); });
}

void apply_tier(std::vector<DevicePlan>& p, const model::Qwen4ExpDesc& d, const mqb::experts::Tier& t) {
  if (t.layers != d.layers || t.experts != d.experts)
    throw std::logic_error("qwen4exp::apply_tier: the tier is not this descriptor's layers x experts");
  for (DevicePlan& dp : p) {
    dp.vram_experts = dp.routed_experts = 0;
    uint32_t lo = d.experts;   // the read ahead's two buffers: the layer with the most misses
    for (uint32_t l = 0; l < d.layers; ++l) {
      dp.vram_experts += t.n_vram(l);
      dp.routed_experts += d.experts;
      lo = std::min(lo, t.n_vram(l));
    }
    dp.host_experts = host_bytes(t, d);
    dp.weights -= dp.host_experts;
    dp.model -= dp.host_experts;
    dp.prefill_scratch += 2 * mqb::experts::ahead_buffer(d.experts, lo, q4_expert_bytes_max(d));
  }
}

// --- tensor parallel ---------------------------------------------------------------------------------
mqb::fiber::tp::Layout tp_moe_layout(const model::Qwen4ExpDesc& one) {
  const kernels::ShapeSet& sh = kernels::shapes(one);
  if (one.dense()) return mqb::fiber::tp::Layout{one.hidden, kTpOutSlices, kernels::cards::tp_out_fold_g(sh)};
  return mqb::fiber::tp::Layout{one.hidden, one.top_k + 1, kernels::experts::tp_moe_fold_g(sh)};
}

mqb::fiber::tp::Layout tp_out_layout(const model::Qwen4ExpDesc& one, uint32_t M) {
  return mqb::fiber::tp::Layout{one.hidden, 1, one.hidden / 32, std::max(M, kWideRows)};
}

Landings landings_of(const model::Qwen4ExpDesc& one, uint32_t rows) {
  const bool wide = rows > kVerifyRows;
  const mqb::fiber::tp::Layout mixers = tp_out_layout(one, rows);
  // a wide list's box (experts_step_table_finish_mail: routed || shared fp32 [rows][2][hidden]) in the landing's data words
  const mqb::fiber::tp::Layout experts = wide ? mqb::fiber::tp::Layout{2 * one.hidden, 1, 2 * one.hidden / 128, rows}
                                              : tp_moe_layout(one);
  return {mixers.total_bytes(), mixers.counter_bytes(), experts.total_bytes(), experts.counter_bytes(),
          wide ? 0 : size_t(one.top_k + 1) * kVerifyRows * one.hidden * 4};
}

PfDevSizes pf_dev_sizes(const model::Qwen4ExpDesc& one, uint32_t cards, uint32_t rows, bool head) {
  PfDevSizes s;
  if (head) s.mtp_R = mtp_prefill_R_bytes(one, rows);
  if (cards == 1) return s;
  // kTpPfChunks chunks in flight - each its fold slots, every one past the first its residual rows, inject weights and
  // selection rows of one QSA layer (the indexer split by rows) and x rows (the gated residuals split by rows)
  s.fold = size_t(kTpPfChunks) * 2 * 2 * rows * one.hidden * 4;
  s.yf = size_t(pf_tiles(one, rows)) * kPfTm * one.hidden * 2;   // the down's bf16 rows
  s.H1 = size_t(kTpPfChunks - 1) * rows * one.hc_n() * 2;
  s.inj1 = size_t(kTpPfChunks - 1) * rows * one.hc * 4;
  s.lists1 = size_t(kTpPfChunks - 1) * rows * kListRow * 4;
  s.packed = size_t(kTpPfChunks) * tp_packed_rows(rows) * kListPacked * 4;
  s.x1 = size_t(kTpPfChunks - 1) * pf_x_rows(one, rows).bytes;
  s.route_rows = size_t(kTpPfChunks) * rows * kRouteWords * 4;   // each chunk's landing route rows (Q4Lane::routes)
  s.ple_ring = size_t(kTpPfChunks) * kPleRing * one.hc_n() * 2;   // each chunk's landing PLE conv ring (Q4Lane::ple_ring)
  if (one.forms.any_int3())   // each chunk's SwiGLU rotation words from the peer (Q4Lane::rot_box): 64 a routed row
    s.rot_box = size_t(kTpPfChunks) * pf_tiles(one, rows) * kPfTm * 64 * 4;
  if (head) {   // the head's pass on its card
    s.mtp_part = size_t(rows) * pf_ld(one.qkvg_n()) * 4;
    s.mtp_q16 = size_t(rows) * one.q_n() * 2;
  }
  return s;
}

PfRotKeep pf_rot_keep(const model::Qwen4ExpDesc& card, uint32_t rows) {
  const size_t T = size_t(pf_tiles(card, rows)) * kPfTm, I = card.moe_inter;
  PfRotKeep k;
  k.h = size_t(rows) * card.hc_n() * 4;
  k.hq = k.h + T * I * (pf_fp32(card, mqb::prefill::kQ4Int3) ? 4 : 2);
  k.send = k.hq + (card.pf_int8 ? T * (I + I / 64 * 4) : 0);
  k.end = k.send + (card.forms.any_int3() ? T * 64 * 4 : 0);
  return k;
}
bool pf_moe_two_parts(const model::Qwen4ExpDesc& card, uint32_t rows) {
  return !card.dense() && pf_rot_keep(card, rows).end <= prefill_sizes(card, kPfC, rows).xg;
}
bool pf_rot_two_parts(const model::Qwen4ExpDesc& card, uint32_t rows) {
  return card.forms.any_int3() && pf_moe_two_parts(card, rows);
}

bool tp_i8_sums(const model::Qwen4ExpDesc& d, uint32_t C) {
  return !d.dense() && kernels::experts::pf_moe_i8_built(kernels::experts::expert_dims(d)) &&
         mqb::fiber::UbersMeerFiber::sums_int8(model::q4_settings(d).prompt.exchange, kTpCards, d.pf_int8) &&
         (d.pf_int8 || C > mqb::prefill::kPfSmallMaxRows);
}
mqb::fiber::UbersMeerSums tp_i8_sum(const model::Qwen4ExpDesc& d, uint32_t rows) {
  return mqb::fiber::UbersMeerSums({.cards = kTpCards, .width = d.hidden, .rows = rows, .form = mqb::fiber::UbersMeerFiber::Form::Int8,
                                    .quantiser = kernels::experts::int8_quantiser(d.hidden)});
}
TpI8Slot tp_i8_slot(const model::Qwen4ExpDesc& d, uint32_t rows) {
  const size_t v = size_t(rows) * d.hidden, part = tp_i8_sum(d, rows).bytes();
  return {{0, 2 * v}, {4 * v, 4 * v + part}};
}

// --- the prompt pass's chunk rows ------------------------------------------------------------------------------
size_t pf_lend_bytes(const model::Qwen4ExpDesc& c, uint32_t max_len, uint32_t rows, const model::Qwen4ExpDesc* tp_one,
                     size_t ring) {
  const PrefillSizes s = prefill_sizes(c, max_len, rows);   // what Units::lend lends
  size_t b = s.xg + s.h + s.partials + s.slab + s.gdn + s.o + s.q16 + s.attn_out + s.idx_f32 + s.xn + s.x + s.down_f32 +
             s.y + 2 * ring;
  if (tp_one) {   // the chunks' fold slots and the down GEMM's rows
    const PfDevSizes t = pf_dev_sizes(*tp_one, kTpCards, rows, false);
    b += t.fold + t.yf;
    if (rows > kPfC) {   // and the prompt-only rows' tails past a kPfC-row walk's bytes
      const PrefillSizes n = prefill_sizes(c, max_len, kPfC);
      const PfDevSizes tn = pf_dev_sizes(*tp_one, kTpCards, kPfC, false);
      b += (t.H1 - tn.H1) + (t.lists1 - tn.lists1) + (s.H - n.H) + (s.idx_q - n.idx_q) + (s.scores - n.scores) +
           (s.lists - n.lists) + (s.ab - n.ab) + (s.logits - n.logits);
    }
  } else if (rows > kPfC) {   // the prompt-only rows past a kPfC-row walk's bytes
    const PrefillSizes n = prefill_sizes(c, max_len, kPfC);
    b += (s.H - n.H) + (s.idx_q - n.idx_q) + (s.ab - n.ab) + (s.logits - n.logits);
  }
  return b;
}

uint32_t pf_widest_built(const model::Qwen4ExpDesc& d, bool tp, bool ple_bf16_scale,
                         std::function_ref<bool(const std::string&)> built) {
  uint32_t widest = kPfC;
  for (const uint32_t w : {kPfCWide, uint32_t(8192), kPfCMax}) {
    std::vector<std::string> v =
        tp ? kernels::tp_prefill_variants(d, ple_bf16_scale, w) : kernels::prefill_variants(d, ple_bf16_scale, w);
    if (ple_bf16_scale) v.push_back(kernels::embedding::pf_ple_gather_variant(true, w, true, kernels::shapes(d)));   // --n-gram-location ssd
    if (!std::all_of(v.begin(), v.end(), built)) break;
    widest = w;
  }
  return widest;
}

uint32_t pf_asked_rows(uint32_t C, uint32_t widest) {
  const uint32_t rows = pf_wide_rows(C);
  if (rows > widest)
    throw std::runtime_error(std::format("--prefill-chunk {:d}: this model's prompt pass takes at most {:d} rows", C,
                                         widest));
  return rows;
}

double lent_step_ms(const model::Qwen4ExpDesc& d, mqb::experts::Budget b, uint32_t max_len, uint32_t rows,
                    const std::vector<uint32_t>* counts, bool cpu) {
  const bool tp = b.cards.size() > 1;
  const model::Qwen4ExpDesc c = tp ? model::q4_tp_card(d, 0) : d;
  // decode's residents: the budget's room plus what the prompt scratch lends between prompts (the fill's rank either way)
  if (model::q4_settings(d).experts->lends(mqb::experts::Memory::Prompt))
    for (mqb::experts::Budget::Card& x : b.cards)
      if (x.room.bytes > 0) x.room.bytes += pf_lend_bytes(c, max_len, rows, tp ? &d : nullptr, x.ahead);
  const double h = mqb::experts::fill(b, 0, counts).share(counts ? std::span<const uint32_t>(*counts) : std::span<const uint32_t>());
  return mqb::experts::token_ms(b.read_other, b.read_routed, h, cpu && !tp);
}

// --- the MTP head, the verify and draft lists ---------------------------------------------------------
MtpSizes mtp_sizes(const model::Qwen4ExpDesc& d, uint32_t /*max_len*/, uint32_t rows) {
  const size_t R = rows;
  MtpSizes s;
  s.hctl = sizeof(mqb::blocks::Control);
  // the head's K / V, scales and keys are the pool's (pool_sizes' mtp_*): a line each here
  s.kv = line(0);
  s.kv_scale = line(0);
  s.idx_keys = line(0);
  s.idx_tail = size_t(kIdxTail) * d.idx_dim * 2;
  s.list = size_t(kListRow) * 4;
  s.diag = line(2 * 4);
  s.hh = (1 + R) * d.hc_n() * 2;
  s.xe = R * d.hidden * 2;
  s.xh = R * d.hc_n() * 2;
  s.fe = R * d.hidden * 4;
  s.fh = R * d.hc * d.hidden * 4;
  s.logits = size_t(kMaxDraft) * d.vocab * 4;
  s.routes = size_t(kMaxDraft) * kRouteWords * 4;   // draft step i's route row (the head's MoE)
  return s;
}

size_t gdn_pend_layer_bytes(const model::Qwen4ExpDesc& d) {
  return size_t{64} * (d.gdn_k_heads + d.gdn_v_heads) * d.gdn_head * 2 + size_t{64} * d.gdn_v_heads * 2 * 4;
}
size_t gdn_pend_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p) {
  const uint32_t gdn = p.layers - d.qsa_before(p.layers);
  return line(size_t(gdn) * 2 * gdn_pend_layer_bytes(d));
}

size_t ple_verify_bytes(const model::Qwen4ExpDesc& d, uint32_t rows) {
  return d.has_ple() ? 2 * size_t(rows) * d.hc_n() * 2 : 0;
}

VerifySizes verify_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t rows) {
  VerifySizes s;
  s.gdn_pend = gdn_pend_bytes(d, p);
  s.ple_gated = s.ple_gn = ple_verify_bytes(d, rows) / 2;
  if (rows > kVerifyRows) s.wide_idx = size_t(d.qsa_before(p.layers)) * rows * d.idx_n() * 4;
  return s;
}

uint32_t pool_pages(const model::Qwen4ExpDesc& d, uint32_t max_len) {
  if (d.pool_pages != 0) return d.pool_pages;
  const uint32_t seg = std::max<uint32_t>(d.pool_seg, 1);
  return (mqb::mnemosyne::kv_pages(max_len) + seg - 1) / seg * seg;
}

size_t tree_keys_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p) {
  constexpr size_t page = 64 * 1024;
  return d.draft_trees ? (d.qsa_before(p.layers) * kTreeKeys * idx_key_slot_bytes(d) + page - 1) / page * page : 0;
}

PoolSizes pool_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                     const model::Qwen4ExpDesc* head, uint32_t pages) {
  const uint32_t most = kQ4TpCards * q4_settings(d).requests_a_card;
  if (d.seqs > most)
    throw std::invalid_argument("qwen4exp::pool_sizes: " + std::to_string(d.seqs) + " requests, at most " +
                                std::to_string(most));
  const size_t rows = pool_rows_at(pages != 0 ? pages : pool_pages(d, max_len));
  const size_t qsa = d.qsa_before(p.layers);
  PoolSizes s;
  s.kv = line(qsa * rows * 2 * kv_row_bytes(d));
  s.kv_scale = line(qsa * rows * 2 * kv_scale_row_bytes(d));
  s.idx_keys = line(qsa * (rows / d.idx_compress) * idx_key_slot_bytes(d) + tree_keys_bytes(d, p));
  s.mtp_kv = line(head ? rows * 2 * kv_row_bytes(*head) : 0);
  s.mtp_kv_scale = line(head ? rows * 2 * kv_scale_row_bytes(*head) : 0);
  s.mtp_idx_keys = line(head ? rows / d.idx_compress * idx_key_slot_bytes(*head) : 0);
  s.page_table = size_t(d.seqs) * mqb::mnemosyne::kv_pages(max_len) * 4;
  s.rope = d.pool_long ? d.rope_table_bytes(uint32_t(rows)) : 0;
  s.scores = size_t(d.pool_long) * (max_len / d.idx_compress + kernels::sparse_attention::kSelCandRow) * 4;
  return s;
}

std::vector<size_t> pool_page_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                    const model::Qwen4ExpDesc* head) {
  std::vector<size_t> b;
  const auto kv = [&](const model::Qwen4ExpDesc& x) {
    b.push_back(size_t(mqb::mnemosyne::kKvPage) * kv_row_bytes(x));   // K
    b.push_back(size_t(mqb::mnemosyne::kKvPage) * kv_row_bytes(x));   // V
    if (kv_scale_row_bytes(x) != 0) {
      b.push_back(size_t(mqb::mnemosyne::kKvPage) * kv_scale_row_bytes(x));
      b.push_back(size_t(mqb::mnemosyne::kKvPage) * kv_scale_row_bytes(x));
    }
    b.push_back(size_t(mqb::mnemosyne::kKvPage / d.idx_compress) * idx_key_slot_bytes(x));
  };
  for (uint32_t l = 0; l < p.layers; ++l)
    if (d.is_qsa(l)) kv(d);
  if (head) kv(*head);
  if (d.pool_long) b.push_back(d.rope_table_bytes(mqb::mnemosyne::kKvPage));
  return b;
}

mqb::experts::Segment pool_seg(const model::Qwen4ExpDesc& d, bool tp, bool mtp) {
  std::vector<std::vector<size_t>> cards;
  for (uint32_t r = 0; r < (tp ? model::kQ4TpCards : 1u); ++r) {
    const model::Qwen4ExpDesc c = tp ? model::q4_tp_card(d, r) : d;
    cards.push_back(pool_page_bytes(c, model::Q4Placement::one(c), mtp && (!tp || r == 1) ? &d : nullptr));
  }
  return mqb::experts::segment_of(cards);
}

// --- prefix-cache snapshots ---------------------------------------------------------------------------
namespace {
size_t key_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.idx_dim) * 2; }            // 256: a raw key (a block key: idx_key_slot_bytes)
size_t conv_row_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.conv_rows()) * 2; }   // 20,480
size_t ple_row_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.hc_n()) * 2; }         // 20,480
// Layer l's index among the layers of its kind (QSA or GDN): its slice of the group.
uint32_t on_device_index(const model::Qwen4ExpDesc& d, uint32_t l) { return d.is_qsa(l) ? d.qsa_before(l) : d.gdn_before(l); }
uint32_t slot_of(int64_t q, uint32_t slots) { return uint32_t(((q % int64_t(slots)) + int64_t(slots)) % int64_t(slots)); }
// Ring rows of positions [q0, q1) of a `slots`-slot ring of `row`-byte rows at `base` (slot q % slots), split where
// the slots wrap; a position below 0 is a zero run of its own slot (so a load writes the host's bytes back there).
void ring_rows(std::vector<SnapRun>& runs, SnapTensor t, size_t base, size_t row, uint32_t slots,
               int64_t q0, int64_t q1) {
  for (int64_t q = q0; q < q1;) {
    const uint32_t slot = slot_of(q, slots);
    if (q < 0) {
      runs.push_back({t, base + size_t(slot) * row, row, true, false});
      ++q;
      continue;
    }
    const uint32_t n = uint32_t(std::min<int64_t>(q1 - q, int64_t(slots - slot)));
    runs.push_back({t, base + size_t(slot) * row, size_t(n) * row, false, false});
    q += n;
  }
}
// The open block's raw keys of positions [4 floor(o / 4), o) (slot q % kIdxTail), then pad rows to kSnapTailRows.
void tail_rows(std::vector<SnapRun>& runs, const model::Qwen4ExpDesc& d, SnapTensor t, size_t base,
               int64_t o) {
  const size_t row = key_bytes(d);
  const int64_t b = o <= 0 ? 0 : o / d.idx_compress * d.idx_compress;
  const uint32_t n = o <= 0 ? 0 : uint32_t(o - b);
  ring_rows(runs, t, base, row, kIdxTail, b, b + n);
  if (n < kSnapTailRows) runs.push_back({t, 0, size_t(kSnapTailRows - n) * row, false, true});
}
}  // namespace

size_t state_snapshot_bytes(const model::Qwen4ExpDesc& d, bool mtp) {
  const size_t gdn = d.gdn_before(d.layers), qsa = d.qsa_before(d.layers);
  size_t b = gdn * (gdn_state_bytes_per_layer(d) + size_t(d.conv_taps - 1) * conv_row_bytes(d));
  if (d.ple_layer < d.layers) b += 2 * 4 + size_t(d.ple_ring()) * ple_row_bytes(d);
  b += qsa * kSnapTailRows * key_bytes(d);
  if (mtp) b += kSnapTailRows * key_bytes(d) + size_t(d.hc_n()) * 2;
  return b;
}

size_t kv_snapshot_bytes(const model::Qwen4ExpDesc& d, uint32_t begin, uint32_t end, bool mtp) {
  const size_t layers = size_t(d.qsa_before(d.layers)) + (mtp ? 1 : 0);
  const size_t n = end - begin, blocks = end / d.idx_compress - begin / d.idx_compress;
  return layers * (n * 2 * (kv_row_bytes(d) + kv_scale_row_bytes(d)) + blocks * idx_key_slot_bytes(d));
}

std::vector<SnapRun> state_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t pos, bool mtp) {
  model::validate(p, d);
  std::vector<SnapRun> runs;
  const int64_t P = pos;
  // GDN states, layer order (a layer's whole state: one run).
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.is_qsa(l)) continue;
    runs.push_back({SnapTensor::GdnState, size_t(on_device_index(d, l)) * gdn_state_bytes_per_layer(d),
                    gdn_state_bytes_per_layer(d), false, false});
  }
  // Their conv rows p - 3 .. p - 1 (kConvRing slots: delta_step's window).
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.is_qsa(l)) continue;
    ring_rows(runs, SnapTensor::ConvRing, size_t(on_device_index(d, l)) * conv_ring_bytes_per_layer(d),
              conv_row_bytes(d), kConvRing, P - int64_t(d.conv_taps - 1), P);
  }
  // The PLE layer: ids p - 1, p - 2 (that order), then its conv rows p - 9 .. p - 1.
  if (d.ple_layer < d.layers) {
    for (int64_t q : {P - 1, P - 2}) runs.push_back({SnapTensor::PleIds, size_t(slot_of(q, kPleRing)) * 4, 4, q < 0, false});
    ring_rows(runs, SnapTensor::PleRing, kPleConvOff, ple_row_bytes(d), kPleRing, P - int64_t(d.ple_ring()), P);
  }
  // QSA layers: the open block's raw keys.
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!d.is_qsa(l)) continue;
    tail_rows(runs, d, SnapTensor::IdxTail, size_t(on_device_index(d, l)) * kIdxTail * key_bytes(d), P);
  }
  if (mtp) {   // the head, one position behind; then R_{p-1}
    tail_rows(runs, d, SnapTensor::MtpIdxTail, 0, P - 1);
    runs.push_back({SnapTensor::MtpHidden, 0, size_t(d.hc_n()) * 2, false, false});
  }
  return runs;
}

}  // namespace model::qwen4
