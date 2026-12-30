#include "model/inkling2/prompt.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "kernels/attention/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/residual/kernels.h"
#include "l0/launches.h"
#include "model/inkling2/state.h"
#include "model/settings.h"

namespace model::inkling2 {
namespace {
constexpr size_t kRouteRow = kernels::experts::kFp4RouteWords * kWord;
constexpr uint32_t kGroups64 = D::hidden / 64;   // the scales of an int8 row with one a 64 columns
constexpr uint32_t kGlueQuantGroup = 144;        // the glue's `_Q` row kernels: nine sub-groups (residual/conv_mix.cl WG_Q)

// Row `row` of a buffer of rows of `row_bytes`.
template <class T>
T* row_at(T* base, size_t row, size_t row_bytes) {
  using Byte = std::conditional_t<std::is_const_v<T>, const std::byte, std::byte>;
  return base ? static_cast<T*>(static_cast<Byte*>(base) + row * row_bytes) : nullptr;
}
// The sums' bf16 kernels: the glue's plain rounding and add.
mqb::fiber::UbersMeerSums sums_of(const Share& s) {
  using Sums = mqb::fiber::UbersMeerSums;
  const bool int8 = cross::Fiber::sums_int8(kInkling2.prompt.exchange, s.part.cards, s.shape.int8_pass);
  return Sums({.cards = s.part.cards, .width = D::hidden, .rows = s.shape.prompt_rows,
               .form = int8 ? Sums::Form::Int8 : Sums::Form::Bf16, .from = Sums::Type::F32, .to = Sums::Type::F32,
               .bf16 = {std::string(kernels::residual::kTpConvMixPrompt), "residual_conv_mix_pack",
                   "residual_conv_mix_tp_sum", 128}});
}
// Where the card's part of a sum lies in the form it crosses in: behind its fp32 rows.
void* packed(const PromptOf<Buffer>& b, uint32_t rows) { return at(b.sum_part, size_t(rows) * D::hidden * kF32); }
}  // namespace

// ---- one unit's recording ------------------------------------------------------------------------------------------

struct Units::Record {
  Units& u;
  Share& s;
  const mqb::prefill::Chunk& chunk;
  Walk& w;
  const PromptOf<Buffer>& b;
  const Into& into;
  const Part& p;
  const uint32_t m;                    // the chunk's rows
  const size_t hidden, arow;           // bytes of its fp32 and bf16 rows
  const bool split;                    // the cards split its rows
  const uint32_t row0, own;            // this card's rows of the work between the products: every row on a whole chunk
  std::vector<Own> parts;              // ... by the parts they are of
  // The int8 pass: which of its operands come from fp32 values (mqb/prefill/fp32_operands.h): the glue rotates and
  // quantises its norms' and its controller's rows itself, the attention stores its gated output as fp32 rows.
  const bool int8, mix_q, control_q, wo_f32;
  const std::string glue;

  Record(Units& units, const mqb::prefill::Chunk& c, Walk& walk)
      : u(units), s(u.s_), chunk(c), w(walk), b(u.lane(w)), into(u.into_), p(s.part), m(c.rows),
        hidden(size_t(m) * D::hidden * kF32), arow(size_t(m) * D::hidden * kBf16), split(c.split.split()),
        row0(split ? c.split.own(p.rank).first : 0), own(split ? c.split.own(p.rank).count : m),
        int8(s.shape.int8_pass), mix_q(int8 && mqb::prefill::fp32_op(mqb::prefill::kInkMix, !p.split())),
        control_q(int8 && mqb::prefill::fp32_op(mqb::prefill::kInkCtrl, !p.split())),
        wo_f32(int8 && mqb::prefill::fp32_op(mqb::prefill::kInkWo, !p.split())),
        glue(p.split() ? kernels::residual::kTpConvMixPrompt : kernels::residual::kConvMixPrompt) {
    for (const mqb::prefill::Part& t : c.parts) {
      const uint32_t first = std::max(t.row0, row0), end = std::min(t.row0 + t.rows, row0 + own);
      if (first < end) parts.push_back({&t, first - t.row0, end - first});
    }
  }

  void* residual(uint32_t slot) const { return at(b.residual, slot * hidden); }
  void* bank(uint32_t slot = 0) const { return at(b.block_bank, slot * hidden); }
  void* activ(uint32_t slot) const { return at(b.inputs, slot * arow); }
  void* raw_k() const { return at(b.conv); }
  void* raw_v() const { return at(b.conv, size_t(m) * p.kv_n() * kF32); }
  void* raw_attn() const { return at(b.conv, 2 * size_t(m) * p.kv_n() * kF32); }
  void* raw_mlp() const { return at(b.conv, 2 * size_t(m) * p.kv_n() * kF32 + hidden); }
  // A request's histories at a visit.
  size_t history_h(const mqb::prefill::Part& t, uint32_t visit) const {
    return s.view(t.request).conv_h + size_t(visit) * kHistory * D::hidden * kF32;
  }
  size_t history_kv(const mqb::prefill::Part& t, uint32_t visit) const {
    return s.view(t.request).conv_kv + size_t(visit) * kHistory * p.kv_n() * kF32;
  }

  // Stream `slot`'s int8 rows and scales (`per` a row), and where they lie in the lane's buffers. Among cards: behind
  // the four bf16 messages, whose buffer holds twice their bytes; the attention streams' scales from the chunk's rows
  // on, past the ones o_proj's quantiser writes.
  cross::Range xq_range(uint32_t slot) const {
    return {cross::kMessages, 4 * arow + size_t(slot) * m * D::hidden, D::hidden};
  }
  cross::Range xs_range(uint32_t slot, uint32_t per) const {
    return {cross::kInt8Scales, size_t(slot + (p.split() && per == 1)) * m * per * kF32, per * kF32};
  }
  void* glue_xq(uint32_t slot, uint32_t row = 0) const {
    const cross::Range r = xq_range(slot);
    return p.split() ? at(b.messages, r.at + row * r.row_bytes) : at(b.int8_rows, (size_t(slot) * m + row) * D::hidden);
  }
  void* glue_xs(uint32_t slot, uint32_t per, uint32_t row = 0) const {
    const cross::Range r = xs_range(slot, per);
    return at(b.int8_scales, r.at + row * r.row_bytes);
  }
  void glue_wrote(uint32_t streams, uint32_t per) {
    w.quantized = nullptr;
    for (uint32_t i = 0; i < 3; ++i)
      w.glue_q[i] = i < streams ? GlueRows{activ(i), glue_xq(i), glue_xs(i, per), per} : GlueRows{};
  }
  // This card's rows of `streams` streams rotated and quantised here, unless the glue did: they cross as int8 rows and
  // scales, half the bytes, and each card quantises its own.
  void quantize_own(uint32_t streams, uint32_t per) {
    if (w.glue_q[0].input == activ(0)) return;
    for (uint32_t i = 0; i < streams; ++i)
      s.launch(into, "linear_prompt_int8_rot256_K" + std::to_string(D::hidden), per == 1 ? "linear_prompt_int8_rot256_quant" : "linear_prompt_int8_rot256_quant_g64",
               16 * D::hidden / 256, own, 1, row_at(activ(i), row0, D::hidden * kBf16), glue_xq(i, row0),
               glue_xs(i, per, row0));
    glue_wrote(streams, per);
  }
  void gather(Crossing& x, uint32_t slot) const {
    if (w.glue_q[slot].input != activ(slot)) {
      x.ranges.push_back({cross::kInputs, slot * arow, D::hidden * kBf16});
    } else {   // every reader of the stream's other rows reads them as int8
      x.ranges.push_back(xq_range(slot));
      x.ranges.push_back(xs_range(slot, w.glue_q[slot].per));
    }
  }

  void linear(const std::string& name, uint32_t rows, const void* input, void* output);
  void mix_norm(const void* last, const void* query, uint32_t queries, const void* q, const void* key, const void* v);
  // The attention's rows whose output convolution, over each request's own rows and history, and partial sum with
  // `prior` the experts' controller takes in first.
  struct Post {
    const void *raw, *taps, *prior;
    uint32_t visit;
  };
  void control(void* last, const void* query, const void* messages, const std::string& layer,
               std::span<const char* const> names, std::array<const void*, 3> norms, bool shared_mix,
               const std::string& form, const Post* post);

  Crossing halfway() const {
    w.halfway = true;
    Crossing x;
    x.none = true;
    return x;
  }

  void embed();
  std::optional<Crossing> attention_glue(const Inkling2Visit& v);
  std::optional<Crossing> attention(const Inkling2Visit& v);
  void keys_and_scores(const Inkling2Visit& v, const std::string& a, const mqb::prefill::Part& t, void* q, void* gate,
                       void* relative, void* sinks, void* kt, void* vt);
  std::optional<Crossing> experts_glue(const Inkling2Visit& v);
  std::optional<Crossing> experts(const Inkling2Visit& v);
  std::optional<Crossing> experts_rest(const Inkling2Visit& v);
  void combine(const Inkling2Visit& v, std::span<const Rows> tiles);
  std::pair<std::vector<Rows>, std::vector<Rows>> tiles() const;
  void visit_end(const Inkling2Visit& v);
  std::optional<Crossing> last();

  void* tap_rows(uint32_t visit) const {
    for (uint32_t i = 0; i + 1 < kTapVisits.size(); ++i)
      if (visit + 1 == kTapVisits[i]) return s.prompt_taps.memory(w.lane, i);
    return nullptr;
  }
  // The attention's bf16 linears, 64 columns of every head's a row: the sinks', and on a full visit k's and v's taps,
  // by the stream they read.
  struct Small {
    const char* name;
    cross::Buffer buffer;
    size_t at;
  };
  std::array<Small, 3> small() const {
    return {{{"attn_sink_proj.weight", cross::kProjections, size_t(m) * (2 * p.q_n() + p.rel_n()) * kF32},
             {"k_sconv.weight_proj", cross::kFullTaps, 0},
             {"v_sconv.weight_proj", cross::kFullTaps, size_t(m) * 64 * kF32}}};
  }
  void* small_out(const Small& o) const {
    return at(o.buffer == cross::kProjections ? b.projections : b.full_taps, o.at);
  }
};

// A prompt linear: the int8 pass's rotated copy, or the shared GEMMs over unpacked bf16 columns.
void Units::Record::linear(const std::string& name, uint32_t rows, const void* input, void* output) {
  if (const auto it = s.rotated.find(name); it != s.rotated.end()) {
    // the input rotated and quantised once, for every linear that shares it; rows and columns past the linear's read
    // as zeros and are not stored
    const auto& [data, K, N, columns] = it->second;
    const void *xq = at(b.int8_rows), *xs = at(b.int8_scales);
    if (const auto g = std::ranges::find(w.glue_q, input, &GlueRows::input); g != w.glue_q.end()) {
      xq = g->xq, xs = g->xs;
    } else if (w.quantized != input) {
      const bool f32_rows = b.int8_f32 && input == b.int8_f32->ptr();
      s.launch(into, "linear_prompt_int8_rot256_K" + std::to_string(K) + (f32_rows ? "_F32" : ""), "linear_prompt_int8_rot256_quant", 16 * K / 256, rows, 1,
               input, at(b.int8_rows), at(b.int8_scales));
      w.quantized = input;
      w.glue_q = {};
    }
    mqb::blocks::Int8Product{.K = K, .N = N}.record(s.kernels, into, rows, xq, xs, data, columns,
                                               data + size_t(K) * columns, N, output, N);
    return;
  }
  const auto& t = s.tensor(name);
  const void* weights = s.weight(name);
  // The GEMMs address whole row tiles: the rows past the last one go through buffers of their own, away from the
  // matrices that lie right behind the input and the output.
  const bool large = rows > 1024 && t.N % 256 == 0;
  const uint32_t tile = large ? 256 : 16, whole = rows / tile * tile, tail = rows - whole;
  if (tail) {
    const size_t row = t.K * kBf16;
    into.list.copy(at(b.linear_tail_input), row_at(input, whole, row), tail * row);
    into.list.fill(at(b.linear_tail_input, tail * row), 0, (tile - tail) * row);
  }
  // A linear's whole N at once where the slab holds it and a tail's padded tile fits its buffer. Between
  // kWholeSmallRows and 1,024 rows linear_prompt_bf16_short is slower over a whole N than over 1,024 columns a launch: a pass of
  // 1,024 rows 30k deep takes 307 ms with the whole N and 281 without, of 256 rows 170 and 163, of 59 rows 131 and 135.
  // Among cards, whose linears are half as wide, only on large chunks (2.4 to 2.7 % slower at 256 and 1,000 rows, 1.5 %
  // faster at 4,096).
  constexpr uint32_t kWholeSmallRows = 128;
  const bool whole_n = (large || (!p.split() && rows <= kWholeSmallRows)) &&
                       b.linear_slab->size() >= size_t(t.K) * t.N * kBf16 &&
                       (!tail || size_t(tile) * t.N * kF32 <= b.linear_tail_output->size());
  const uint32_t step = whole_n ? t.N : kPromptSlab;
  void* slab = at(b.linear_slab);
  for (uint32_t n0 = 0; n0 < t.N; n0 += step) {
    const uint32_t width = std::min(step, t.N - n0);
    const float* scales = t.scales ? static_cast<const float*>(s.scales(name)) + n0 : nullptr;
    const mqb::blocks::DenseProduct product{.K = t.K, .small_most = large ? 0u : UINT32_MAX,
                                       .column_scales = scales, .narrow = kNarrowTile};
    const auto project = [&](const void* a, void* c, uint32_t height, uint32_t room, uint32_t pitch) {
      product.record(s.kernels, into, height, room, a, slab, width, c, pitch);
    };
    s.launch(into, "linear_unpack_tiles_1024", "linear_unpack_tiles_1024", 64, width / 64, t.K / 8, weights, slab, t.K, n0, width,
             uint32_t(scales != nullptr));
    float* to = static_cast<float*>(output) + n0;
    if (whole) project(input, to, whole, whole, t.N);
    if (tail) {
      project(at(b.linear_tail_input), at(b.linear_tail_output), tail, tile, width);
      s.launch(into, "linear_unpack_tiles_1024", "linear_unpack_tail_1024", 64, width / 64, tail, at(b.linear_tail_output),
               to + size_t(whole) * t.N, width, t.N);
    }
  }
}

void Units::Record::mix_norm(const void* last, const void* query, uint32_t queries, const void* q, const void* key,
                             const void* v) {
  if (!mix_q) {
    s.launch(into, glue, "residual_conv_mix_depth_norm", 128, queries, own, bank(), query, activ(0), w.finished + 1, m, s.desc.eps,
             q, key, v, last, row0);
    return;
  }
  s.launch(into, glue + "_Q", "residual_conv_mix_depth_norm", kGlueQuantGroup, queries, own, bank(), query, activ(0),
           w.finished + 1, m, s.desc.eps, q, key, v, last, row0, glue_xq(0), glue_xs(0, 1));
  glue_wrote(queries, 1);
}

// The controller over `names`' streams, its first row into `last` where it takes the attention's rows in. `form` "_Q" /
// "_Q64": it rotates and quantises its rows, its mixes fp32 between its two kernels.
void Units::Record::control(void* last, const void* query, const void* messages, const std::string& layer,
                            std::span<const char* const> names, std::array<const void*, 3> norms, bool shared_mix,
                            const std::string& form, const Post* post) {
  const std::string cg = glue + form;
  const auto streams = uint32_t(names.size());
  const size_t mixed_row = D::hidden * (form.empty() ? kBf16 : kF32), row = D::hidden * kF32;
  void *mixed = at(b.controller), *cat = at(b.controller, 3 * hidden), *low = at(b.controller, 12 * hidden);
  if (post) {
    for (const Own& o : parts) {
      const uint32_t r = o.part->row0;
      s.launch(into, cg, "residual_conv_mix_cat", 128, streams, o.rows, row_at(bank(), r, row), row_at(last, r, row), query,
               row_at(messages, r, D::hidden * kBf16), row_at(mixed, r, mixed_row), row_at(cat, r, 2 * D::hidden * kBf16),
               w.finished + 1, m, uint32_t(shared_mix), s.desc.eps, row_at(post->raw, r, row),
               at(s.state.conv_attn, history_h(*o.part, post->visit)), post->taps, row_at(post->prior, r, row), o.first);
    }
  } else if (shared_mix) {   // a window visit's: one mixed row for its three streams
    s.launch(into, cg, "residual_conv_mix_prompt_cat", 128, own, 1, bank(), last, query, messages, mixed, cat, w.finished + 1, m,
             s.desc.eps, row0);
  } else {
    s.launch(into, cg, "residual_conv_mix_cat", 128, streams, own, bank(), last, query, messages, mixed, cat, w.finished + 1, m,
             0u, s.desc.eps, nullptr, nullptr, nullptr, nullptr, row0);
  }
  std::array<const void*, 6> gates{};
  for (uint32_t i = 0; i < streams; ++i) {
    const std::string prefix = layer + "controllers." + names[i] + ".";
    void* low_f32 = at(b.route_logits, size_t(row0) * D::controller_rank * kF32);
    linear(prefix + "down_weight", own, row_at(cat, size_t(i) * m + row0, 2 * D::hidden * kBf16), low_f32);
    s.launch(into, glue, "residual_conv_mix_pack", 64, own * D::controller_rank / 64, 1, low_f32,
             row_at(low, size_t(i) * m + row0, D::controller_rank * kBf16));
    gates[i] = s.weight(prefix + "forget_weight");
    gates[3 + i] = s.weight(prefix + "gain_weight");
  }
  const auto blend = [&](const auto&... rows) {
    s.launch(into, cg, "residual_conv_mix_prompt_controller", 128, (own + 7) / 8, streams, low, mixed, messages, activ(0), gates[0],
             gates[1], gates[2], gates[3], gates[4], gates[5], norms[0], norms[1], norms[2], m, s.desc.eps, row0,
             rows...);
  };
  if (form.empty()) return blend();
  const uint32_t per = form == "_Q64" ? kGroups64 : 1;
  blend(glue_xq(0), glue_xs(0, per));
  glue_wrote(streams, per);
}

void Units::Record::embed() {
  s.launch(into, glue, "residual_conv_mix_embed_norm", 128, m, 1, w.ids, s.weight(kRoot + "embed.weight"),
           s.weight(kRoot + "embed_norm.weight"), w.current, s.desc.eps);
  for (size_t i = 0; i < chunk.parts.size(); ++i) u.inject_media(w.current, chunk.parts[i], w.media[i]);
}

// The depth mix or the controller and the norms in front of a visit's attention; on a split chunk this card's rows of
// their output cross to the other cards.
std::optional<Units::Crossing> Units::Record::attention_glue(const Inkling2Visit& v) {
  const uint32_t l = v.layer;
  const std::string layer = inkling2_layer_prefix(l);
  const bool window = v.window != 0;
  w.quantized = nullptr;   // this visit rewrites the linears' inputs
  w.glue_q = {};
  if (l == D::core_start && v.pass == 0) {
    into.list.copy(residual(2), w.current, hidden);
  } else if (l == D::core_start) {
    std::swap(w.midpoint, w.prev_midpoint);
    into.list.copy(residual(4), w.current, hidden);
    into.list.copy(w.current, residual(2), hidden);
    w.finished = D::core_start / D::block_layers;
  }
  if (l == D::core_start + D::block_layers) into.list.copy(w.midpoint, w.current, hidden);
  if (v.controller)
    s.launch(into, glue, "residual_conv_mix_prompt_cross", 128, own, 1, w.prev_midpoint,
             s.weight(kRoot + "middle_cycle_cross_pass_queries"), s.weight(kRoot + "middle_cycle_cross_pass_kv_queries"),
             at(b.messages), m, residual(4), l - D::core_start, row0);

  const void* qnorm = s.weight(layer + (window ? "attn_norm.weight" : "q_input_norm.weight"));
  const void* knorm = window ? qnorm : s.weight(layer + "k_input_norm.weight");
  const void* vnorm = window ? qnorm : s.weight(layer + "v_input_norm.weight");
  if (l == 0) {   // every row on every card: there is no work in front of it to split
    if (mix_q) {
      s.launch(into, glue + "_Q", "residual_conv_mix_norm", kGlueQuantGroup, m, 1, w.current, nullptr, qnorm, activ(0), s.desc.eps,
               glue_xq(0), glue_xs(0, 1));
      glue_wrote(1, 1);
    } else {
      s.launch(into, glue, "residual_conv_mix_norm", 128, m, 1, w.current, nullptr, qnorm, activ(0), s.desc.eps);
    }
    return std::nullopt;
  }
  const void* query = s.weight(kRoot + "attn_res.attn_queries." + std::to_string(l - 1));
  if (v.controller)
    control(w.current, query, at(b.messages), layer, std::array{"attn", "k", "v"}, {qnorm, knorm, vnorm}, window,
            control_q ? "_Q" : "", nullptr);
  else
    mix_norm(w.current, query, window ? 1 : 3, qnorm, window ? nullptr : knorm, window ? nullptr : vnorm);
  if (!split) return std::nullopt;
  // q's stream first; k's and v's (where one row does not serve all three) cross behind it
  w.gathered = true;
  const uint32_t streams = window && !v.controller ? 1 : 3, taps = window ? 1 : 3;
  if (int8) quantize_own(streams, 1);
  Crossing x;
  for (uint32_t i = 0; i < streams; ++i) {
    gather(x, i);
    if (int8 && i < taps) {   // the bf16 linear's rows in place of the bf16 rows it reads
      const Small o = small()[i];
      linear(layer + "attn." + o.name, own, row_at(activ(i), row0, D::hidden * kBf16),
             row_at(small_out(o), row0, 64 * kF32));
      x.ranges.push_back({o.buffer, o.at, 64 * kF32});
    }
    if (i == 0) x.late = x.ranges.size();
  }
  if (x.late == x.ranges.size()) x.late = 0;
  return x;
}

// A visit's projections, keys, attention and o_proj over every row. On a split chunk in two halves: the projections, then
// what reads them.
std::optional<Units::Crossing> Units::Record::attention(const Inkling2Visit& v) {
  const std::string a = inkling2_layer_prefix(v.layer) + "attn.";
  const bool window = v.window != 0, one = window && !v.controller;
  const size_t qn = size_t(m) * p.q_n() * kF32;
  void *q = at(b.projections), *gate = at(b.projections, qn), *relative = at(b.projections, 2 * qn);
  const std::array<Small, 3> bf16 = small();
  if (!w.halfway) {
    linear(a + "wq_du.weight", m, activ(0), q);
    linear(a + "gate_attn.weight", m, activ(0), gate);
    linear(a + "wr_du.weight", m, activ(0), relative);   // q's int8 rows, before k's and v's
    const bool small_here = !split || !int8 || v.layer == 0;   // else each card ran them before the crossing
    if (small_here) linear(a + bf16[0].name, m, activ(0), small_out(bf16[0]));
    if (w.late_arrive) std::exchange(w.late_arrive, nullptr)();
    const void *ak = activ(one ? 0 : 1), *av = activ(one ? 0 : 2);
    linear(a + "wk_dv.weight", m, ak, raw_k());
    linear(a + "wv_dv.weight", m, av, raw_v());
    if (!window && small_here) {
      linear(a + bf16[1].name, m, ak, small_out(bf16[1]));
      linear(a + bf16[2].name, m, av, small_out(bf16[2]));
    }
    if (split && chunk.cuts == mqb::prefill::Cuts::All) return halfway();
  }
  w.halfway = false;
  w.gathered = false;
  void *kt = nullptr, *vt = nullptr;
  if (!window) {
    // every head's taps are projected: this card's kv heads read theirs
    kt = row_at(small_out(bf16[1]), p.first_kv(), D::conv_taps * kF32);
    vt = row_at(small_out(bf16[2]), p.first_kv(), D::conv_taps * kF32);
  }
  void* sinks = row_at(small_out(bf16[0]), p.first_q(), kF32);
  for (const mqb::prefill::Part& t : chunk.parts) keys_and_scores(v, a, t, q, gate, relative, sinks, kt, vt);
  w.phase = 1;
  const void* scores = wo_f32 ? at(b.int8_f32) : at(b.attention);
  if (!p.split()) {
    linear(a + "wo_ud.weight", m, scores, raw_attn());
    return std::nullopt;
  }
  linear(a + "wo_ud.weight", m, scores, at(b.sum_part));
  Crossing x;
  x.part = at(b.sum_part), x.sum = raw_attn();
  return x;
}

// One request's rows of the chunk: its keys and values written, then its attention over them. The ring holds
// kPromptAttentionRows rows and their window: a longer part goes in pieces, each piece's convolution history the last
// rows of the one before. Every piece walks its keys in one span at every number of rows: spans that are merged round
// a row apart from the same row of a longer piece, and a prompt read on from a snapshot holds a cold prompt's bits.
void Units::Record::keys_and_scores(const Inkling2Visit& v, const std::string& a, const mqb::prefill::Part& t, void* q,
                                    void* gate, void* relative, void* sinks, void* kt, void* vt) {
  const D& d = s.desc;
  const View view = s.view(t.request);
  const Share::Cache c = s.cache(v, view);
  const bool window = v.window != 0, kv8 = c.ks != nullptr;
  const uint32_t ring = window ? kRing : 0;
  // a window visit's convolution taps lie [channel][4], a full visit's [4][channel]
  const char* taps = window ? "weight" : "static_w";
  const size_t tap_width = window ? D::head_dim * D::conv_taps : D::head_dim;
  const void* k_taps = s.head_weight(a + "k_sconv." + taps, p.first_kv(), tap_width);
  const void* v_taps = s.head_weight(a + "v_sconv." + taps, p.first_kv(), tap_width);
  const void* q_scale = s.head_weight(a + "q_l2_clip.scale", p.first_q(), D::head_dim);
  const void* r_scale = s.head_weight(a + "rel_l2_clip.scale", p.first_q(), D::relative_dim);
  const void* rel = s.weight(a + "rel_logits_proj.proj");
  const size_t kv_row = p.kv_n() * kF32, history = history_kv(t, v.conv_slot);
  const std::string prep =
      std::string(p.split() ? kernels::attention::kTpPromptPrepRelative : kernels::attention::kPromptPrepRelative) +
          (kv8 ? "_KV8" : "") + "_PAGED";
  const std::string flash = (p.split() ?
      kernels::attention::tp_prompt_window(window) : kernels::attention::prompt_window(window)) +
                            (kv8 ? s.shape.int8_pass ? "_KV8_I8S_PAIR" : "_KV8_PAIR" : "_PAIR") +
                            (window ? "" : "_PAGED") + (wo_f32 ? "_F32" : "");
  void* scores = wo_f32 ? at(b.int8_f32) : at(b.attention);
  const size_t score_row = p.q_n() * (wo_f32 ? kF32 : kBf16);
  for (uint32_t r0 = 0; r0 < t.rows; r0 += kPromptAttentionRows) {
    const uint32_t n = std::min(kPromptAttentionRows, t.rows - r0), pos = t.pos + r0;
    const size_t row = size_t(t.row0) + r0;
    void *rk = row_at(raw_k(), row, kv_row), *rv = row_at(raw_v(), row, kv_row);
    void* hk = r0 ? static_cast<std::byte*>(rk) - kHistory * kv_row : at(s.state.conv_k, history);
    void* hv = r0 ? static_cast<std::byte*>(rv) - kHistory * kv_row : at(s.state.conv_v, history);
    void *pq = row_at(q, row, p.q_n() * kF32), *pr = row_at(relative, row, p.rel_n() * kF32);
    void *ps = row_at(sinks, row, 64 * kF32), *pg = row_at(gate, row, p.q_n() * kF32);
    void* out = row_at(scores, row, score_row);
    const auto prepare = [&](const auto&... keys) {
      s.launch(into, prep, "attention_prep_relative_qkv", kernels::attention::kPromptPrepRelativeGroup, p.q_heads() +
          2 * p.kv_heads(), n, pq, pr, q_scale,
               r_scale, rk, rv, hk, hv, k_taps, v_taps, row_at(kt, row, 64 * kF32), row_at(vt, row, 64 * kF32), c.k, c.v,
               keys..., pos, ring, d.eps, d.qk_clip, d.relative_clip, d.log_floor, d.log_alpha,
               window ? nullptr : view.pages);
    };
    const auto attend = [&](const auto&... args) {
      s.launch_3d(into, flash, "attention_prompt_window", kernels::attention::kPromptWindowGroup, (n + 15) / 16,
          p.kv_heads(), 1, pq, args...);
    };
    if (kv8) {
      prepare(c.ks, c.vs);
      attend(c.k, c.v, c.ks, c.vs, out, pos, n, pr, rel, ps, pg, view.pages);
    } else {
      prepare();
      if (window) attend(c.k, c.v, out, pos, n, pr, rel, ps, pg);
      else attend(c.k, c.v, out, pos, n, pr, rel, ps, pg, view.pages);
    }
  }
}

// The attention's output convolution, the partial sum and the mix and norm in front of the experts; on a split chunk
// this card routes its own rows, and their inputs and routes cross.
std::optional<Units::Crossing> Units::Record::experts_glue(const Inkling2Visit& v) {
  const uint32_t l = v.layer;
  const std::string layer = inkling2_layer_prefix(l);
  if (v.block_boundary) into.list.copy(bank(w.finished++), w.current, hidden);
  const void* query = s.weight(kRoot + "attn_res.mlp_queries." + std::to_string(l));
  const void* norm = s.weight(layer + "mlp_norm.weight");
  const Post post{raw_attn(), s.weight(layer + "attn_sconv.weight"), v.block_boundary ? nullptr : w.current, v.conv_slot};
  // an NVFP4 layer's s4 copy reads the rows as int8 with a scale a 64 columns: from the glue, where it writes them
  const bool from_glue = s.s4_experts[l] != nullptr && (v.controller ? control_q : mix_q);
  if (v.controller) {
    control(w.next, query, at(b.messages, 3 * arow), layer, std::array{"mlp"}, {norm, nullptr, nullptr}, true,
            from_glue ? "_Q64" : "", &post);
  } else {
    const size_t row = D::hidden * kF32;
    for (const Own& o : parts) {
      const uint32_t r = o.part->row0;
      const auto mix = [&](const std::string& variant, uint32_t group, const auto&... quantised) {
        s.launch(into, variant, "residual_conv_mix_post_norm", group, o.rows, 1, row_at(bank(), r, row), row_at(w.next, r, row),
                 query, row_at(activ(0), r, D::hidden * kBf16), norm, w.finished + 1, m, s.desc.eps,
                 row_at(post.raw, r, row), at(s.state.conv_attn, history_h(*o.part, post.visit)), post.taps,
                 row_at(post.prior, r, row), o.first, quantised...);
      };
      if (from_glue) mix(glue + "_Q64", kGlueQuantGroup, glue_xq(0, r), glue_xs(0, kGroups64, r));
      else mix(glue, 128);
    }
    if (from_glue) glue_wrote(1, kGroups64);
  }
  if (!split) return std::nullopt;
  w.gathered = true;
  void* logits = at(b.route_logits, size_t(row0) * D::experts * kF32);
  linear(layer + "mlp.gate.weight", own, row_at(activ(0), row0, D::hidden * kBf16), logits);
  s.launch(into, kernels::experts::fp4_route_select(), "experts_step_fp4_route", 128, 1, own, logits, s.weight(layer +
      "mlp.gate.bias"),
           at(b.routes, row0 * kRouteRow));
  if (s.s4_experts[l]) quantize_own(1, kGroups64);
  Crossing x;
  gather(x, 0);
  x.ranges.push_back({cross::kRoutes, 0, kRouteRow});
  return x;
}

// The tiles of the experts' rows some other card adds, and the ones only this card adds: whole tiles of the chunk.
std::pair<std::vector<Units::Rows>, std::vector<Units::Rows>> Units::Record::tiles() const {
  std::vector<bool> crosses((m + kPromptExpertTile - 1) / kPromptExpertTile, false);
  for (const Fiber::Copy& c : chunk.split.plan(Fiber::Kind::Sum, w.prompts))
    if (c.from == p.rank)
      for (uint32_t i = c.rows.first / kPromptExpertTile; i * kPromptExpertTile < c.rows.end(); ++i) crosses[i] = true;
  std::pair<std::vector<Rows>, std::vector<Rows>> out;
  for (uint32_t i = 0; i < crosses.size(); ++i) {
    std::vector<Rows>& to = crosses[i] ? out.first : out.second;
    const uint32_t first = i * kPromptExpertTile, count = std::min(m, first + kPromptExpertTile) - first;
    if (!to.empty() && to.back().end() == first) to.back().count += count;
    else to.push_back({first, count});
  }
  return out;
}

// This card's part of the experts' sum for rows of whole tiles, into sum_part.
void Units::Record::combine(const Inkling2Visit& v, std::span<const Rows> rows) {
  const std::string layer = inkling2_layer_prefix(v.layer);
  for (const Rows& r : rows)
    s.launch(into, std::string(kernels::experts::kTpPromptFp4), "experts_prompt_fp4_combine_conv", 256, D::hidden / 256,
             (r.count + kPromptExpertTile - 1) / kPromptExpertTile, at(b.routes, r.first * kRouteRow),
             at(b.expert_pairs, size_t(r.first) * D::top_k * kWord), at(b.expert_output),
             s.weight(layer + "mlp_sconv.weight"), at(s.state.conv_mlp, history_h(chunk.parts[0], v.conv_slot)),
             at(b.sum_part, size_t(r.first) * D::hidden * kF32), w.next, nullptr, r.count);
}

// The router, the rows sorted by expert, the experts and their weighted sums. On a split chunk in two halves: up to the
// first product, then the second and the sums.
std::optional<Units::Crossing> Units::Record::experts(const Inkling2Visit& v) {
  const uint32_t l = v.layer;
  const std::string layer = inkling2_layer_prefix(l);
  const std::string moe(p.split() ? kernels::experts::kTpPromptFp4 : kernels::experts::kPromptFp4);
  if (!split) {
    linear(layer + "mlp.gate.weight", m, activ(0), at(b.route_logits));
    s.launch(into, kernels::experts::fp4_route_select(), "experts_step_fp4_route", 128, 1, m, at(b.route_logits),
        s.weight(layer + "mlp.gate.bias"),
             at(b.routes));
  }
  using Half = mqb::blocks::ExpertChunk::Part;
  mqb::blocks::ExpertChunk c;
  c.part = !split || chunk.cuts != mqb::prefill::Cuts::All ? Half::Whole : w.halfway ? Half::Second : Half::First;
  c.rows = m;
  c.int8 = s.s4_experts[l] != nullptr;
  c.widths = expert_widths(p);
  c.weights = s.experts(l);
  c.shape = {.experts = D::experts, .per_row = D::top_k, .tile = kPromptExpertTile, .item = kernels::experts::kPromptFp4Rows};
  c.sort = {.binary = std::string(kernels::experts::kPromptSort), .lanes = D::experts, .block = kPromptExpertTile};
  c.table = {.counts = at(b.expert_counts), .header = at(b.expert_header), .rows = at(b.expert_rows),
             .pairs = at(b.expert_pairs), .items = at(b.expert_items)};
  c.in = activ(0);
  c.routes = at(b.routes);
  c.gathered = at(b.expert_inputs);
  c.inner = at(b.expert_hidden);
  c.out = at(b.expert_output);
  c.make_in8 = [&] {   // for the layer's rotated s4 copy
    quantize_own(1, kGroups64);
    return mqb::blocks::Int8Rows{w.glue_q[0].xq, w.glue_q[0].xs};
  };
  c.listed = c.items();
  mqb::blocks::ListRecorder to(into.list, s.kernels);
  if (mqb::blocks::ExpertLayer::chunk(c, to)) return halfway();
  w.halfway = false;
  w.gathered = false;
  if (p.split()) {
    Crossing x;
    x.part = at(b.sum_part), x.sum = raw_mlp();
    if (split) {   // the rows other cards add first; the rest while they cross
      combine(v, tiles().first);
      w.sent_first = x.more = true;
    } else {
      combine(v, std::array{Rows{0, m}});
      w.phase = 2;
    }
    return x;
  }
  const size_t row = D::hidden * kF32;
  for (const mqb::prefill::Part& t : chunk.parts)   // each request's rows over its own history of the experts'
    s.launch(into, moe, "experts_prompt_fp4_combine_conv", 256, D::hidden / 256,
             (t.rows + kPromptExpertTile - 1) / kPromptExpertTile, at(b.routes, t.row0 * kRouteRow),
             at(b.expert_pairs, size_t(t.row0) * D::top_k * kWord), at(b.expert_output),
             s.weight(layer + "mlp_sconv.weight"), at(s.state.conv_mlp, history_h(t, v.conv_slot)),
             row_at(raw_mlp(), t.row0, row), row_at(w.next, t.row0, row), row_at(tap_rows(v.conv_slot), t.row0, kTapRow),
             t.rows);
  return std::nullopt;
}

std::optional<Units::Crossing> Units::Record::experts_rest(const Inkling2Visit& v) {
  combine(v, tiles().second);
  w.sent_first = false;
  w.phase = 2;
  Crossing x;
  x.part = at(b.sum_part), x.sum = raw_mlp();
  return x;
}

// Among cards the experts' output convolution over the summed rows; then every request's histories from its last rows,
// and the visit's state copied where a request's part ends at a snapshot point: the chunk behind rewrites it.
void Units::Record::visit_end(const Inkling2Visit& v) {
  const uint32_t visit = v.conv_slot;
  const size_t row = D::hidden * kF32;
  if (p.split())
    for (const Own& o : parts) {
      const uint32_t r = o.part->row0;
      s.launch(into, glue, "residual_conv_mix_post", 128, D::hidden / 128, o.rows, row_at(raw_mlp(), r, row),
               at(s.state.conv_mlp, history_h(*o.part, visit)),
               s.weight(inkling2_layer_prefix(v.layer) + "mlp_sconv.weight"), row_at(w.next, r, row),
               row_at(w.next, r, row), row_at(tap_rows(visit), r, kTapRow), o.first);
    }
  for (size_t i = 0; i < chunk.parts.size(); ++i) {
    const mqb::prefill::Part& t = chunk.parts[i];
    s.launch(into, glue, "residual_conv_mix_prompt_commit", 128, 2 * (p.kv_n() + D::hidden) / 128, 1, raw_k(),
             at(s.state.conv_k, history_kv(t, visit)), at(s.state.conv_v, history_kv(t, visit)),
             at(s.state.conv_attn, history_h(t, visit)), at(s.state.conv_mlp, history_h(t, visit)), t.rows, m, t.row0);
    if (t.snap) snapshot_visit(s, into.list, t.request, t.pos + t.rows, visit, w.images[i]);
  }
}

// Behind the last visit: the final norm's rows, for a head and as the drafter's last tap. A chunk that ends no prompt
// and holds no row in a drafter's window needs neither.
std::optional<Units::Crossing> Units::Record::last() {
  const bool taps =
      std::ranges::any_of(chunk.parts, [&](const mqb::prefill::Part& t) { return s.prompt_taps.at(chunk, t) != nullptr; });
  if (std::exchange(w.gathered, false) || !(chunk.heads || taps)) return std::nullopt;
  mix_norm(w.current, s.weight(kRoot + "attn_res.output_query"), 1, s.weight(kRoot + "norm.weight"), nullptr, nullptr);
  if (taps)
    s.launch(into, glue, "residual_conv_mix_tap", 128, D::hidden / 128, own, nullptr, activ(0), s.prompt_taps.memory(w.lane),
             uint32_t(kTapVisits.size() - 1), row0);
  if (!split) return std::nullopt;
  w.gathered = true;
  w.glue_q = {};   // the head reads the bf16 rows
  Crossing x;
  gather(x, 0);
  if (taps) x.ranges.push_back({cross::kDraftTaps, 0, kTapRow});
  return x;
}

// ---- the units -----------------------------------------------------------------------------------------------------

Units::Units(Share& share, l0::CmdList& list, const Media& media)
    : s_(share), list_(list), media_(media), sums_(sums_of(share)),
      ends_(share.shape.requests) {}

mqb::prefill::Room Units::room(mqb::prefill::Pass pass) const {
  if ((pass == mqb::prefill::Pass::L0Int8) != s_.shape.int8_pass)
    throw std::logic_error("Inkling 2 Mini: the copy was made for the other prompt pass");
  return room_of(s_.shape);
}

mqb::prefill::Room Units::room_of(const Shape& shape) {
  // The state behind a chunk's rows is what each visit leaves of them, so a snapshot point ends its request's rows of
  // the chunk.
  return {.rows = shape.prompt_rows, .requests = shape.requests, .image = true, .image_tail = 0, .images = shape.images()};
}

void* Units::buffer(uint32_t lane, uint32_t buffer) const {
  const PromptOf<Buffer>& b = s_.prompt.at(lane);
  switch (buffer) {
    case cross::kPacked: return packed(b, s_.shape.prompt_rows);
    case cross::kLanding: return at(b.sum_landing);
    case cross::kInputs: return at(b.inputs);
    case cross::kDraftTaps: return s_.prompt_taps.memory(lane);
    case cross::kRoutes: return at(b.routes);
    case cross::kMessages: return at(b.messages);
    case cross::kInt8Scales: return at(b.int8_scales);
    case cross::kProjections: return at(b.projections);
    case cross::kFullTaps: return at(b.full_taps);
    default: throw std::out_of_range("Inkling 2 Mini: no such buffer of a prompt lane");
  }
}

// f(first row in the part, rows, their bf16 values) for each block of image rows in the part.
template <class F>
void Units::media_blocks(const mqb::prefill::Part& part, F&& f) const {
  mqb::media_tower::rows_in(media_.at(part.request).get(), part.pos, part.rows, D::hidden,
                      [&](uint32_t first, uint32_t rows, std::span<const uint16_t> values) { f(first, rows, values.data()); });
}

// The part's image rows into the staging from row `first` on, as fp32; the row behind them.
size_t Units::stage_media(const mqb::prefill::Part& part, size_t first) {
  media_blocks(part, [&](uint32_t, uint32_t rows, const uint16_t* from) {
    // bf16 to fp32 is a shift: the rows reach the walk as the image side made them
    auto* to = media_stage_.as<uint32_t>() + first * D::hidden;
    for (size_t i = 0; i < size_t(rows) * D::hidden; ++i) to[i] = uint32_t(from[i]) << 16;
    first += rows;
  });
  return first;
}

void Units::inject_media(void* x, const mqb::prefill::Part& part, size_t first) {
  constexpr size_t row = D::hidden * kF32;
  media_blocks(part, [&](uint32_t in, uint32_t rows, const uint16_t*) {
    list_.copy(row_at(x, size_t(part.row0) + in, row), media_stage_.as<std::byte>() + first * row, rows * row);
    first += rows;
  });
}

void Units::begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) {
  plan_ = &plan;
  s_.prompt_taps.begin(plan);
  walks_.assign(plan.chunks.size(), {});
  const std::vector<uint32_t> starts = mqb::prefill::starts(plan);
  size_t rows = 0, image_rows = 0;
  for (const mqb::prefill::Part& t : plan.parts) {
    rows += t.rows;
    media_blocks(t, [&](uint32_t, uint32_t n, const uint16_t*) { image_rows += n; });
  }
  auto* ids = ids_.take<uint32_t>(s_.ctx, rows);
  if (image_rows != 0) media_stage_.take<uint32_t>(s_.ctx, image_rows * D::hidden);
  kept_.clear();
  ends_.begin(runs);
  size_t staged = 0;
  for (size_t c = 0; c < plan.chunks.size(); ++c) {
    const mqb::prefill::Chunk& chunk = plan.chunks[c];
    Walk& w = walks_[c];
    w.ids = ids;
    w.lane = chunk.index % uint32_t(s_.prompt.size());
    const size_t hidden = size_t(chunk.rows) * D::hidden * kF32;
    const Buffer& residual = lane(w).residual;
    w.current = at(residual);
    w.next = at(residual, hidden);
    w.midpoint = at(residual, 3 * hidden);
    w.prev_midpoint = at(residual, 5 * hidden);
    const uint32_t images = s_.shape.images() / s_.shape.lanes;
    const size_t image = lane(w).image->size() / images;
    if (std::ranges::count_if(chunk.parts, &mqb::prefill::Part::snap) > 1) turn_ = 0;   // they take the images in a row
    for (const mqb::prefill::Part& t : chunk.parts) {
      w.prompts.push_back({t.row0, t.rows});
      w.media.push_back(staged);
      w.images.push_back(t.snap ? lane(w).image->as<std::byte>() + turn_ * image : nullptr);
      if (t.snap) turn_ = (turn_ + 1) % images;
      staged = stage_media(t, staged);
    }
    mqb::prefill::chunk_ids(chunk, runs, starts, ids);
    ids += chunk.rows;
  }
}

cross::Fiber::Crossing Units::sum_of(const mqb::prefill::Chunk& chunk, const Walk& w, uint32_t point) const {
  return cross::sum(point, chunk.split, w.prompts, sums_);
}

void Units::arrive(const mqb::prefill::Chunk& chunk, Walk& w, uint32_t point, At& at) {
  const Crossing x = *std::exchange(w.crossing, std::nullopt);
  if (x.part) {
    at.arrive(sum_of(chunk, w, point));
    const PromptOf<Buffer>& b = lane(w);
    // every card's part of the sum in rank order: this card's packed rows, the others' in the landing
    const uint32_t rank = s_.part.rank;
    std::vector<void*> parts(s_.part.cards);
    for (uint32_t k = 0; k < s_.part.cards; ++k)
      parts[k] = k == rank ? packed(b, s_.shape.prompt_rows)
                           : model::inkling2::at(b.sum_landing, cross::landing_at(point, sums_) +
                                                                    (k < rank ? k : k - 1) * cross::landing_room(sums_));
    for (const Rows& r : chunk.split.reads(s_.part.rank, w.prompts)) sums_.add(s_.kernels, into_, parts, x.sum, r);
    return;
  }
  at.arrive(cross::gather(point, cross::kGather, chunk.split, {}));
  if (x.late)
    w.late_arrive = [&at, &chunk, point] { at.arrive(cross::gather(point, cross::kGatherLate, chunk.split, {})); };
}

void Units::send(const mqb::prefill::Chunk& chunk, Walk& w, uint32_t point, Crossing x, At& at) {
  if (x.part) {
    const Fiber::Crossing sum = sum_of(chunk, w, point);
    for (const Fiber::Copy& c : sum.rows)
      if (c.from == s_.part.rank) sums_.pack(s_.kernels, into_, x.part, packed(lane(w), s_.shape.prompt_rows), c.rows);
    at.send(sum);
    if (x.more) x = record(chunk, w).value();
    for (const Rows& r : chunk.split.reads_alone(s_.part.rank, w.prompts)) sums_.pack(s_.kernels, into_, x.part, packed(lane(w), s_.shape.prompt_rows), r);
  } else {
    const std::span<const cross::Range> all(x.ranges);
    at.send(cross::gather(point, cross::kGather, chunk.split, x.late ? all.first(x.late) : all));
    if (x.late) at.send(cross::gather(point, cross::kGatherLate, chunk.split, all.subspan(x.late)));
  }
  w.crossing = std::move(x);
}

// The walk up to its next crossing, or to the chunk's end.
std::optional<Units::Crossing> Units::record(const mqb::prefill::Chunk& chunk, Walk& w) {
  Record r(*this, chunk, w);
  list_.layer(l0::Launches::kNone);
  if (w.visit == 0 && w.phase == 0) r.embed();
  for (; w.visit < D::visit_count; ++w.visit, w.phase = 0) {
    const Inkling2Visit& v = s_.desc.visits[w.visit];
    list_.layer(v.layer);
    if (w.phase == 0 && !w.gathered && !w.halfway)
      if (auto x = r.attention_glue(v)) return x;
    if (w.phase == 0)
      if (auto x = r.attention(v)) return x;
    if (w.phase == 1 && w.sent_first) return r.experts_rest(v);
    if (w.phase == 1 && !w.gathered && !w.halfway)
      if (auto x = r.experts_glue(v)) return x;
    if (w.phase == 1)
      if (auto x = r.experts(v)) return x;
    r.visit_end(v);
    std::swap(w.current, w.next);
  }
  list_.layer(l0::Launches::kNone);
  return r.last();
}

std::vector<mqb::prefill::Unit> Units::units(const mqb::prefill::Chunk& chunk) const {
  if (!s_.part.split()) return {mqb::prefill::Unit{}};
  // asked before begin(): the staging does not know this call's parts yet
  const bool taps = s_.prompt_taps && std::ranges::any_of(chunk.parts, [](const mqb::prefill::Part& t) { return t.tap0 < t.rows; });
  return unit_facts(s_.desc.visits,
                    {.pos = chunk.parts.front().pos, .rows = chunk.rows,
                     .own = chunk.split.split() ? chunk.split.own(0).count : chunk.rows, .split = chunk.split.split(),
                     .cut = chunk.cuts == mqb::prefill::Cuts::All, .q = s_.part.q_n(), .kv = s_.part.kv_n(), .inter = s_.part.inter(),
                     .sum_bytes = sums_.shape().form == Fiber::Form::Int8 ? 1u : 2u, .route_bytes = kRouteRow,
                     .tap_bytes = taps ? kTapRow : 0, .heads = chunk.heads});
}

bool Units::unit(const mqb::prefill::Chunk& chunk, uint32_t, At& at) {
  Walk& w = walk(chunk);
  if (w.crossing) arrive(chunk, w, w.crossed - 1, at);
  if (std::optional<Crossing> x = record(chunk, w)) {
    if (!x->none) send(chunk, w, w.crossed++, std::move(*x), at);
    return true;
  }
  for (size_t i = 0; i < chunk.parts.size(); ++i) {
    const mqb::prefill::Part& t = chunk.parts[i];
    if (t.last) {   // the lane's next chunk writes over its rows, and the head comes behind the call
      constexpr size_t row = D::hidden * kBf16;
      const auto* const rows = lane(w).inputs->as<std::byte>();
      list_.copy(s_.scratch.last_rows->as<std::byte>() + t.request * row, rows + (t.row0 + t.rows - 1) * row, row);
      ends_.put(t.request, t.pos + t.rows);
    }
    if (t.snap) {
      std::erase_if(kept_, [&](const State& k) { return k.at == w.images[i]; });
      kept_.push_back({t.request, t.pos + t.rows, w.images[i]});
    }
  }
  return false;
}

mqb::prefill::PromptUnits::Staged Units::staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const {
  const Buffer& spent = lane(walk(chunk)).expert_output;
  return s_.prompt_taps.staged(chunk, part, spent->ptr(), spent->size());
}

mqb::prefill::PromptUnits::Image Units::image(const mqb::prefill::Chunk& chunk) const {
  const Walk& w = walk(chunk);
  const size_t points = size_t(std::ranges::count_if(chunk.parts, &mqb::prefill::Part::snap));
  if (points == 0) return {};
  const size_t one = lane(w).image->size() / (s_.shape.images() / s_.shape.lanes);
  return {*std::ranges::find_if(w.images, [](const std::byte* p) { return p != nullptr; }), points * one};
}

void Units::end(const mqb::prefill::Plan&, std::span<const uint32_t>) {}

// The unembedding of the prompt's last normed row, its logits where a step's row 0 lies, and the argmax into the
// request's words.
void Units::head(uint32_t request) {
  const uint32_t end = ends_.take(request);
  mqb::blocks::Control &host = s_.host_words().own[request], &ctl = s_.card_words().own[request];
  host.pos = end - 1;
  host.n_active = 1;
  list_.copy(&ctl, &host, offsetof(mqb::blocks::Control, cur_token));
  s_.linear(into_, kRoot + "unembed.weight", 1, at(s_.scratch.last_rows, size_t(request) * D::hidden * kBf16),
            at(s_.scratch.logits));
  const mqb::blocks::BestId best = Share::best_id(1);
  best.parts(s_.kernels, into_, at(s_.scratch.logits), at(s_.scratch.argmax_parts), 1);
  best.pick(s_.kernels, into_, &ctl, at(s_.scratch.argmax_parts));
  list_.copy(host.out_token, ctl.out_token, kWord);
}

}  // namespace model::inkling2
