#include "model/inkling2/decode.h"

#include <filesystem>
#include <utility>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "l0/launches.h"
#include "model/inkling2/expert_forms.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/attention.h"
#include "mqb/fiber/tp_protocol.h"

namespace model::inkling2 {
namespace {
const std::string kGlue(kernels::residual::kConvMix), kPrep(std::string(kernels::attention::kPrepRelative) + "_FUSED");
// residual/conv_mix.cl INK_GLUE_SPLIT's fused mixes and controller norms: a work-group a (row, stream)
constexpr uint32_t kGlueFused = 768;


// A visit's raw rows of the four convolutions, beside the histories a keep moves them into.
struct Raw {
  void *k, *v, *attn, *mlp;
};
Raw raw_rows(const Share& s, size_t visit, size_t m) {
  const size_t kv = m * s.part.kv_n() * kF32, hidden = m * D::hidden * kF32, base = visit * 2 * (kv + hidden);
  const Buffer& mem = s.scratch.pending_conv;
  return {at(mem, base), at(mem, base + kv), at(mem, base + 2 * kv), at(mem, base + 2 * kv + hidden)};
}
}  // namespace

// One recording's constants and the places of its rows.
struct Decode::Step {
  const Into& into;
  const StepForm& form;
  const View& view;
  Share& s;
  uint32_t m;                              // the list's rows
  size_t hidden, arow, qn, rn;             // bytes of the rows of each kind
  const mqb::blocks::BatchRow* table;          // a row step's rows, of several requests
  const mqb::draft_tree::TreeRow* tree;         // ... and their places in their draft trees (null: chains)

  bool rows() const { return form.runs != 0; }
  // What the kernels that read a row's neighbours add to their names: the row step's form, and a tree's.
  std::string form_name() const { return !rows() ? "" : tree ? std::string("_ROWS") + kTreeForm : "_ROWS"; }
  void* residual(uint32_t slot) const { return at(s.scratch.residual, slot * hidden); }
  void* bank() const { return at(s.scratch.block_bank); }
  void* activ(uint32_t slot) const { return at(s.scratch.inputs, slot * arow); }
  uint32_t conv_h() const { return uint32_t(s.conv_h_stride() / kF32); }
  void* history(const Buffer& mem, uint32_t visit) const {
    return at(mem, view.conv_h + size_t(visit) * kHistory * D::hidden * kF32);
  }
};

const CardSeat::Landing* Decode::landing(uint32_t rows) const {
  for (const CardSeat::Landing& l : landings_)
    if (rows <= l.rows) return &l;
  return nullptr;
}

void Decode::mix_norm(const Step& t, const void* last, const void* query, uint32_t queries, uint32_t finished,
                      const void* q, const void* key, const void* v) {
  // the mixes and norms a (row, stream) a work-group, each chain in one launch
  s_.launch_3d(t.into, std::string(kernels::residual::kConvMixSplit), "residual_conv_mix_fused_mix_norm", kGlueFused,
      1, t.m, queries, t.bank(), last,
               query, t.activ(0), finished + 1, t.m, s_.desc.eps, q, key, v);
}

// The mixed row, its norm and around the controller's two projections its A row (the mixed row kept fp32 for the
// blend), then the blend and its norm: one launch where the build holds that kernel for the rows and the card has an
// Xe-core a (row, stream), else four; the same bits.
void Decode::control(const Step& t, const void* last, const void* query, const void* messages, const std::string& layer,
                     std::span<const char* const> names, std::array<const void*, 3> norms, bool shared_mix,
                     uint32_t finished) {
  const uint32_t m = t.m;
  const auto streams = uint32_t(names.size());
  const std::string split(kernels::residual::kConvMixSplit);
  std::array<const void*, 3> down{}, forget{}, gain{};
  for (uint32_t i = 0; i < streams; ++i) {
    const std::string prefix = layer + "controllers." + names[i] + ".";
    down[i] = s_.weight(prefix + "down_weight");
    forget[i] = s_.weight(prefix + "forget_weight");
    gain[i] = s_.weight(prefix + "gain_weight");
  }
  if (const std::string one = kernels::residual::conv_mix_one(m, streams);
      kernels::residual::conv_mix_one_fits(m, streams, s_.ctx.xe_cores()) && mqb::blocks::KernelSet::built(one)) {
    s_.launch_3d(t.into, one, "residual_conv_mix_controller", kGlueFused, 1, m, streams, t.bank(), last, query, messages, t.activ(0),
                 finished + 1, uint32_t(shared_mix), s_.desc.eps, down[0], down[1], down[2], forget[0], forget[1],
                 forget[2], gain[0], gain[1], gain[2], norms[0], norms[1], norms[2]);
    return;
  }
  void* mixed = at(s_.scratch.controller);
  void* cat = at(s_.scratch.controller, 3 * t.hidden);
  void* fg = at(s_.scratch.controller, 6 * t.hidden);
  void* low = at(s_.scratch.controller, 12 * t.hidden);
  s_.launch_3d(t.into, split, "residual_conv_mix_fused_mix_cat", kGlueFused, 1, m, streams, t.bank(), last, query, messages, mixed,
               cat, finished + 1, m, uint32_t(shared_mix), s_.desc.eps);
  s_.launch_3d(t.into, kernels::linear::controller(m, true), "linear_step_bf16", kernels::linear::kControllerDown.cols * kernels::linear::kControllerDown.ksplit,
               D::controller_rank / kernels::linear::kControllerDown.cols, streams, 1, down[0], down[1], down[2], nullptr, nullptr,
               nullptr, cat, low);
  s_.launch_3d(t.into, kernels::linear::controller(m, false), "linear_step_bf16", 64, D::hidden / 64, streams, 2, forget[0], forget[1],
               forget[2], gain[0], gain[1], gain[2], low, fg);
  s_.launch_3d(t.into, split, "residual_conv_mix_fused_blend_norm", kGlueFused, 1, m, streams, mixed, messages, fg, t.activ(0), m,
               streams, s_.desc.eps, norms[0], norms[1], norms[2]);
}

void Decode::sum_conv(const Step& t, const void* part, void* sum, const void* history, const void* taps,
                      const void* residual, void* out, void* tap) {
  const uint32_t m = t.m;
  const CardSeat::Landing& l = *landing(m);
  // The wire is fp32 at every row count, so a row's sum does not depend on the list.
  const std::string cross = m > 1 ? kernels::cards::tp_mail_cross_f32(m,
      s_.part.rank) : kernels::cards::tp_mail_cross(m, s_.part.rank);
  const std::string conv = cross + (t.rows() ? "_CONV_ROWS" : "_CONV");
  const uint32_t rounds = mqb::fiber::tp::spin_rounds(mqb::fiber::tp::Wait::Word, l.limit);
  // The kernels send and take in one launch and count both in one counter.
  const auto one = [&](const auto&... rows) {
    s_.launch(t.into, conv, "cards_step_mail_conv", 256, kernels::cards::kTpMailFoldG, 1, part, l.out[0], l.in[0],
        l.take_ctr, l.state, rounds,
              sum, history, taps, residual, out, tap, rows...);
  };
  const auto post = [&](const std::string& glue, const auto&... rows) {
    s_.launch(t.into, cross, "cards_step_mail", 256, kernels::cards::kTpMailFoldG, m, part, l.out[0], l.in[0],
        l.take_ctr, l.state, rounds, sum);
    s_.launch(t.into, glue, "residual_conv_mix_post", 128, D::hidden / 128, m, sum, history, taps, residual, out, tap, rows...);
  };
  if (t.tree) post(kGlue + t.form_name(), t.table, t.conv_h(), t.tree);
  else if (mqb::blocks::KernelSet::built(conv)) t.rows() ? one(t.table, t.conv_h()) : one();
  else t.rows() ? post(kGlue + t.form_name(), t.table, t.conv_h()) : post(kGlue);
}

// The attention's projections, its keys written and read, into scratch.attn_output.
void Decode::attention(const Step& t, const Inkling2Visit& v, uint32_t index, const std::string& a, const void* ak,
                       const void* av) {
  const uint32_t m = t.m;
  const Part& p = s_.part;
  const D& d = s_.desc;
  const Buffer& proj = s_.scratch.projections;
  void *q = at(proj), *gate = at(proj, t.qn), *relative = at(proj, 2 * t.qn), *sinks = at(proj, 2 * t.qn + t.rn);
  const Raw raw = raw_rows(s_, index, m);
  void* kt = v.window ? nullptr : at(s_.scratch.full_taps);
  void* vt = v.window ? nullptr : at(s_.scratch.full_taps, size_t(m) * 64 * kF32);
  const auto w = [&](const char* name) { return s_.weight(a + name); };
  const auto sc = [&](const char* name) { return s_.scales(a + name); };
  // side by side: the projections and the raw k and v rows, a full visit's taps, all from the activations
  t.into.list.group([&] {
    // linear_rows at every row count, the one row too, so a row's bits do not depend on the list
    s_.fused(t.into, {p.split() ? kernels::linear::tp_qkv_relative(m) : kernels::linear::qkv_relative(m),
        "linear_rows_int8", 64,
                      (2 * p.q_n() + 2 * p.kv_n() + p.rel_n() + 64) / 64}, a + "wq_du.weight", t.activ(0), q,
             w("wk_dv.weight"), sc("wk_dv.weight"), ak, raw.k, w("wv_dv.weight"), sc("wv_dv.weight"), av, raw.v,
             w("gate_attn.weight"), sc("gate_attn.weight"), gate, w("wr_du.weight"), sc("wr_du.weight"), relative,
             w("attn_sink_proj.weight"), sc("attn_sink_proj.weight"), sinks);
    if (v.window) return;
    s_.linear(t.into, a + "k_sconv.weight_proj", m, ak, kt);
    s_.linear(t.into, a + "v_sconv.weight_proj", m, av, vt);
  });
  if (!v.window) {   // every head's taps are projected, 64 columns a row: this card's kv heads read theirs
    kt = static_cast<std::byte*>(kt) + p.first_kv() * D::conv_taps * kF32;
    vt = static_cast<std::byte*>(vt) + p.first_kv() * D::conv_taps * kF32;
  }
  const void* own_sinks = static_cast<std::byte*>(sinks) + p.first_q() * kF32;

  const Share::Cache c = s_.cache(v, t.view);
  const bool kv8 = c.ks != nullptr;
  const uint32_t ring = v.window ? kRing : 0;
  const size_t kh = t.view.conv_kv + size_t(index) * kHistory * p.kv_n() * kF32;
  const void *hk = at(s_.state.conv_k, kh), *hv = at(s_.state.conv_v, kh);
  // a window visit's convolution taps lie [channel][4], a full visit's [4][channel]
  const char* taps = v.window ? "weight" : "static_w";
  const size_t tap_width = v.window ? D::head_dim * D::conv_taps : D::head_dim;
  const void* k_taps = s_.head_weight(a + "k_sconv." + taps, p.first_kv(), tap_width);
  const void* v_taps = s_.head_weight(a + "v_sconv." + taps, p.first_kv(), tap_width);
  const void* q_scale = s_.head_weight(a + "q_l2_clip.scale", p.first_q(), D::head_dim);
  const void* r_scale = s_.head_weight(a + "rel_l2_clip.scale", p.first_q(), D::relative_dim);
  const void* rel = w("rel_logits_proj.proj");
  const void* all_pages = s_.state.page_table->ptr();
  const uint32_t hist = uint32_t(s_.conv_kv_stride() / kF32), ring_rows = uint32_t(s_.ring_stride() / kBf16);

  // k and v convolved, clipped and written into the caches: a request's rows through its pages, a row step's through
  // the table and every request's pages
  const std::string prep =
      (p.split() ? std::string(kernels::attention::kTpPrepRelative) : kPrep) + (kv8 ? "_KV8" : "") +
      (t.rows() ? t.form_name() : "_PAGED");
  const auto prepare = [&](const auto&... tail) {
    const uint32_t heads = p.q_heads() + 2 * p.kv_heads();
    const auto clips = [&](const auto&... keys) {
      s_.launch(t.into, prep, "attention_prep_relative_qkv", 128, heads, m, q, relative, q_scale, r_scale, raw.k, raw.v, hk, hv, k_taps,
                v_taps, kt, vt, c.k, c.v, keys..., t.view.ctl, ring, d.eps, d.qk_clip, d.relative_clip, d.log_floor,
                d.log_alpha, tail...);
    };
    if (kv8) clips(c.ks, c.vs);
    else clips();
  };
  if (t.tree) prepare(t.table, hist, ring_rows, v.window ? nullptr : all_pages, t.tree);
  else if (t.rows()) prepare(t.table, hist, ring_rows, v.window ? nullptr : all_pages);
  else prepare(v.window ? nullptr : static_cast<const void*>(t.view.pages));

  void* part = at(s_.scratch.attention_parts);
  void* out = at(s_.scratch.attn_output);
  const mqb::blocks::BatchRow* const table = t.rows() ? t.table : v.window ? nullptr : t.form.own_rows;
  // the walk by `form`, `z` runs or halves of the rows side by side, `more` behind the relative logits; the fold by `attn`
  const mqb::blocks::StepParts parts{part};
  const auto read = [&](const std::string& form, uint32_t z, const mqb::blocks::ArgList& more) {
    mqb::blocks::ArgList tail;
    tail.ptr(relative).ptr(rel).more(more.all());
    mqb::blocks::StepWalk{{form, "attention_step_window", 128, p.kv_heads(), kPartitions, z}, /*scales_behind=*/true}.record(
        s_.kernels, t.into, t.view.ctl, q, {c.k, c.v, c.ks, c.vs}, parts, tail.all());
  };
  const auto fold = [&](const std::string& attn) {
    mqb::blocks::ArgList rest;
    rest.ptr(out).ptr(own_sinks).ptr(gate);
    if (table) rest.ptr(table);
    mqb::blocks::StepFold{{attn, "attention_step_window_reduce", 128, p.q_heads(), m}}.record(s_.kernels, t.into, t.view.ctl, parts,
                                                                                rest.all());
  };
  if (table) {
    // a work-group a run of one request's rows; a row's blocks and sums are its own list's
    const std::string attn = p.split() ? kernels::attention::tp_step_window_rows(m, v.window != 0,
        kv8) : kernels::attention::step_window_rows(m, v.window != 0, kv8);
    mqb::blocks::ArgList more;
    more.ptr(table).num(ring_rows);
    if (!v.window) more.ptr(all_pages);
    if (t.tree) more.ptr(t.tree);
    read(attn + (t.tree ? kTreeForm : ""), t.rows() ? std::min(m, t.form.runs) : 1, more);
    return fold(attn);
  }
  if (t.form.deep && !v.window) {
    // the prompt pass's attention over key spans, then its merge: every span's work-group is busy
    const std::string deep = deep_attention(p, kv8);
    const auto spans = [&](const auto&... keys) {
      s_.launch_3d(t.into, deep, "attention_prompt_window", kernels::attention::kPromptWindowGroup, 1, p.kv_heads(),
          kPartitions, q, c.k, c.v,
                   keys..., out, t.view.ctl, relative, rel, sinks, gate, part, t.view.pages);
    };
    if (kv8) spans(c.ks, c.vs);
    else spans();
    s_.launch(t.into, deep, "attention_prompt_window_merge", D::head_dim, p.q_heads(), m, part, out, t.view.ctl, kPartitions,
              own_sinks, gate);
    return;
  }
  // the rows over the grid's z, where that keeps the card's work-groups busy
  const uint32_t row_split = m > 1 && (p.split() || m >= kernels::attention::kOneCardAttnRowSplitFrom) ?
      kernels::attention::kTpAttnRowSplit : 1;
  const std::string attn =
      (p.split() ? kernels::attention::tp_step_window(m, v.window != 0) : kernels::attention::step_window(m,
          v.window != 0)) + (kv8 ? "_KV8" : "");
  const std::string decode = attn + (row_split > 1 ? "_RS2" : "") + (v.window ? "" : "_PAGED");
  mqb::blocks::ArgList more;
  if (!v.window) more.ptr(t.view.pages);
  read(decode, row_split, more);
  fold(attn);
}

// The routed experts over the activations, their output convolution and the partial sum into `next`.
void Decode::experts(const Step& t, const Inkling2Visit& v, uint32_t index, const std::string& layer, void* next) {
  const uint32_t m = t.m;
  const Part& p = s_.part;
  void* route = at(s_.scratch.routes, size_t(index) * m * 32 * kWord);
  // The router's logits a work-group a tile, then the selection; the logits pass through the head's buffer, which the
  // head writes only behind the last visit.
  s_.launch(t.into, kernels::experts::fp4_route() + "_M1_FUSED", "experts_step_fp4_route_logits",
      16 * kernels::experts::kFp4RouteSplit, 8, m,
            s_.weight(layer + "mlp.gate.weight"), t.activ(0), at(s_.scratch.logits));
  const void* taps = s_.weight(layer + "mlp_sconv.weight");
  const void* history = t.history(s_.state.conv_mlp, index);
  void* raw = raw_rows(s_, index, m).mlp;
  void* tap = nullptr;
  for (uint32_t i = 0; i + 1 < kTapVisits.size(); ++i)
    if (index + 1 == kTapVisits[i]) tap = s_.step_taps.at(0, i);
  // on a card among several: the card's part of every routed expert's width, summed with the others' behind it
  void* share = p.split() ? landing(m)->own : nullptr;
  using mqb::blocks::ExpertRows;
  mqb::blocks::ExpertStep e;
  // more than one row: each expert of the rows' union read once for every row that chose it, a row's sums the one-row
  // kernels'
  e.rows = {.rows = m, .order = m == 1 ? ExpertRows::Order::Each : ExpertRows::Order::Planned, .several = t.rows()};
  e.widths = expert_widths(p);
  e.weights = s_.experts(v.layer);
  e.room = {.route = route, .plan = at(s_.scratch.expert_union), .inner = at(s_.scratch.expert_hidden),
            .parts = at(s_.scratch.expert_output)};
  e.in = t.activ(0);
  e.out = share ? share : raw;
  mqb::blocks::ListRecorder to(t.into.list, s_.kernels);
  mqb::blocks::ExpertLayer::step(
      e,
      {.bind = {kernels::experts::fp4_route_select(), "experts_step_fp4_route", 128, 1, m}, .logits = at(s_.scratch.logits),
       .bias = s_.weight(layer + "mlp.gate.bias")},
      to, [&](mqb::blocks::Binding last, mqb::blocks::ArgList a) {   // the experts' output convolution folded in
        if (m == 1) {
          if (!share) last.binary += "_POST", a.ptr(history).ptr(taps).ptr(next).ptr(tap);
        } else {
          a.ptr(history).ptr(taps).ptr(share ? share : raw).ptr(next).ptr(share ? nullptr : tap);   // a part stops at the sum
          if (!share && t.rows()) a.ptr(t.table).num(t.conv_h());
          if (!share && t.tree) last.binary += kTreeForm, a.ptr(t.tree);
        }
        to.run(last, a);
      });
  if (share) sum_conv(t, share, raw, history, taps, next, next, tap);
}

// One visit: its rows from `current`, its output's rows into `next`. `finished`: the block banks written so far.
void Decode::visit(const Step& t, const Inkling2Visit& v, uint32_t index, void* current, void* next,
                   uint32_t& finished) {
  const uint32_t m = t.m, l = v.layer;
  const std::string layer = inkling2_layer_prefix(l), a = layer + "attn.";
  // Every pass of the core starts at the prelude's residual. Passes two and three also mix the previous pass's
  // midpoint and output into their controllers.
  if (l == D::core_start && v.pass == 0) {
    t.into.list.copy(t.residual(2), current, t.hidden);
  } else if (l == D::core_start) {
    t.into.list.copy(t.residual(4), current, t.hidden);
    t.into.list.copy(current, t.residual(2), t.hidden);
    finished = D::core_start / D::block_layers;
    s_.launch(t.into, std::string(kernels::residual::kConvMixController), "residual_conv_mix_cross", 128, m,
        4 * (D::core_end - D::core_start),
              t.residual(3), s_.weight(kRoot + "middle_cycle_cross_pass_queries"),
              s_.weight(kRoot + "middle_cycle_cross_pass_kv_queries"), at(s_.scratch.messages), m);
  }
  if (l == D::core_start + D::block_layers) t.into.list.copy(t.residual(3), current, t.hidden);
  const auto message = [&](uint32_t stream) -> const void* {
    return v.controller ? at(s_.scratch.messages, (4 * (l - D::core_start) + stream) * t.hidden) : nullptr;
  };

  const bool window = v.window != 0;
  const void* qnorm = s_.weight(layer + (window ? "attn_norm.weight" : "q_input_norm.weight"));
  const void* knorm = window ? qnorm : s_.weight(layer + "k_input_norm.weight");
  const void* vnorm = window ? qnorm : s_.weight(layer + "v_input_norm.weight");
  if (l == 0) {
    s_.launch(t.into, kGlue, "residual_conv_mix_norm", 128, m, 1, current, nullptr, qnorm, t.activ(0), s_.desc.eps);
  } else {
    const void* query = s_.weight(kRoot + "attn_res.attn_queries." + std::to_string(l - 1));
    if (v.controller)
      control(t, current, query, message(0), layer, std::array{"attn", "k", "v"}, {qnorm, knorm, vnorm}, window,
              finished);
    else
      mix_norm(t, current, query, window ? 1 : 3, finished, qnorm, window ? nullptr : knorm, window ? nullptr : vnorm);
  }
  const bool one_stream = window && !v.controller;   // q, k and v read the same rows
  attention(t, v, index, a, t.activ(one_stream ? 0 : 1), t.activ(one_stream ? 0 : 2));

  // o_proj, the output convolution over the row's own request and the partial sum before the experts' mix
  const Raw raw = raw_rows(s_, index, m);
  const void* history = t.history(s_.state.conv_attn, index);
  const void* taps = s_.weight(layer + "attn_sconv.weight");
  const void* prior = v.block_boundary ? nullptr : current;
  const std::string wo = a + "wo_ud.weight";
  const void* in = at(s_.scratch.attn_output);
  const auto post = [](std::string binary) {
    return mqb::blocks::Binding{std::move(binary), "linear_rows_int8", 256, D::hidden / 32};
  };
  if (s_.part.split()) {
    void* share = landing(m)->own;
    s_.fused(t.into, post(kernels::linear::tp_o_proj(m)), wo, in, share);
    sum_conv(t, share, raw.attn, history, taps, prior, next, nullptr);
  } else if (t.tree) {
    s_.fused(t.into, post(kernels::linear::o_proj_conv_rows(m) + kTreeForm), wo, in, raw.attn, history, taps, prior, next, t.table,
             t.conv_h(), t.tree);
  } else if (t.rows()) {
    s_.fused(t.into, post(kernels::linear::o_proj_conv_rows(m)), wo, in, raw.attn, history, taps, prior, next, t.table, t.conv_h());
  } else if (m == 1) {
    s_.fused(t.into, post(kernels::linear::o_proj_conv()), wo, in, raw.attn, history, taps, prior, next);
  } else {
    s_.linear(t.into, wo, m, in, raw.attn);
    s_.launch(t.into, kGlue, "residual_conv_mix_post", 128, D::hidden / 128, m, raw.attn, history, taps, prior, next, nullptr);
  }
  if (v.block_boundary) t.into.list.copy(at(s_.scratch.block_bank, finished++ * t.hidden), current, t.hidden);

  const void* query = s_.weight(kRoot + "attn_res.mlp_queries." + std::to_string(l));
  const void* norm = s_.weight(layer + "mlp_norm.weight");
  if (v.controller)
    control(t, next, query, message(3), layer, std::array{"mlp"}, {norm, nullptr, nullptr}, true, finished);
  else
    mix_norm(t, next, query, 1, finished, norm, nullptr, nullptr);
  experts(t, v, index, layer, next);
}

void Decode::step(const Into& into, const StepForm& form, const View& view) {
  const uint32_t m = form.rows;
  const Step t{into, form, view, s_, m, m * D::hidden * kF32, m * D::hidden * kBf16, m * s_.part.q_n() * kF32,
               m * s_.part.rel_n() * kF32, form.runs ? s_.card_words().rows : nullptr,
               form.tree ? s_.card_words().tree : nullptr};
  void *current = t.residual(0), *next = t.residual(1);
  // more than kRows rows: the ids lie in Control::wide_cur
  s_.launch(into, m > kRows ? std::string(kernels::residual::kConvMixWide) : kGlue, "residual_conv_mix_embed_norm",
      128, m, 1, view.ctl,
            s_.weight(kRoot + "embed.weight"), s_.weight(kRoot + "embed_norm.weight"), current, s_.desc.eps);
  uint32_t finished = 0, index = 0;
  for (const Inkling2Visit& v : s_.desc.visits) {
    into.list.layer(v.layer);
    visit(t, v, index++, current, next, finished);
    std::swap(current, next);
  }
  into.list.layer(l0::Launches::kNone);
  mix_norm(t, current, s_.weight(kRoot + "attn_res.output_query"), 1, finished, s_.weight(kRoot + "norm.weight"),
           nullptr, nullptr);
  if (s_.step_taps)
    s_.launch(into, kGlue, "residual_conv_mix_tap", 128, D::hidden / 128, m, nullptr, t.activ(0), s_.step_taps.at(),
              uint32_t(kTapVisits.size() - 1));
  const mqb::blocks::BestId best = Share::best_id(m);
  void *logits = at(s_.scratch.logits), *parts = at(s_.scratch.argmax_parts);
  if (form.candidates) {
    s_.candidate_head().record(s_.kernels, into, t.activ(0), logits, at(s_.scratch.head_scratch), parts, m);
  } else {
    s_.linear(into, kRoot + "unembed.weight", m, t.activ(0), logits);
    best.parts(s_.kernels, into, logits, parts, m);
  }
  best.pick(s_.kernels, into, view.ctl, parts);
}

void Decode::keep(const Into& into, const View& view, uint32_t had, uint32_t kept) {
  s_.launch(into, s_.part.split() ? std::string(kernels::residual::kTpConvMix) : kGlue, "residual_conv_mix_commit", 128,
            2 * (s_.part.kv_n() + D::hidden) / 128, D::visit_count, at(s_.scratch.pending_conv),
            at(s_.state.conv_k, view.conv_kv), at(s_.state.conv_v, view.conv_kv), at(s_.state.conv_attn, view.conv_h),
            at(s_.state.conv_mlp, view.conv_h), had, kept, nullptr);
}

void Decode::keep_rows(const Into& into, bool tree) {
  const KeepWords& w = s_.card_words().keep;
  const std::string glue = (s_.part.split() ? std::string(kernels::residual::kTpConvMix) : kGlue) + "_ROWS";
  const auto commit = [&](const std::string& form, const auto&... tail) {
    s_.launch_3d(into, form, "residual_conv_mix_commit", 128, 2 * (s_.part.kv_n() + D::hidden) / 128, D::visit_count, kStepRows,
                 at(s_.scratch.pending_conv), at(s_.state.conv_k), at(s_.state.conv_v), at(s_.state.conv_attn),
                 at(s_.state.conv_mlp), &w.pos, w.rows, uint32_t(s_.conv_kv_stride() / kF32),
                 uint32_t(s_.conv_h_stride() / kF32), tail...);
  };
  if (tree) commit(glue + kTreeForm, static_cast<const mqb::draft_tree::TreeRow*>(s_.card_words().keep_tree));
  else commit(glue);
}

// The attention's partial sums are scratch the next list writes before it reads: the chunks' best lie there, then the
// rows' ids and their logits.
Decode::Best Decode::best_words(uint32_t rows) const {
  return {reinterpret_cast<uint32_t*>(at(s_.scratch.attention_parts, Share::best_ids().parts_bytes(rows))),
          size_t(rows) * kBest * 8};
}

void Decode::best(const Into& into, uint32_t rows) {
  uint32_t* const ids = best_words(rows).ids;
  Share::best_ids().record(s_.kernels, into, at(s_.scratch.logits), at(s_.scratch.attention_parts), ids,
                           ids + size_t(rows) * kBest, rows);
}

}  // namespace model::inkling2
