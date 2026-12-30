#include "kernels/drafter/kernels.h"
#include "mqb/speculation/kinds/dflash/block.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "l0/launches.h"
#include "mqb/speculation/kinds/dflash/bytes.h"

namespace mqb::speculation::dflash {
namespace {

using Grid = Launcher::Grid;

constexpr uint32_t kIdWord = 32;   // the word the packed embedding's kernel reads its id at

uint32_t groups(uint32_t n) { return (n + kernels::drafter::kWg - 1) / kernels::drafter::kWg; }

class Block final : public Recorder {
 public:
  Block(l0::Context& ctx, Taps& taps, Parts parts)
      : taps_(taps), p_(std::move(parts)), v_(p_.values), s_(p_.shape), w_(p_.body), t_(p_.scratch),
        launch_(ctx, p_.of_several) {}

  const Values& values() const override { return v_; }
  Heads heads() const override { return p_.heads; }
  Codebooks codebooks() const override { return {w_.pred, w_.succ}; }
  size_t bytes() const override { return p_.bytes; }

  Left draft(const DraftBind& b, uint32_t stage, l0::CmdList& into) override;
  void follow(const FollowBind& b, l0::CmdList& into) override;
  void project(const ProjectBind& b, l0::CmdList& into) override;
  void prompt(const PromptBind& b, l0::CmdList& into) override;

 private:
  // A draft list as its launches read it: its rows' blocks from a request's control blocks, or from the row table,
  // which the kernels over one that need no table otherwise take in front (`table`).
  struct List {
    const DraftBind& b;
    const DraftKernels& k;
    uint32_t M;
    const void* control;
    std::vector<const void*> table{};
  };
  List list_of(const DraftBind& b) const;

  void linear(l0::CmdList& into, uint32_t rows, const blocks::StepLinear& w, const void* x, void* out) {
    launch_(into, w, rows, x, out);
  }
  void norm(l0::CmdList& into, const List& l, const void* w) {
    launch_(into, l.k.prep, "drafter_prep_norm", kernels::drafter::kWg, {1, l.M}, t_.resid->ptr(), w, t_.h->ptr(),
        t_.x->ptr());
  }
  void sum(l0::CmdList& into, uint32_t rows, const blocks::StepLinear& w) {
    if (p_.sum) p_.sum->record(launch_, into, rows, t_.gout->ptr(), w.w.slices);
  }
  size_t ring_layer() const { return size_t(s_.win) * s_.NKV * s_.HD * 2; }
  const void* qk_norm(uint32_t layer, uint32_t which) const {
    return at(w_.qk_norm, (size_t(layer) * 2 + which) * v_.desc.head_dim * 4);
  }
  // Where row `row` of a step lies in its projection.
  void* ahead(uint32_t turn, uint32_t row) const;

  void embed(l0::CmdList& into, const List& l);
  void attention(l0::CmdList& into, const List& l, uint32_t layer);
  void swiglu(l0::CmdList& into, const List& l) {
    launch_(into, l.k.prep, "drafter_prep_silu_mul", kernels::drafter::kWg, {groups(s_.I), l.M}, t_.gout->ptr(),
        t_.xa->ptr());
  }
  void layers(l0::CmdList& into, const List& l);
  void spine_layers(l0::CmdList& into, const List& l);
  void select(l0::CmdList& into, const List& l);
  Left spine_walk(l0::CmdList& into, const List& l);
  void context(l0::CmdList& into, const FollowKernels& k, const void* taps, uint32_t rows, uint32_t stride, void* kv);

  Taps& taps_;
  Parts p_;
  const Values& v_;
  const kernels::drafter::Shape& s_;
  const Body& w_;
  const Scratch& t_;
  Launcher launch_;
};

Block::List Block::list_of(const DraftBind& b) const {
  const auto it = std::ranges::find_if(v_.drafts, [&](const DraftList& l) {
    return l.rows == b.list.rows && l.blocks == b.list.blocks && l.lone == b.list.lone;
  });
  List l{b, p_.drafts.at(size_t(it - v_.drafts.begin())), b.list.rows, b.list.lone ? b.ctrl : b.table};
  if (!b.list.lone) l.table.push_back(b.table);
  return l;
}

// ---- the layers ------------------------------------------------------------------------------------------------------

// The rows' embeddings: a block's first row its pending id's, the others the mask's.
void Block::embed(l0::CmdList& into, const List& l) {
  const Embedding e = taps_.embedding();
  if (e.table.bits == 4) {
    // a launch over all rows of one block, or one a row, which finds its own id where a block's first row does
    const bool lone = l.b.list.lone;
    for (uint32_t r = 0; r < (lone ? 1 : l.M); ++r)
      launch_(into, p_.embed.binary, p_.embed.entry, kernels::drafter::kWg, {1, lone ? l.M : 1},
              lone ? l.b.ctrl : static_cast<const void*>(static_cast<const uint32_t*>(l.b.ids) + r - kIdWord),
              e.table.data, e.table.scales, e.table.offsets, w_.mask, at(t_.resid->ptr(), size_t(r) * s_.H * 4));
    return;
  }
  if (e.norm)
    return launch_(into, kernels::drafter::embed_norm_variant(s_.H, l.M), "drafter_dspark_embed",
        kernels::drafter::kWg, {l.M}, l.control, e.table.data,
                   e.norm, w_.mask, t_.resid->ptr(), e.eps);
  launch_(into, l.k.prep, "drafter_prep_embed", kernels::drafter::kWg, {1, l.M}, l.control, e.table.data, w_.mask,
      v_.desc.in_scale * e.scale,
          t_.resid->ptr());
}

// q, k and v of the block's rows (in gout), their attention to the ring's window and to the block, into xa.
void Block::attention(l0::CmdList& into, const List& l, uint32_t layer) {
  const float scale = float(1.0 / std::sqrt(double(s_.HD)));
  std::vector<const void*> ctl{l.control}, k, v;   // one request's rows are read from two control blocks
  if (l.b.list.lone) ctl.push_back(l.b.dctl);
  for (const Ring& r : l.b.rings) k.push_back(at(r.k, layer * ring_layer())), v.push_back(at(r.v, layer * ring_layer()));
  launch_(into, l.k.prep, "drafter_prep_qkv", s_.HD, {s_.NH + 2 * s_.NKV, l.M}, l.control, t_.gout->ptr(), qk_norm(layer, 0),
          w_.rope, t_.q->ptr(), t_.kb->ptr(), t_.vb->ptr());
  launch_(into, l.k.part, "drafter_attn_part", l.k.part_lanes, {s_.NKV, s_.win / l.k.part_positions, l.k.part_blocks}, ctl,
          t_.q->ptr(), k, v, scale, t_.part->ptr());
  launch_(into, l.k.reduce, "drafter_attn_reduce", s_.HD, {s_.NH, l.M}, ctl, t_.part->ptr(), t_.q->ptr(), t_.kb->ptr(),
          t_.vb->ptr(), scale, t_.xa->ptr());
}

// The layers with their two convolutions, then the final norm: x holds the block's rows for the head.
void Block::layers(l0::CmdList& into, const List& l) {
  const uint32_t M = l.M;
  const Grid grid{groups(s_.H), M};
  const auto conv_prep = [&](const blocks::StepLinear& kproj, const void* base) {
    linear(into, M, kproj, t_.x->ptr(), t_.co->ptr());
    launch_(into, l.k.prep, "drafter_prep_conv", kernels::drafter::kWg, grid, l.table, t_.h->ptr(), t_.co->ptr(), base,
        t_.xa->ptr());
  };
  const auto conv_add = [&](const void* base) {
    launch_(into, l.k.prep, "drafter_prep_conv_add", kernels::drafter::kWg, grid, l.table, t_.gout->ptr(),
        t_.co->ptr(), base, t_.resid->ptr());
  };
  embed(into, l);
  for (uint32_t i = 0; i < w_.layers.size(); ++i) {
    const Layer& L = w_.layers[i];
    const blocks::StepLinear& down = l.b.list.lone ? L.down : L.down_shared;
    into.layer(i);
    norm(into, l, L.in_norm);
    conv_prep(L.attn_kproj, L.attn_base);
    linear(into, M, L.qkv, t_.xa->ptr(), t_.gout->ptr());
    attention(into, l, i);
    linear(into, M, L.o, t_.xa->ptr(), t_.gout->ptr());
    sum(into, M, L.o);
    conv_add(L.attn_base);
    norm(into, l, L.post_norm);
    conv_prep(L.mlp_kproj, L.mlp_base);
    linear(into, M, L.gate_up, t_.xa->ptr(), t_.gout->ptr());
    swiglu(into, l);
    linear(into, M, down, t_.xa->ptr(), t_.gout->ptr());
    sum(into, M, down);
    conv_add(L.mlp_base);
  }
  into.layer(l0::Launches::kNone);
  norm(into, l, w_.final_norm);
}

// DSpine's layers: no convolutions, and behind each the code bridge: the layer's rows read down to a code, each row's
// code gated into the next row's features, written back. x holds the block's rows for the head, raw the last layer's
// rows before their bridge, under the final norm's weights (the base logits' rows), codes and rms what the walk reads.
void Block::spine_layers(l0::CmdList& into, const List& l) {
  const uint32_t M = l.M, last = uint32_t(w_.layers.size()) - 1;
  const Bridge& br = w_.bridge;
  const auto add = [&] { launch_(into, l.k.prep, "drafter_prep_add", kernels::drafter::kWg, {groups(s_.H), M},
      t_.gout->ptr(), t_.resid->ptr()); };
  embed(into, l);
  norm(into, l, w_.layers[0].in_norm);   // a later layer's input norm is the bridge's last launch
  for (uint32_t i = 0; i <= last; ++i) {
    const Layer& L = w_.layers[i];
    into.layer(i);
    linear(into, M, L.qkv, t_.x->ptr(), t_.gout->ptr());
    attention(into, l, i);
    linear(into, M, L.o, t_.xa->ptr(), t_.gout->ptr());
    sum(into, M, L.o);
    add();
    norm(into, l, L.post_norm);
    linear(into, M, L.gate_up, t_.x->ptr(), t_.gout->ptr());
    swiglu(into, l);
    linear(into, M, L.down, t_.xa->ptr(), t_.gout->ptr());
    sum(into, M, L.down);
    add();
    launch_(into, p_.bridge, "drafter_dspine_bridge_in", kernels::drafter::kWg, {1, M}, t_.resid->ptr(), t_.x->ptr(),
        t_.rms->ptr());
    if (i == last)
      launch_(into, p_.bridge, "drafter_dspine_bridge_base", kernels::drafter::kWg, {groups(s_.H), M}, t_.resid->ptr(),
          w_.final_norm, t_.raw->ptr());
    linear(into, M, br.read[i], t_.x->ptr(), t_.gout->ptr());
    launch_(into, p_.bridge, "drafter_dspine_bridge_codes", kernels::drafter::kWg, {1, M}, t_.gout->ptr(), t_.xa->ptr());
    linear(into, M, br.codes, t_.xa->ptr(), t_.codes->ptr());
    launch_(into, p_.bridge, "drafter_dspine_bridge_message", kernels::drafter::kWg, {groups(s_.rank), M}, l.b.ctrl,
        t_.codes->ptr(), br.tsv, br.bias,
            t_.xa->ptr());
    linear(into, M, br.write[i], t_.xa->ptr(), t_.gout->ptr());
    launch_(into, p_.bridge, "drafter_dspine_bridge_out", kernels::drafter::kWg, {1, M}, t_.resid->ptr(),
        t_.gout->ptr(), t_.rms->ptr(),
            i == last ? w_.final_norm : w_.layers[i + 1].in_norm, t_.h->ptr(), t_.x->ptr());
  }
  into.layer(l0::Launches::kNone);
}

// ---- the candidates and the walk -------------------------------------------------------------------------------------

// Each block's drafts in turn, each the best of its row's candidates after the id before it.
void Block::select(l0::CmdList& into, const List& l) {
  const DraftBind& b = l.b;
  std::vector<const void*> ctl{l.control}, out(b.out.begin(), b.out.end());
  if (b.list.lone) ctl.push_back(b.dctl);
  else ctl.insert(ctl.end(), b.walked.begin(), b.walked.end());
  launch_(into, l.k.select, "drafter_select", kernels::drafter::kWg, {b.list.blocks}, ctl, t_.cand->ptr(),
      t_.unary->ptr(), t_.hid->ptr(),
          w_.pred, w_.succ, out);
}

// DSpine's walk over the ranked candidates and their base logits, and the scores after every sender.
Left Block::spine_walk(l0::CmdList& into, const List& l) {
  const DraftBind& b = l.b;
  const Bridge& br = w_.bridge;
  launch_(into, l.k.select, "drafter_select", kernels::drafter::kWg, {1}, b.ctrl, b.dctl, t_.cand->ptr(), t_.base->ptr(),
          t_.codes->ptr(), t_.rms->ptr(), br.tsv, br.tg, br.bias, b.out[0]);
  launch_(into, l.k.select, "drafter_select_table", kernels::drafter::kWg, {s_.M - 1, kernels::drafter::kTopK}, b.ctrl,
      t_.cand->ptr(), t_.base->ptr(),
          t_.codes->ptr(), t_.rms->ptr(), br.tsv, br.tg, br.bias, b.out[0]);
  return {.any = true, .walked = true};
}

Left Block::draft(const DraftBind& b, uint32_t stage, l0::CmdList& into) {
  const List l = list_of(b);
  if (stage == 1) return spine_walk(into, l);   // behind the join of the cards' candidates
  const uint32_t M = l.M;
  const bool spine = v_.desc.dspine(), walks = p_.ends == Ends::Walks;
  if (!w_.layers.empty()) spine ? spine_layers(into, l) : layers(into, l);
  const void* const x = p_.ranking->rank(launch_, into, t_, M, b.index);
  if (!x) return {.any = true};
  if (spine) {
    p_.ranking->base(launch_, into, t_, M);
    if (walks) return spine_walk(into, l);
    return {.any = true, .cand = t_.cand->ptr(), .unary = t_.unary->ptr(), .base = t_.base->ptr()};
  }
  const bool rows = walks || p_.gives_rows;
  if (rows && p_.projects_first) linear(into, M, w_.sel_proj, x, t_.hid->ptr());
  p_.ranking->join(launch_, into, t_, M);
  if (rows && !p_.projects_first) linear(into, M, w_.sel_proj, x, t_.hid->ptr());
  Left left{.any = true, .walked = walks};
  if (walks) select(into, l);
  else left.cand = t_.cand->ptr(), left.unary = t_.unary->ptr();
  if (p_.gives_rows && (v_.pairs || !walks)) left.hid = t_.hid->ptr(), left.slices = w_.sel_proj.slices(M);
  return left;
}

// ---- the context -----------------------------------------------------------------------------------------------------

// `rows` tapped rows through fc and its norm, then through each layer's k and v: fp32 [layers][slices][stride][2 kv]
// at `kv`.
void Block::context(l0::CmdList& into, const FollowKernels& k, const void* taps, uint32_t rows, uint32_t stride,
                    void* kv) {
  const blocks::StepLinear& first = w_.layers.front().kv;
  if (size_t(rows) * s_.H * 4 > t_.h->size() ||
      (kv == t_.kv->ptr() && w_.layers.size() * first.slices(rows) * stride * first.w.N * 4 > t_.kv->size()))
    throw std::logic_error("dflash: a list of " + std::to_string(rows) + " kept rows passes the scratch");
  linear(into, rows, w_.fc, taps, t_.gout->ptr());
  launch_(into, k.norm.binary, k.norm.entry, kernels::drafter::kWg, {1, rows}, t_.gout->ptr(), w_.hidden_norm, t_.h->ptr(),
          t_.x->ptr());
  for (uint32_t i = 0; i < w_.layers.size(); ++i) {
    const blocks::StepLinear& w = w_.layers[i].kv;
    linear(into, rows, w, t_.x->ptr(), at(kv, size_t(i) * w.slices(rows) * stride * w.w.N * 4));
  }
}

void* Block::ahead(uint32_t turn, uint32_t row) const {
  const uint32_t stride = v_.follows.back().stride, n = 2 * s_.NKV * s_.HD;
  if (row >= stride) throw std::logic_error("dflash: a step's row past its projection");
  return at(t_.ahead->ptr(), ((turn - 1) * w_.layers.size() * stride + row) * n * 4);
}

void Block::project(const ProjectBind& b, l0::CmdList& into) {
  const uint32_t most = taps_.most_step_rows();
  if (b.row0 >= most) throw std::invalid_argument("dflash: a projection past the step's taps");
  context(into, p_.follows.front(), at(b.taps, b.row0 * taps_.rows().row_bytes()), std::min(b.rows, most - b.row0),
          v_.follows.back().stride, ahead(b.turn, b.row0));
}

void Block::follow(const FollowBind& b, l0::CmdList& into) {
  const auto it = std::ranges::find_if(v_.follows, [&](const FollowList& l) {
    return l.rows == b.list.rows && l.blocks == b.list.blocks && l.lone == b.list.lone;
  });
  const FollowKernels& f = p_.follows.at(size_t(it - v_.follows.begin()));
  const uint32_t stride = b.list.stride ? b.list.stride : b.list.rows, most = taps_.most_step_rows();
  uint32_t rows = b.list.rows;
  if (w_.fc.any_rows()) {   // the step's last rows may be fewer than the list's
    if (b.row0 >= most) throw std::invalid_argument("dflash: a follow list past the step's taps");
    rows = std::min(rows, most - b.row0);
  }
  const void* kv = t_.kv->ptr();
  if (b.projected != 0) {
    kv = ahead(b.projected, b.row0);
    rows = std::min(rows, stride - b.row0 % stride);
  } else {
    context(into, f, at(b.taps, b.row0 * taps_.rows().row_bytes()), rows, stride, t_.kv->ptr());
  }
  std::vector<const void*> k, v;
  for (const Ring& r : b.rings) k.push_back(r.k), v.push_back(r.v);
  launch_(into, f.store, "drafter_prep_context_store", s_.HD, {uint32_t(w_.layers.size()) * 2 * s_.NKV, rows},
          b.list.lone ? b.dctl : b.table, kv, w_.qk_norm, w_.rope, k, v);
}

// A prompt's rows: the same projection with every linear as a product of many rows, and each layer's K and V into the
// ring at their positions.
void Block::prompt(const PromptBind& b, l0::CmdList& into) {
  const WideLinear::Room to = p_.wide->room(b);
  for (uint32_t off = 0, n = 0; off < b.n; off += n) {
    n = std::min(to.rows, b.n - off);
    const WideLinear::Sums fc =
        p_.wide->product(launch_, into, b, w_.fc, at(b.taps, off * taps_.rows().row_bytes()), n, to.fc);
    launch_(into, p_.wide_kernels, "drafter_project_wide_norm", kernels::drafter::kWg, {1, n}, to.fc, fc.scales,
        w_.hidden_norm, to.x, fc.scaled);
    for (uint32_t i = 0; i < w_.layers.size(); ++i) {
      const WideLinear::Sums kv = p_.wide->product(launch_, into, b, w_.layers[i].kv, to.x, n, to.kv);
      launch_(into, p_.wide_kernels, "drafter_project_wide_ctx_store", s_.HD, {2 * s_.NKV, n}, to.kv, kv.scales, qk_norm(i, 1), w_.rope,
              at(b.ring.k, i * ring_layer()), at(b.ring.v, i * ring_layer()), b.pos + off, kv.scaled);
    }
  }
}

}  // namespace

size_t total(const std::vector<Entry>& all) {
  size_t n = 0;
  for (const Entry& e : all) n += e.second;
  return n;
}

std::unique_ptr<Recorder> make_block(l0::Context& ctx, Taps& taps, Parts parts) {
  return std::make_unique<Block>(ctx, taps, std::move(parts));
}

}  // namespace mqb::speculation::dflash
