// The form of block drafters whose linears are packed 4-bit groups of 256 inputs with fractional offsets, beside a model that
// gives its embedding and head in the same packing: whole on one card; on two, half the heads and half the MLP on each,
// the residual whole on both, and the walk on the first over both cards' candidates. A block has up to 16 rows.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/bf16.h"
#include "common/fq4.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"
#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"
#include "mqb/speculation/kinds/dflash/block.h"
#include "mqb/speculation/kinds/dflash/forms.h"
#include "mqb/speculation/kinds/dflash/tensors.h"

namespace mqb::speculation::dflash {
namespace {

using blocks::KernelSet;

constexpr uint32_t kM = 16;                // a block's rows
constexpr uint32_t kRing = 2048;           // the context's positions, the attention's window
constexpr uint32_t kPart = 64;             // the ring rows a work-group of the attention reads
constexpr uint32_t kGroup = 256;           // the inputs a scale and an offset belong to

struct Lists {   // the ones the build holds kernels for
  std::vector<DraftList> drafts;
  std::vector<FollowList> follows;
  uint32_t rows() const {   // of the widest
    uint32_t n = 0;
    for (const DraftList& l : drafts) n = std::max(n, l.rows);
    for (const FollowList& l : follows) n = std::max(n, l.rows);
    return n;
  }
};
std::string over(uint32_t rows, uint32_t blocks) { return "_M" + std::to_string(rows) + "_S" + std::to_string(blocks); }

// The kernels of a checkpoint's shape; null: the build has none.
using Build = kernels::drafter::PackedBuild;
const Build* built_for(const DFlashDesc& d) {
  for (const Build& b : kernels::drafter::kPackedBuilds) {
    const kernels::drafter::Shape& s = b.shape;
    if (d.hidden == s.H && d.inter == s.I && d.q_heads == s.NH && d.kv_heads == s.NKV && d.head_dim == s.HD &&
        d.block == s.M && d.vocab == s.vocab && d.layers == b.layers && d.taps.size() == s.ntaps && d.eps == b.eps &&
        d.conv_group == s.group && d.conv_taps == s.ctaps && d.sel_rank == s.rank && d.sel_top_k == kWidth &&
        d.in_scale == 1.0f && d.out_mult == 1.0f && d.softcap == 0.0f &&
        d.all_rotated() && std::ranges::all_of(d.window, [&](uint32_t w) { return w == s.win; }) &&
        std::ranges::all_of(d.causal, [&](bool c) { return c == s.causal; }))
      return &b;
  }
  return nullptr;
}

// This card's widths.
struct Dims {
  const Build* build = nullptr;
  DFlashDesc d;
  uint32_t rank = 0, cards = 1, requests = 1;
  bool pairs = false;

  uint32_t q_heads() const { return d.q_heads / cards; }
  uint32_t kv_heads() const { return d.kv_heads / cards; }
  uint32_t q_n() const { return d.q_n() / cards; }
  uint32_t kv_n() const { return d.kv_n() / cards; }
  uint32_t qkv_n() const { return q_n() + 2 * kv_n(); }
  uint32_t inter() const { return d.inter / cards; }
  uint32_t vocab() const { return d.vocab / cards; }
  uint32_t fc_k() const { return d.fc_k(d.hidden); }
  bool walks() const { return rank == 0; }
  size_t kv_row() const { return size_t(2) * kv_n() * 4; }       // the projection's k||v of a row
  std::string share() const { return cards > 1 ? "_TP" : ""; }
  kernels::drafter::Shape shape() const {
    kernels::drafter::Shape s = build->shape;
    s.NH = q_heads(), s.NKV = kv_heads(), s.I = inter();
    return s;
  }

  Lists lists() const {
    Lists v{.drafts = {{.rows = kM, .blocks = 1, .holds = 1, .deepest = kM, .lone = true}},
            .follows = {{.rows = 8, .blocks = 1, .lone = true, .stride = kM}, {.rows = kM, .blocks = 1, .lone = true, .stride = kM}}};
    const auto built = [&](const std::string& kernel, uint32_t rows, uint32_t blocks, const std::string& of) {
      return KernelSet::built(kernel + over(rows, blocks) + of);
    };
    const auto several = [&](uint32_t rows, uint32_t blocks) {
      return DraftList{.rows = rows, .blocks = blocks, .holds = std::min(blocks, requests), .deepest = kernels::drafter::kM};
    };
    for (const DraftList& l : {several(kM, kernels::drafter::kSeqs), several(2 * kM, kernels::drafter::kSeqsWide)}) {
      if (l.least() > requests || !built(build->prep, l.rows, l.blocks, share())) continue;
      v.drafts.push_back(l);
      v.follows.push_back({.rows = l.rows, .blocks = l.blocks, .stride = l.rows});
    }
    // past eight requests on two cards: beside the list of eight, whose other kernels it reads
    const DraftList most = several(2 * kM, kernels::drafter::kSeqsMost);
    if (cards > 1 && requests > kernels::drafter::kSeqsWide && v.drafts.back().blocks == kernels::drafter::kSeqsWide &&
        built(build->attn_part, most.rows, most.blocks, share()) && built(build->select, most.rows, most.blocks, ""))
      v.drafts.push_back(most);
    return v;
  }
};

// Its outputs [first, first + n) (n 0: all).
blocks::StepLinear step(const Slot& w, bool pairs, bool three = false, uint32_t first = 0, uint32_t n = 0) {
  return {.w = {.form = blocks::Matrix::Form::Packed4, .K = w.K, .N = n ? n : w.N, .data = w.ptr(), .scales = w.scales(),
                .offsets = w.offsets(), .first = first, .of = w.N},
          .three = three, .pairs = pairs};
}
struct Held {   // a card's
  Weights w;
  std::unique_ptr<l0::Mem> inv_freq, mask_row;   // fp32 [head_dim / 2], [hidden]
};
constexpr size_t packed_bytes(size_t K, size_t N) { return K * N / 2 + K / kGroup * N * 4; }
size_t weight_bytes(const Dims& s) {
  const DFlashDesc& d = s.d;
  const size_t H = d.hidden, rank = d.sel_rank;
  const size_t layer = packed_bytes(H, s.qkv_n()) + packed_bytes(s.q_n(), H) + packed_bytes(H, 2 * s.inter()) +
                       packed_bytes(s.inter(), H) + 2 * H * d.kproj_n() * 2 + 2 * 4 * H * 4 + 2 * H * 4;
  return packed_bytes(s.fc_k(), H) + d.layers * layer + 3 * H * 4 + size_t(d.layers) * 2 * d.head_dim * 4 +
         d.head_dim / 2 * 4 + (s.walks() ? H * rank * 2 + 2 * size_t(d.vocab) * rank * 2 : 0);
}

std::vector<Entry> scratch_bytes(const Dims& s) {
  const size_t rows = s.lists().rows(), H = s.d.hidden;
  using S = Scratch;
  std::vector<Entry> v{
      {&S::resid, rows * H * 4},
      {&S::h, rows * H * 4},
      {&S::x, rows * H * 2},
      {&S::xa, rows * std::max<size_t>({H, s.q_n(), s.inter()}) * 2},
      {&S::gout, rows * std::max<size_t>({H, s.qkv_n(), 2 * s.inter()}) * 4},
      {&S::co, rows * s.d.kproj_n() * 4},
      {&S::q, rows * s.q_n() * (4 + 6)},   // fp32, then its bf16 split in three
      {&S::kb, rows * s.kv_n() * 4},
      {&S::vb, rows * s.kv_n() * 4},
      {&S::part, size_t(s.q_heads()) * (kRing / kPart) * rows * (s.d.head_dim + 2) * 4},
      {&S::kv, s.d.layers * rows * s.kv_row()},
      {&S::ahead, 2 * s.d.layers * rows * s.kv_row()},   // a step's rows projected behind it, two steps in turn
      {&S::logits, (rows - 1) * s.vocab() * 4},
      {&S::top, (rows - 1) * packed4_top_chunks(s.vocab()) * kWidth * 8},
      {&S::cand, (rows - 1) * kWidth * 4},
      {&S::unary, (rows - 1) * kWidth * 4}};
  if (s.walks()) v.push_back({&S::hid, rows * s.d.sel_rank * 4});
  return v;
}

// ---- which kernels ---------------------------------------------------------------------------------------------------

DraftKernels kernels_of(const Dims& s, const DraftList& l) {
  const Build& k = *s.build;
  const std::string share = s.share();
  // a request's own list reads two blocks of 8 rows a work-group of its attention
  const uint32_t lanes = (l.lone ? 2 : 1) * 16 * (s.q_heads() / s.kv_heads());
  if (l.lone) {
    const std::string rows = "_M" + std::to_string(kM);
    return {.prep = k.prep + rows + share, .part = k.attn_part + rows + share, .reduce = k.attn_reduce + rows + share,
            .select = k.select + rows, .part_lanes = lanes, .part_positions = kPart};
  }
  // the kernels that bind a ring or a control block a request are the list's own; the others read only the row table
  // and are the eight-ring list's at sixteen blocks
  const std::string own = over(l.rows, l.blocks);
  const std::string by_table = over(l.rows, std::min(l.blocks, uint32_t(kernels::drafter::kSeqsWide))) + share;
  return {.prep = k.prep + by_table, .part = k.attn_part + own + share, .reduce = k.attn_reduce + by_table,
          .select = k.select + own, .part_lanes = lanes, .part_positions = kPart, .part_blocks = l.blocks};
}
FollowKernels kernels_of(const Dims& s, const FollowList& l) {
  const std::string lone = s.build->prep + ("_M" + std::to_string(kM)) + s.share();
  return {.norm = {lone, "drafter_prep_norm"}, .store = l.lone ? lone : s.build->prep + over(l.rows, l.blocks) + s.share()};
}

Values values_of(const Dims& s) {
  Values v;
  v.name = "dflash";
  v.desc = s.d;
  v.pairs = s.pairs;
  Lists l = s.lists();
  v.rows = l.rows();
  v.drafts = std::move(l.drafts);
  v.follows = std::move(l.follows);
  v.projects = {8, kM};
  return v;
}

// ---- the weights -----------------------------------------------------------------------------------------------------

// Names the drafter's weights (Values::key): FNV-1a over its shape and two of its norms.
uint64_t key_of(l0::Context& ctx, const Weights& w) {
  uint64_t key = 14695981039346656037ull;
  const auto name = [&](const void* p, size_t n) {
    for (size_t i = 0; i < n; ++i) key = (key ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
  };
  const DFlashDesc& d = w.desc;
  name(&d.layers, sizeof(d.layers));
  name(&d.hidden, sizeof(d.hidden));
  name(&d.block, sizeof(d.block));
  l0::CmdList now = l0::CmdList::immediate(ctx);
  std::vector<float> row(d.hidden);
  for (const Slot* s : {&w.hidden_norm, &w.final_norm}) now.copy(row.data(), s->ptr(), s->bytes()), name(row.data(), s->bytes());
  return key;
}

// What the start makes itself: the angles' steps and the mask's row of the model's embedding `table`, unpacked and
// rounded as the model's own embedding launch rounds it.
void make_rows(const DFlashDesc& d, const Weight& table, Memory& memory, Held& out) {
  l0::CmdList now = l0::CmdList::immediate(memory.ctx);
  const auto put = [&](const std::vector<float>& v) {
    auto m = memory.make(v.size() * 4);
    now.copy(m->ptr(), v.data(), v.size() * 4);
    return m;
  };
  std::vector<float> inv(d.head_dim / 2);
  for (uint32_t j = 0; j < inv.size(); ++j) inv[j] = float(1.0 / std::pow(d.theta, double(2 * j) / double(d.head_dim)));
  out.inv_freq = put(inv);
  const uint32_t H = d.hidden;
  std::vector<uint8_t> codes(H / 2);
  std::vector<uint16_t> scale(H / kGroup), offset(H / kGroup);
  now.copy(codes.data(), at(table.data, size_t(d.mask_id) * codes.size()), codes.size());
  now.copy(scale.data(), at(table.scales, size_t(d.mask_id) * scale.size() * 2), scale.size() * 2);
  now.copy(offset.data(), at(table.offsets, size_t(d.mask_id) * offset.size() * 2), offset.size() * 2);
  std::vector<float> mask(H);
  for (uint32_t i = 0; i < H; ++i) {
    const float q = float(i & 1 ? codes[i / 2] >> 4 : codes[i / 2] & 0xF);
    const float v = (q + common::f16_to_f32(offset[i / kGroup])) * common::f16_to_f32(scale[i / kGroup]);
    mask[i] = common::bf16_to_f32(common::f32_to_bf16(v));
  }
  out.mask_row = put(mask);
}

// `down` on a card of two (9,984 inputs) takes 3 slices in a request's own list (3.562 ms a draft against 3.590 at 4)
// and 4 in the lists over several where the build holds the 32-row forms (8 requests at 3 drafts 4.885 ms against
// 4.991). A request's scores then differ in their last bits between its own list and one over several: 120 of 120 ids
// the same at 15 drafts, the head logits' cosine 0.9999993 at least.
Body body_of(const Held& held, const Dims& s) {
  const Weights& w = held.w;
  const bool one = s.cards == 1;   // where the paired form is faster: every shape on one card, the hidden's on two
  const auto dense = [](const Slot& m) {
    return blocks::StepLinear{.w = {.form = blocks::Matrix::Form::Dense, .K = m.K, .N = m.N, .data = m.ptr()}};
  };
  Body b;
  b.fc = step(w.fc, true);
  b.hidden_norm = w.hidden_norm.ptr();
  b.final_norm = w.final_norm.ptr();
  b.qk_norm = w.qk_norm.ptr();
  b.rope = held.inv_freq->ptr();
  b.mask = held.mask_row->ptr();
  if (s.walks()) b.sel_proj = dense(w.sel_proj), b.pred = w.pred.ptr(), b.succ = w.succ.ptr();
  for (const LayerWeights& L : w.layers) {
    const bool three = L.down.K == 9984 && L.down.N == 6656;
    b.layers.push_back({.qkv = step(L.qkv, one), .o = step(L.o, true), .gate_up = step(L.gate_up, one),
                        .down = step(L.down, true, three),
                        .down_shared = step(L.down, true, three && kernels::linear::packed4_rows() == 16),
                        .kv = step(L.qkv, one, false, s.q_n(), 2 * s.kv_n()),
                        .attn_kproj = dense(L.attn_kproj), .mlp_kproj = dense(L.mlp_kproj),
                        .attn_base = L.attn_base.ptr(), .mlp_base = L.mlp_base.ptr(),
                        .in_norm = L.norms.ptr(), .post_norm = L.norms.as<float>() + s.d.hidden});
  }
  return b;
}

// --- the form ------------------------------------------------------------------------------------------------------

enum Crossing : uint32_t { kMail, kTop };   // the landings asked for: the rows' sums, card 1's ids

class Packed4Form final : public Form {
  static Dims dims(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load, uint32_t rank) {
    return {.build = built_for(d), .d = d, .rank = rank, .cards = uint32_t(cards.size()), .requests = cards[0]->requests(), .pairs = load.pairs};
  }

 public:
  bool fits(const DFlashDesc& d, std::span<Taps* const> cards, const Load&, std::string* why) const override {
    const Embedding e = cards[0]->embedding();
    if (!d.v2() || e.table.bits != 4 || e.table.group != kGroup || !e.table.offsets) return false;   // another form's
    const auto no = [&](const std::string& reason) {
      if (why) *why = reason;
      return false;
    };
    if (!built_for(d)) return no("the build has no kernels for a packed 4-bit drafter of this shape");
    const TapRows t = cards[0]->rows();
    if (t.hidden != d.hidden || !std::ranges::equal(t.layers, d.taps) || t.block != 0)
      return no("the model does not give the rows this drafter was trained on");
    if (cards.size() > 2) return no("the drafter lies on one card or on two, not on " + std::to_string(cards.size()));
    return true;
  }
  std::vector<Plan> plan(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load) const override {
    std::vector<Plan> out;
    for (uint32_t r = 0; r < cards.size(); ++r) {
      const Dims s = dims(d, cards, load, r);
      out.push_back({weight_bytes(s) + total(scratch_bytes(s)), {r * s.kv_heads(), s.kv_heads()},
                     places(values_of(s).drafts, s.requests)});
    }
    return out;
  }
  model::CrossingAsk crossings(const DFlashDesc& d, std::span<Taps* const> cards,
                               const Load& load) const override {
    if (cards.size() == 1) return {};
    const Dims s = dims(d, cards, load, 0);
    const uint32_t rows = s.lists().rows();
    return {.landings = {mail_landing(rows, d.hidden), ids_landing(rows - 1)}};
  }
  std::vector<std::unique_ptr<Recorder>> make(std::span<l0::Context* const> ctx, std::span<Taps* const> cards,
                                              std::span<const model::CardSeat> own, const Load& load) const override {
    const auto files = mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(std::string(load.path)));
    const DFlashDesc d = dflash_desc_from_config(files->config());
    std::vector<std::shared_ptr<Held>> held;
    std::vector<mqb::loader::Table> tables;
    for (uint32_t r = 0; r < cards.size(); ++r) {
      held.push_back(std::make_shared<Held>());
      tables.push_back(table_of(held[r]->w, d, {.packing = Packing::Fq4, .selector = dims(d, cards, load, r).walks()},
                                {r, uint32_t(cards.size())}, files));
    }
    std::vector<mqb::loader::Table*> of;
    for (mqb::loader::Table& t : tables) of.push_back(&t);
    mqb::loader::load(of, ctx, {.name = "DFlash drafter"});
    std::vector<std::unique_ptr<Recorder>> out;
    for (uint32_t r = 0; r < cards.size(); ++r) {
      const Dims s = dims(d, cards, load, r);
      const Build& k = *s.build;
      const Head h = cards[r]->head();
      Memory memory{*ctx[r], tables[r].bytes(mqb::loader::Place::Card)};
      make_rows(d, cards[r]->embedding().table, memory, *held[r]);
      if (const size_t want = weight_bytes(s); memory.bytes != want)
        throw std::logic_error("speculation::dflash: the weights take " + std::to_string(memory.bytes) + " B, and the plan counted " +
                               std::to_string(want));
      Parts p;
      p.values = values_of(s);
      p.heads = {r * s.kv_heads(), s.kv_heads()};
      p.shape = s.shape();
      p.scratch = memory.scratch(scratch_bytes(s));
      p.values.key = key_of(*ctx[r], held[r]->w);
      p.body = body_of(*held[r], s);
      p.weights = held[r];
      for (const DraftList& l : p.values.drafts) p.drafts.push_back(kernels_of(s, l));
      for (const FollowList& l : p.values.follows) p.follows.push_back(kernels_of(s, l));
      p.embed = {k.embed.binary, k.embed.entry};
      p.wide_kernels = k.proj_wide + s.share();
      p.wide = packed4_wide(p.shape, {k.linear_wide.binary, k.linear_wide.entry}, {k.tap_f32.binary, k.tap_f32.entry});
      // the 16 best ids of each 4,096 logits behind a threshold where the build holds that kernel: the same pairs in
      // another order, which the second stage does not read
      const std::string top = k.topk + (s.cards > 1 ? "_B" + std::to_string(h.first) : std::string());
      const std::string quick = k.top16 + s.share();
      const Weight& e = h.exact;
      Packed4Head head{
          .exact = {.w = {.form = blocks::Matrix::Form::Packed4, .K = e.K, .N = e.N, .data = e.data, .scales = e.scales,
                          .offsets = e.offsets},
                    .pairs = s.cards == 1},
          .hidden = d.hidden,
          .first = KernelSet::built(quick) ? Kernel{quick, "drafter_candidate_select1"} : Kernel{top, "drafter_topk_stage1"},
          .second = top, .mult = d.out_mult, .cap = d.softcap, .walks = s.walks()};
      if (s.cards > 1) {
        const bool by_row = KernelSet::built(k.sum_row.binary);
        const Build::Kernel &sum = by_row ? k.sum_row : k.sum_mail, &cross = s.walks() ? k.top_merge : k.top_send;
        p.sum = mailed_sum(own[r].landings[kMail], d.hidden, r, {sum.binary, sum.entry}, by_row);
        head.cross = {cross.binary, cross.entry};
        head.landing = own[r].landings[kTop];
      }
      p.ranking = packed4_ranking(std::move(head));
      p.gives_rows = s.walks();
      p.projects_first = true;
      p.of_several = s.cards > 1;
      p.bytes = memory.bytes;
      out.push_back(make_block(*ctx[r], *cards[r], std::move(p)));
    }
    return out;
  }
};

}  // namespace

const Form& packed4_form() {
  static const Packed4Form form;
  return form;
}

}  // namespace mqb::speculation::dflash
