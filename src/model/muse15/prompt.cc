#include "model/muse15/prompt.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/cards/kernels.h"
#include "kernels/kernels.h"
#include "l0/launches.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/linear.h"
#include "mqb/speculation/kinds/dflash/dflash.h"

namespace model::muse {

using mqb::blocks::Control;

static char* at(void* p, uint32_t row, size_t bytes) { return static_cast<char*>(p) + size_t(row) * bytes; }

Prompt::Prompt(const Dims& s, Device& dev, Weights& w, const Head& head, void* pages, const Media& media)
    : s_(s), dev_(dev), w_(w), head_(head), pages_(pages), media_(media) {
  const uint32_t cards = s_.at.cards;
  const std::string packs = kernels::cards::pf_tp_i8_variant(s_.d.hidden);
  // the cards' sums cross as int8 rows where the settings say so: bf16 rows in their place round differently
  const bool sums_int8 = tp_sums_int8(cards, s_.int8_pass);
  if (sums_int8)
    Device::require(packs, Fiber::sums_flag() == 1 ? "B70_TP_I8_SUMS=1" : "muse's int8 sums between the cards (sums_l0_int8)");
  named_ = {s_.d.hidden, s_.d.layers, kPrefillChunk, s_.int8_pass, sums_int8};
  sums_ = mqb::fiber::UbersMeerSums({.cards = cards, .width = s_.d.hidden, .rows = kPrefillChunk,
                                  .form = sums_int8 ? Fiber::Form::Int8 : Fiber::Form::Bf16});

  const size_t C = kPrefillChunk, H = s_.d.hidden;
  const auto make = [&](size_t bytes) { return dev_.make(&FamilyCard::Memory::scratch, bytes); };
  const auto zeroed = [&](size_t bytes) {   // a product reads whole tiles, past the chunk's rows too
    auto m = make(bytes);
    dev_.now.fill(m->ptr(), 0u, m->size());
    return m;
  };
  taps_ = {dev_.ctx, taps_of(s_)};
  dev_.held.scratch += taps_.bytes();
  lanes_.resize(prefill_lanes(cards));
  for (Lane& ln : lanes_) {
    ln.ctrl = make(s_.requests * sizeof(Control));
    ln.ids = make(C * 4);
    ln.h = make(C * H * 2);
    ln.xq = zeroed(C * s_.inter() * 2);
    ln.part = make(C * 2 * s_.inter() * 2);
    ln.q = make(C * s_.q_n() * 2);
    ln.g = make(C * s_.q_n() * 2);
    ln.attn = make(C * s_.q_n() * 2);
    if (s_.int8_pass) {
      ln.xq_i8 = zeroed(C * s_.inter());
      ln.xs = zeroed(C * 4);
      ln.xsum = zeroed(C * (s_.inter() / 256) * 4);
    }
    if (cards > 1) ln.peer = make(2 * size_t(cards - 1) * C * H * 2);
    if (sums_int8) ln.wire = make(sums_.bytes());
  }
  wide_k_ = make(size_t(s_.max_len) * s_.kv_n() * 2);
  wide_v_ = make(size_t(s_.max_len) * s_.kv_n() * 2);
  if (!s_.int8_pass) unpacked_ = make(max_linear_kn(s_.d, cards) * 2);
  last_rows_ = make(size_t(s_.requests) * H * 2);
  head_ctrl_host_ = dev_.host(s_.requests * sizeof(Control));
  make_tables();
}

void Prompt::make_tables() {
  const auto table = [&](std::unique_ptr<l0::Mem>& m, size_t bytes, const char* entry) {
    m = dev_.make(&FamilyCard::Memory::scratch, bytes);
    l0::Kernel& k = dev_.kernel("residual_step_fp32_M4096_W2048_R8192" + s_.shared(), entry);
    k.group_size(256);
    k.arg_ptr(0, m->ptr());
    dev_.now.launch(k, 256);
  };
  table(silu_, 65536 * 4, "residual_step_fp32_silu_table");
  table(sigmoid_, 65536 * 2, "residual_step_fp32_sigmoid_table");
}

// A request's state at a snapshot point is the window of the rings before it, which hold 8,192 rows: the rows behind
// the point leave it as it is. A drafter's ring is the state behind the chunk but for the last kSnapRows rows.
mqb::prefill::Room Prompt::room_of(const Dims& s) {
  return {.rows = kPrefillChunk, .requests = s.requests, .image = true, .image_tail = kSnapRows};
}

mqb::speculation::TappedPrompts::Facts Prompt::taps_of(const Dims& s) {
  if (!s.taps) return {};
  const auto pass = s.int8_pass ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0;
  return {.rows = tap_rows_of(s), .window = kDflashRing,
          .cut = mqb::prefill::cut_of(kMuse15, s.at.cards, pass, s.deterministic), .room = room_of(s)};
}

void* Prompt::buffer(uint32_t lane, uint32_t buffer) const {
  using namespace model::muse::cross;
  const Lane& ln = lanes_.at(lane);
  const auto ptr = [](const std::unique_ptr<l0::Mem>& m) { return m ? m->ptr() : nullptr; };
  switch (buffer) {
    case kPart: return ptr(ln.part);
    case kWire: return ptr(ln.wire);
    case kPeer: return ptr(ln.peer);
    case kXq: return ptr(ln.xq);
    case kXqI8: return ptr(ln.xq_i8);
    case kXs: return ptr(ln.xs);
    case kXsum: return ptr(ln.xsum);
    default: return ptr(ln.h);
  }
}

// --- the call's host half ------------------------------------------------------------------------------------------

void Prompt::begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) {
  chunks_.assign(plan.chunks.size(), {});
  walk0_.clear();
  for (const mqb::prefill::Walk& w : plan.walks) walk0_.push_back(w.chunk0);
  taps_.begin(plan);
  const std::vector<uint32_t> base = mqb::prefill::starts(plan);

  std::vector<std::vector<uint32_t>> points(runs.size());   // ... and the points a save may read the rings at
  for (size_t k = 0; k < runs.size(); ++k)
    if (base[k] != 0) points[k].push_back(base[k]);

  uint32_t ids = 0, ctrls = 0;
  image_bytes_ = 0;
  for (size_t c = 0; c < plan.chunks.size(); ++c) {
    Chunk& ch = chunks_[c];
    ch.ids = ids;
    ch.ctrl = ctrls;
    uint32_t run = UINT32_MAX;
    for (const mqb::prefill::Part& p : plan.chunks[c].parts) {
      if (p.run == run) {   // the same request's rows go on behind a snapshot point
        ch.runs.back().rows += p.rows;
      } else {
        ch.runs.push_back({p.request, p.pos, p.rows, p.row0, p.cut_end - p.cut_from > split_rows(s_.at.cards)});
        run = p.run;
      }
      if (const uint32_t at = taps_.row(p); at != taps_.kNone) ch.taps.push_back({p.row0 + p.tap0, p.rows - p.tap0, at});
      const auto meets = [&](uint32_t at) {   // the window [at - kRingKeep, at), a round of the ring later
        return p.pos < at + kRing && p.pos + p.rows > at + kRing - kRingKeep;
      };
      if (std::ranges::any_of(points[p.run], meets)) {
        const auto [first, end] = ch.over;
        ch.over = first == end ? std::pair{p.request, p.request + 1}
                               : std::pair{std::min(first, p.request), std::max(end, p.request + 1)};
      }
      if (p.snap) points[p.run].push_back(p.pos + p.rows);
      if (p.last) ch.last.push_back({p.request, p.row0 + p.rows - 1});
    }
    ids += plan.chunks[c].rows;
    ctrls += uint32_t(ch.runs.size());
    size_t bytes = 0;
    for (const Run& r : ch.runs) {
      mqb::media_tower::rows_in(media_[r.request].get(), r.pos, r.rows, s_.d.hidden,
                          [&](uint32_t first, uint32_t, std::span<const uint16_t> values) {
                            ch.images.push_back({r.row0 + first, values});
                            bytes += values.size_bytes();
                          });
    }
    image_bytes_ = std::max(image_bytes_, bytes);
  }

  auto* const to = ids_host_.take<uint32_t>(dev_.ctx, ids);
  auto* const words = ctrl_host_.take<Control>(dev_.ctx, ctrls);
  if (image_bytes_) images_host_.take<uint8_t>(dev_.ctx, 2 * lanes_.size() * image_bytes_);
  for (size_t c = 0; c < chunks_.size(); ++c) {
    mqb::prefill::chunk_ids(plan.chunks[c], runs, base, to + chunks_[c].ids);
    for (size_t i = 0; i < chunks_[c].runs.size(); ++i) {
      Control ctrl{};
      ctrl.pos = chunks_[c].runs[i].pos;
      ctrl.n_active = chunks_[c].runs[i].rows;
      words[chunks_[c].ctrl + i] = ctrl;
    }
  }
}

// The drafter's launches run behind the chunk's last, which leaves its products free.
Prompt::Staged Prompt::staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const {
  const Lane& ln = lanes_.at(lane_of(chunk));
  return taps_.staged(chunk, part, ln.part->ptr(), ln.part->size());
}

// The first ring's rows of those requests: a save reads every ring of its request, and the copier has a save's reads
// done all together (mqb::mnemosyne::MQBCopier), so the wait for one ring's is the wait for all.
Prompt::Image Prompt::image(const mqb::prefill::Chunk& chunk) const {
  const auto [first, end] = staged_chunk(chunk).over;
  if (first == end) return {};
  const size_t bytes = size_t(kRing) * s_.ring_row();
  for (uint32_t l = 0; l < s_.d.layers; ++l)
    if (s_.d.is_sliding(l)) return {w_.ring_of(s_, l, false, first), (end - first) * bytes};
  return {};
}

// --- a unit's launches ---------------------------------------------------------------------------------------------

struct Prompt::Unit {
  Prompt& p;
  const Dims& s;
  Device& dev;
  Weights& w;
  Lane& ln;
  void* staging;              // the lane's, of the rows a drafter reads
  uint32_t u;                 // the chunk's unit
  const Chunk& ch;
  const Fiber& split;
  At& cross;
  Launch launch;
  uint32_t C, H;              // the chunk's rows, the hidden width
  bool int8, direct;          // int8 activations; the products straight from the packed weights over every row
  std::string prep, prep_pages, prep_i8;
  // This card's rows of the chunk (a whole chunk's: every row), and each other card's of a split one: a card's rows
  // are a block of their own in the int8 activations, so a launch takes one card's rows.
  Rows own;
  std::vector<Rows> others;
  std::vector<Rows> tapped_rows;

  Unit(Prompt& p, const Chunk& ch, const Fiber& split, uint32_t lane, uint32_t u, At& cross)
      : p(p), s(p.s_), dev(p.dev_), w(p.w_), ln(p.lanes_.at(lane)), staging(p.taps_.memory(lane)), u(u), ch(ch), split(split), cross(cross),
        launch{*p.list_}, C(split.rows()), H(s.d.hidden), int8(s.int8_pass),
        direct(!int8 && C <= direct_rows(s.at.cards)), prep("residual_step_fp32_M4096_W2048_R8192" + s.shared()),
        prep_pages(kernels::kv_paged("residual_step_fp32_M4096_W0" + s.shared())), prep_i8("residual_step_fp32_M4096_I8" + s.shared()),
        own(split.own(s.at.rank)) {
    for (uint32_t c = 0; split.split() && c < split.cards(); ++c)
      if (c != s.at.rank) others.push_back(split.own(c));
    for (const Tap& t : ch.taps) tapped_rows.push_back({t.row0, t.rows});
  }

  const std::string& prep_out(bool out_i8) const { return out_i8 ? prep_i8 : prep; }
  // The int8 activation of the rows `r`, K values a row, as a kernel's last four arguments: the rows, their scales,
  // their group sums and the sums' pitch (those rows in whole 128-row tiles).
  void act_i8(mqb::blocks::ArgList& a, Rows r, uint32_t K) const {
    a.ptr(at(ln.xq_i8->ptr(), r.first, K))
        .ptr(at(ln.xs->ptr(), r.first, 4))
        .ptr(at(ln.xsum->ptr(), r.first, size_t(K / 256) * 4))
        .num((r.count + 127) / 128 * 128);
  }
  // A launch a row that leaves the activation of the rows `r`: `a`, then where that goes.
  void act(const std::string& binary, const char* entry, mqb::blocks::ArgList a, Rows r, uint32_t K, bool out_i8) {
    if (out_i8) act_i8(a, r, K);
    else a.ptr(at(ln.xq->ptr(), r.first, size_t(K) * 2));
    mqb::blocks::run_list(dev, launch, {binary, entry, 512, 1, r.count}, a.all());
  }
  // f(rows) for each card's rows of the chunk, this card's last.
  template <class F>
  void each_card(F&& f) {
    for (const Rows r : others) f(r);
    f(own);
  }

  // The bf16 weights of `l` for this chunk: its copy, unpacked at its first use, or unpacked here again.
  void* unpacked(const Slot& l, WeightCopy& c) {
    void* const copy = c.place();
    void* const to = copy ? copy : p.unpacked_->ptr();
    if (copy && c.ready) return to;
    mqb::blocks::PromptPacked4{.w = packed4(l), .build = {prep, "residual_step_fp32_dequant", 256}}.unpack(dev, launch, to);
    c.ready = copy != nullptr;
    return to;
  }

  // A product over the rows `first`, then `between`, then over `second`: each launch reads and writes its rows alone,
  // in whole tiles of its own.
  template <class F>
  void linear(const Slot& l, WeightCopy& copy, std::span<const Rows> first, std::span<const Rows> second, F&& between) {
    if (direct) {
      const uint32_t M = (C + 63) / 64 * 64;
      // calls of 256 rows, the size read beside running answers, may have a binary of their own
      const std::string bin = "linear_prompt_int4_offset_A8_B1_S4";
      mqb::blocks::PromptPacked4{.w = packed4(l),
                                 .build = {M == 256 ? kernels::variant_for("rows256", bin) : bin, "linear_prompt_int4_offset", 64},
                                 .rows_a_group = 64, .columns = 64}
          .record(dev, launch, C, ln.xq->ptr(), ln.part->ptr());
      between();
      return;
    }
    void* const weights = int8 ? nullptr : unpacked(l, copy);
    const auto rows = [&](Rows r) {
      void* const out = at(ln.part->ptr(), r.first, size_t(l.N) * 2);
      if (int8) {
        mqb::blocks::PromptPacked4{.w = packed4(l), .build = {"linear_prompt_int8_int4_offset_RG8", "linear_prompt_int8_int4_offset", 512},
                                   .rows_a_group = 128, .columns = 256}
            .record_int8(dev, launch, r.count, at(ln.xq_i8->ptr(), r.first, l.K), at(ln.xs->ptr(), r.first, 4),
                         at(ln.xsum->ptr(), r.first, size_t(l.K / 256) * 4), out);
        return;
      }
      const mqb::blocks::DenseProduct product{.K = l.K, .out = mqb::blocks::Sums::Bf16, .order = mqb::blocks::DenseProduct::Order::RowGroups};
      product.record(dev, launch, r.count, kPrefillChunk - r.first, at(ln.xq->ptr(), r.first, size_t(l.K) * 2),
                     weights, l.N, out, l.N);
    };
    for (const Rows r : first) rows(r);
    between();
    for (const Rows r : second) rows(r);
  }

  // --- what crosses ---
  bool taps_layer(uint32_t l) const { return !tapped_rows.empty() && std::ranges::count(kTaps, l) > 0; }
  // This card's rows of the post-add's output are written, and of the residual where a drafter reads layer `l`: they
  // go to the other cards, and the launches behind arrived() read every card's.
  void send_own(uint32_t l) {
    cross.send(p.named_.finished(u, split));
    if (taps_layer(l)) cross.send(p.named_.taps(u, split, tapped_rows));
  }
  void arrived(uint32_t l) {
    cross.arrive(p.named_.finished(u, split));
    if (taps_layer(l)) cross.arrive(p.named_.taps(u, split, tapped_rows));
  }
  void tap(uint32_t l) {
    if (!taps_layer(l)) return;
    const auto slot = uint32_t(std::ranges::find(kTaps, l) - kTaps.begin());
    for (const Tap& t : ch.taps)
      tap_rows(dev, launch, s, at(ln.h->ptr(), t.row0, size_t(H) * 2), staging, slot, t.at, t.rows);
  }

  // The rows `r` of the unit's partials in the form they cross in.
  void pack(Rows r) { p.sums_.pack(dev, launch, ln.part->ptr(), ln.wire ? ln.wire->ptr() : ln.part->ptr(), r); }
  // The unit's last product, whose partials cross: the rows the other cards add first, the rest of this card's while
  // they cross. This card's packed part is an operand of its own sum.
  void last_linear(const Slot& l, WeightCopy& copy) {
    const std::span<const Rows> mine{&own, 1};
    const std::span<const Rows> there = split.split() ? std::span<const Rows>(others) : mine;
    const std::span<const Rows> here = split.split() ? mine : std::span<const Rows>();
    linear(l, copy, there, here, [&] {
      for (const Rows r : there) pack(r);
      cross.send(p.named_.sums(u, split));
    });
    for (const Rows r : here) pack(r);
  }

  // The cards' partials of the unit before summed, the post norm, the residual add, the next norm and its activation:
  // over this card's rows (a whole chunk's: every row).
  void post_add(const void* post_w, const void* next_w, bool out_i8) {
    cross.arrive(p.named_.sums(u - 1, split));
    void* const h = at(ln.h->ptr(), own.first, size_t(H) * 2);
    void* const mine = at(ln.part->ptr(), own.first, size_t(H) * 2);
    // `a`: the cards' parts; then the two norms' weights around the residual rows
    const auto norms = [&](const char* entry, mqb::blocks::ArgList a) {
      act(prep_out(out_i8), entry, a.ptr(post_w).ptr(h).ptr(next_w), own, H, out_i8);
    };
    const auto one_operand = [&](const void* sum) {
      norms("residual_step_fp32_post_add_quant", mqb::blocks::ArgList{}.ptr(sum).num(1));
    };
    if (s.at.cards == 1) return one_operand(mine);
    // the other card's rows, in the landing of the unit before's parity; the cards' parts in rank order
    void* const landed = at(ln.peer->ptr(), ((u - 1u) & 1u) * kPrefillChunk, size_t(H) * 2);
    if (!p.sums_.int8()) {
      void* const theirs = at(landed, own.first, size_t(H) * 2);
      return norms("residual_step_fp32_post_add_quant_tp",
                   mqb::blocks::ArgList{}.ptr(s.at.rank == 0 ? mine : theirs).ptr(s.at.rank == 0 ? theirs : mine));
    }
    const std::array<void*, 2> parts{s.at.rank == 0 ? ln.wire->ptr() : landed, s.at.rank == 0 ? landed : ln.wire->ptr()};
    if (dev.has(prep_out(out_i8), "muse_post_add_q_tp_i8")) {   // the sum and the post-add in one kernel
      mqb::blocks::ArgList a;
      for (void* const part : parts) a.ptr(p.sums_.values(part, own.first)).ptr(p.sums_.scales(part, own.first));
      return norms("muse_post_add_q_tp_i8", a);
    }
    p.sums_.add(dev, launch, parts, ln.part->ptr(), own);   // into the unit's own bf16 rows, which went out packed
    one_operand(mine);
  }

  // --- the layers ---
  void embed() {
    launch.list.copy(ln.ids->ptr(), p.ids_host_.as<uint32_t>() + ch.ids, size_t(C) * 4);
    launch.list.copy(ln.ctrl->ptr(), p.ctrl_host_.as<Control>() + ch.ctrl, ch.runs.size() * sizeof(Control));
    embed_rows(dev, launch, w, prep, ln.ids->ptr(), ln.h->ptr(), C);
  }
  // The image rows over the embedding's, from the chunk's slot of the host's staging.
  void images(uint32_t slot) {
    if (ch.images.empty()) return;
    auto* to = p.images_host_.as<uint8_t>() + slot * p.image_bytes_;
    for (const Picture& img : ch.images) {
      std::memcpy(to, img.rows.data(), img.rows.size_bytes());
      launch.list.copy(at(ln.h->ptr(), img.row, size_t(H) * 2), to, img.rows.size_bytes());
      to += img.rows.size_bytes();
    }
  }
  void first_norm() {   // every card makes every row, each card's rows as a block
    each_card([&](Rows r) {
      act(prep_out(int8), "residual_step_fp32_norm_quant",
          mqb::blocks::ArgList{}.ptr(at(ln.h->ptr(), r.first, size_t(H) * 2)).ptr(w.norm(s.d, 0, 0)), r, H, int8);
    });
  }

  // Layer l's attention over q|k|v|g's partials, each request's rows with its own positions and caches, then the
  // gate and o_proj.
  void attention(uint32_t l) {
    for (size_t i = 0; i < ch.runs.size(); ++i) store_rows(l, ch.runs[i], ln.ctrl->as<Control>() + i);
    for (const Run& r : ch.runs) read_rows(l, r);
    each_card([&](Rows r) {
      act(prep_out(int8), "residual_step_fp32_gate_quant_tab",
          mqb::blocks::ArgList{}.ptr(row_q(ln.attn->ptr(), r.first)).ptr(row_q(ln.g->ptr(), r.first)).ptr(p.sigmoid_->ptr()),
          r, s.q_n(), int8);
    });
    last_linear(w.layers[l].o, w.layers[l].copies[1]);
  }
  void* row_q(void* m, uint32_t row) const { return at(m, row, size_t(s.q_n()) * 2); }
  void* request_pages(uint32_t request) const {
    return static_cast<uint32_t*>(p.pages_) + size_t(request) * s.table_pages();
  }
  // The rows' rotary positions, their K and V into the ring or the pool, their queries and gates.
  void store_rows(uint32_t l, const Run& r, const void* ctrl) {
    const Layer& ly = w.layers[l];
    const bool ring = s.d.is_sliding(l), by_four = int8 && ring;
    mqb::blocks::AttentionWriter write = writer(s, by_four ? prep_i8 : ring ? prep : prep_pages);
    if (by_four) write.entry = "residual_step_fp32_prep_window", write.slices = 0, write.groups = (write.groups + 3u) / 4u;
    const mqb::blocks::CacheRows cache{ring ? w.ring_of(s, l, false, r.request) : ly.k->ptr(),
                                       ring ? w.ring_of(s, l, true, r.request) : ly.v->ptr()};
    mqb::blocks::ArgList more;
    if (!ring) more.ptr(request_pages(r.request));
    write.record(dev, launch, ctrl, at(ln.part->ptr(), r.row0, size_t(s.qkvg_n()) * 2), nullptr,
                 ring ? w.rope.ptr() : ly.kv_so->ptr(), row_q(ln.q->ptr(), r.row0), row_q(ln.g->ptr(), r.row0), cache,
                 nullptr, more.all(), r.rows);
  }
  // The rows' attention over the request's keys.
  void read_rows(uint32_t l, const Run& r) {
    const Layer& ly = w.layers[l];
    const std::string flash = "attention_prompt_fp32" + s.heads();
    if (s.d.is_sliding(l))
      return flash_rows(flash + "_W2048_R8192", w.ring_of(s, l, false, r.request), w.ring_of(s, l, true, r.request), r,
                        r.rows);
    const uint32_t depth = r.pos + r.rows, kv = s.kv_heads();
    void* const keys = p.wide_k_->ptr();
    void* const values = p.wide_v_->ptr();
    // the request's packed K and V [0, depth) of the layer as bf16 rows
    mqb::blocks::run(dev, launch, {prep_pages, "residual_step_fp32_kv_widen", 256, (depth + 15) / 16, kv}, ly.k->ptr(), ly.v->ptr(),
                     ly.kv_so->ptr(), keys, values, depth, request_pages(r.request));
    // l0-int8's short chunks deep in the cache read the keys in spans side by side, their partials in the products'
    // dead scratch. The spans follow the chunk's length and depth, so its rows round as no other chunk's do: `l0`, a
    // part of a wider cut, and l0-int8 under --deterministic take the one walk, whose rows are a function of their
    // position alone, and a prefix cache hit's tail is then a cold run's bit for bit.
    if (!int8 || s.deterministic || r.one_walk || r.rows > split_rows(s.at.cards) || depth < 4096u)
      return flash_rows(flash + "_F", keys, values, r, 512u / kv);   // 256 work-groups a launch: one wave of the card
    const uint32_t want = std::clamp((512u / kv) / std::max(r.rows, 1u), 2u, 16u);
    const uint32_t span = ((depth + want - 1u) / want + 63u) / 64u * 64u, spans = (depth + span - 1u) / span;
    void* const parts = ln.part->ptr();
    void* const weights =
        static_cast<char*>(parts) + ((size_t(spans) * r.rows * s.q_n() * 4 + 255u) & ~size_t(255u));
    mqb::blocks::run(dev, launch, {flash + "_F_SPLIT", "attention_prompt_fp32", 64, (r.rows + 1) / 2, kv, spans},
                     row_q(ln.q->ptr(), r.row0), keys, values, parts, weights, r.pos, r.rows, span);
    mqb::blocks::run(dev, launch, {flash + "_F_SPLIT", "attention_prompt_fp32_merge", s.d.head_dim, s.q_heads(), r.rows}, parts,
                     weights, row_q(ln.attn->ptr(), r.row0), r.pos, r.rows, spans, span);
  }
  void flash_rows(const std::string& bin, void* keys, void* values, const Run& r, uint32_t rows_a_launch) {
    const mqb::blocks::PromptFlash flash{{s.q_heads(), s.kv_heads()}};
    const mqb::blocks::FlashWalk walk{.binary = bin, .rows_a_group = 2, .entry = "attention_prompt_fp32", .lanes = 64,
                                      .by_rows = true};
    for (uint32_t r0 = 0; r0 < r.rows; r0 += rows_a_launch)
      flash.walk(dev, launch, walk, row_q(ln.q->ptr(), r.row0 + r0), nullptr, {keys, values}, nullptr,
                 row_q(ln.attn->ptr(), r.row0 + r0), r.pos + r0, std::min(rows_a_launch, r.rows - r0), 0);
  }

  void swiglu() {
    each_card([&](Rows r) {
      act(prep_out(int8), "residual_step_fp32_swiglu_quant_tab",
          mqb::blocks::ArgList{}.ptr(at(ln.part->ptr(), r.first, size_t(2) * s.inter() * 2)).ptr(p.silu_->ptr()), r,
          s.inter(), int8);
    });
  }

  void record(uint32_t image_slot) {
    const std::span<const Rows> mine{&own, 1};
    const uint32_t layers = s.d.layers;
    if (u == 0) {
      launch.list.layer(l0::Launches::kNone);
      embed();
      images(image_slot);
      launch.list.layer(0);
      first_norm();
      linear(w.layers[0].qkvg, w.layers[0].copies[0], mine, others, [] {});
      attention(0);
    } else if (u == 2 * layers) {
      launch.list.layer(layers - 1);
      post_add(w.norm(s.d, layers - 1, 3), w.final_norm.ptr(), false);
      send_own(layers - 1);
      arrived(layers - 1);   // a head's row and a drafter's taps are read on every card
      tap(layers - 1);
      for (const LastRow& r : ch.last)   // kept past the lane's next chunk
        launch.list.copy(at(p.last_rows_->ptr(), r.request, size_t(H) * 2), at(ln.xq->ptr(), r.row, size_t(H) * 2),
                         size_t(H) * 2);
    } else if (u & 1u) {
      const uint32_t l = (u - 1) / 2;
      launch.list.layer(l);
      post_add(w.norm(s.d, l, 1), w.norm(s.d, l, 2), int8);
      cross.send(p.named_.finished(u, split));
      linear(w.layers[l].gate_up, w.layers[l].copies[2], mine, others, [&] { cross.arrive(p.named_.finished(u, split)); });
      swiglu();
      last_linear(w.layers[l].down, w.layers[l].copies[3]);
    } else {
      const uint32_t before = u / 2 - 1;
      launch.list.layer(before);
      post_add(w.norm(s.d, before, 3), w.norm(s.d, before + 1, 0), int8);
      send_own(before);
      launch.list.layer(before + 1);
      // q|k|v|g reads the post-add's output: this card's rows while the other cards' cross
      linear(w.layers[before + 1].qkvg, w.layers[before + 1].copies[0], mine, others, [&] {
        arrived(before);
        tap(before);
      });
      attention(before + 1);
    }
  }
};

std::vector<mqb::prefill::Unit> Prompt::units(const mqb::prefill::Chunk& chunk) const {
  if (s_.at.cards == 1) return {mqb::prefill::Unit{}};
  return unit_facts({.pos = chunk.parts.front().pos, .rows = chunk.rows, .hidden = s_.d.hidden, .layers = s_.d.layers,
                     .q = s_.q_n(), .qkvg = s_.qkvg_n(), .inter = s_.inter(), .window = s_.d.window,
                     .sum_bytes = sums_.int8() ? 1u : 2u});
}

bool Prompt::unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) {
  const Chunk& ch = staged_chunk(chunk);
  const auto record = [&](uint32_t u) {
    Unit(*this, ch, chunk.split, lane_of(chunk), u, at).record(image_slot(chunk));
  };
  if (s_.at.cards > 1) {
    record(unit);
    return unit + 1 < named_.units();
  }
  for (uint32_t u = 0; u < named_.units(); ++u) record(u);
  return false;
}

void Prompt::head(uint32_t request) {
  Control& c = head_ctrl_host_->as<Control>()[request];
  c = {};
  c.n_active = 1;
  const Launch launch{*list_};
  list_->layer(l0::Launches::kNone);
  list_->copy(head_.ctrl, &c, sizeof(Control));
  product(dev_, launch, s_, w_.head, at(last_rows_->ptr(), request, size_t(s_.d.hidden) * 2), head_.part, 1,
          head_.wide_lists);
  head_rows(dev_, launch, s_, head_.part, head_.logits, head_.argmax_part, head_.ctrl, 1);
  list_->copy(head_.ctrl_host, head_.ctrl, sizeof(Control));
}

}  // namespace model::muse
