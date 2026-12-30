// The launches of Muse Glimmer 1.5's decode lists, for card r of N and any requests:
//
//   residual_step_fp32_embed (each row's id) -> residual_step_fp32_norm_quant
//   each layer: q|k|v|g product -> residual_step_fp32_prep (rotary positions, the K and V rows into the ring or the pool)
//               -> attention_step_fp32 decode + reduce with the gate -> o_proj product -> post-add and next norm
//               -> gate|up product -> SwiGLU -> down product -> post-add and next norm (-> the drafter's tap)
//   lm_head product -> soft cap -> argmax
//
// Among several cards the post-adds begin with the cards' partial sums added, through the landing the seat names.
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "l0/launches.h"
#include "model/muse15/card.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/blocks/embedding.h"
#include "mqb/blocks/linear.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/speculation/kinds/dflash/dflash.h"

namespace model::muse {

namespace tp = mqb::fiber::tp;
using mqb::blocks::Control;

namespace {
// What a tree list's kernels add to the name of the chain list's.
constexpr const char* kTreeForm = "_TREE";

struct Names {
  std::string prep_ring, prep_pages, attn_ring, attn_pages;
};
Names names(const Dims& s, uint32_t rows) {
  const std::string m = std::to_string(rows);
  return {"residual_step_fp32_M" + m + "_W2048_R8192" + s.shared(), kernels::kv_paged("residual_step_fp32_M" + m + "_W0" + s.shared()),
          "attention_step_fp32_M" + m + "_T34" + s.heads() + "_W2048_R8192",
          kernels::kv_paged("attention_step_fp32_M" + m + "_T" + std::to_string(kFullTgt) + s.heads() + "_F")};
}
}  // namespace

Built built(const Dims& s) {
  const auto trees = [&](uint32_t rows) {
    const Names n = names(s, rows);
    return s.trees && mqb::blocks::RowMover::built() &&
           std::ranges::all_of(std::array{n.prep_ring, n.prep_pages, n.attn_ring, n.attn_pages},
                               [](const std::string& b) { return Device::built(b + kTreeForm); });
  };
  return {.rows32 = kernels::linear::packed4_rows() == 32, .tree8 = trees(8), .tree16 = trees(16)};
}

// The split of the inputs: 3 slices on q|k|v|g and on a card of two's down (9,984 inputs: 78 pairs, 26 a slice), 4 on
// the others. Lists of 32 rows take that down at 4, 77 us a launch against 104, and 16 rows and fewer run level at
// either; a row's bits must not depend on its list, so a copy with such lists takes 4 at every row count.
void product(Device& dev, const Launch& launch, const Dims& s, const Slot& w, const void* x, void* part,
             uint32_t rows, bool wide_lists) {
  const bool three = (w.K == 6656 && w.N == 8704) || (w.K == 9984 && w.N == 6656 && !wide_lists);
  mqb::blocks::StepLinear{.w = packed4(w), .three = three, .pairs = s.at.cards == 1 || w.N == s.d.hidden}
      .record(dev, launch, rows, x, part);
}

void embed_rows(Device& dev, const Launch& launch, const Weights& w, const std::string& binary, const void* ids, void* h,
                uint32_t rows) {
  mqb::blocks::Embedding::packed4(dev, launch, {binary, "residual_step_fp32_embed", 512}, ids, w.emb.ptr(), w.emb.scales(),
                                  w.emb.offsets(), h, rows);
}

mqb::blocks::AttentionWriter writer(const Dims& s, std::string binary) {
  return {.binary = std::move(binary), .groups = 2 * s.q_heads() + 2 * s.kv_heads(), .lanes = 128,
          .entry = "residual_step_fp32_prep", .normed = false, .slices = 1, .gate_last = true};
}

void head_rows(Device& dev, const Launch& launch, const Dims& s, const void* part, void* logits, void* argmax_part,
               void* ctrl, uint32_t rows) {
  mqb::blocks::run(dev, launch, {names(s, rows).prep_ring, "residual_step_fp32_head", 256, (s.vocab() + 255) / 256, rows}, part, 1u,
                   logits);
  // a share of the head gives whole-vocabulary ids: its binaries are built with the share's first column
  const bool share = s.at.cards > 1, wide = rows > 8;
  const std::string first = std::to_string(s.at.rank * s.vocab());
  const std::string one = share ? (wide ? "cards_step_argmax_N101024_W16_B" : "cards_step_argmax_N101024_B") + first : "head_argmax_stage1_V202048_M1";
  const std::string two = share ? one : wide ? "head_argmax_stage2_V202048_W16" : "head_argmax_stage2_V202048";
  const mqb::blocks::BestId best{.first = one, .second = two, .columns = s.vocab(), .share = share};
  best.parts(dev, launch, logits, argmax_part, rows);
  best.pick(dev, launch, ctrl, argmax_part);
}

// A list of 32 rows: the linears take all of them, every other launch 16 at a time, each half with its own Control and
// its own landing.
void Card::record_rows(const ListRow& list, bool shared, const Launch& launch) {
  const uint32_t rows = list.rows, M = std::min(rows, kHalf), halves = rows / M;
  const bool tree = list.role == ListRole::Tree, wide_lists = most_rows(table_) > kHalf, several = s_.at.cards > 1;
  const Muse15Desc& d = s_.d;
  const size_t H = d.hidden;
  const Names n = names(s_, M);
  const std::string form = tree ? kTreeForm : "";
  const auto half_of = [&](uint32_t h) {
    Scratch b = b_;
    const auto on = [&](void*& p, size_t row_bytes) { p = static_cast<char*>(p) + size_t(h) * M * row_bytes; };
    on(b.h, H * 2);
    on(b.qv, size_t(s_.q_n()) * 2);
    on(b.g, size_t(s_.q_n()) * 2);
    on(b.attn_out, size_t(s_.q_n()) * 2);
    on(b.logits, size_t(s_.vocab()) * 4);
    on(b.argmax_part, size_t(s_.argmax_groups()) * 2 * 4);
    on(b.sw_amax, size_t(s_.inter() / 256) * 4);
    on(b.post_a, H * 2);
    for (void** p : {&b.post_ssa, &b.post_ssh, &b.post_mh, &b.post_mn}) on(*p, H / 256 * 4);
    return b;
  };
  // `launches` for each half: its buffers, its Control and its number. `part` holds the rows of a linear of part_n
  // outputs, `xq` those of one of xq_k inputs. beside: a half's launch waits for none of the other's.
  const auto each = [&](uint32_t part_n, uint32_t xq_k, auto&& launches) {
    for (uint32_t h = 0; h < halves; ++h) {
      Scratch b = half_of(h);
      b.part = static_cast<char*>(b_.part) + size_t(h) * M * part_n * 4;
      b.xq = static_cast<char*>(b_.xq) + size_t(h) * M * xq_k * 2;
      launches(b, ctrl_->as<Control>() + h, h);
    }
  };
  const auto beside = [&](uint32_t part_n, uint32_t xq_k, auto&& launches) {
    launch.list.group([&] { each(part_n, xq_k, launches); });
  };
  const auto linear = [&](const Slot& w) { product(dev_, launch, s_, w, b_.xq, b_.part, rows, wide_lists); };
  const auto table = [&](uint32_t h) { return tree_->as<mqb::draft_tree::TreeRow>() + size_t(h) * M; };

  // The post-add and the next norm: one launch, a work-group a row, where the build holds it, else its three phases
  // over the row's 256-column groups; the same words. Among several cards the first phase adds the cards' parts.
  const uint32_t groups = d.hidden / 256;
  const std::string row_bin = "residual_step_fp32_post_row_M" + std::to_string(M) + s_.shared();
  const bool by_row = Device::built(row_bin);
  const auto post_add_half = [&](const Scratch& b, uint32_t half, const void* post_w, const void* next_w) {
    const auto mail = [&](void* p, size_t bytes) { return static_cast<char*>(p) + half * bytes; };
    mqb::blocks::ArgList landing;   // among several cards, behind the partials
    if (several)
      landing.ptr(mail(land_.out[0], tp_mail_bytes(d.hidden)))
          .ptr(mail(land_.in[0], tp_mail_bytes(d.hidden)))
          .ptr(mail(land_.send_ctr, tp_ctr_bytes(d.hidden)))
          .ptr(land_.state)
          .num(tp::spin_rounds(tp::Wait::Word, land_.limit))
          .num(s_.at.rank);
    mqb::blocks::ArgList a;
    a.ptr(b.part);
    if (by_row) {
      a.more(landing.all()).ptr(post_w).ptr(b.h).ptr(next_w).ptr(b.xq);
      return mqb::blocks::run_list(dev_, launch, {row_bin, several ? "residual_step_fp32_post_row_tp" : "residual_step_fp32_post_row", 832, 1, M},
                                   a.all());
    }
    a.num(1).more(landing.all()).ptr(b.post_a).ptr(b.post_ssa);
    mqb::blocks::run_list(
        dev_, launch, {n.prep_ring, several ? "residual_step_fp32_post_a_tp" : "residual_step_fp32_post_a", several ? 128u : 256u, groups, M}, a.all());
    mqb::blocks::run(dev_, launch, {n.prep_ring, "residual_step_fp32_post_h", 256, groups, M}, b.post_a, b.post_ssa, groups, post_w, b.h,
                     next_w, b.post_ssh, b.post_mh, b.post_mn);
    mqb::blocks::run(dev_, launch, {n.prep_ring, "residual_step_fp32_post_norm_quant", 256, groups, M}, b.h, next_w, b.post_ssh, b.post_mh,
                     b.post_mn, groups, b.xq);
  };
  const auto post_add = [&](const void* post_w, const void* next_w) {
    const auto half = [&](const Scratch& b, Control*, uint32_t h) { post_add_half(b, h, post_w, next_w); };
    if (by_row) beside(d.hidden, d.hidden, half);
    else each(d.hidden, d.hidden, half);
  };

  beside(d.hidden, d.hidden, [&](const Scratch& b, Control* ctrl, uint32_t) {
    embed_rows(dev_, launch, w_, n.prep_ring, M > 8 ? ctrl->wide_cur : ctrl->cur_token, b.h, M);
  });
  beside(d.hidden, d.hidden, [&](const Scratch& b, Control*, uint32_t) {
    mqb::blocks::run(dev_, launch, {n.prep_ring, "residual_step_fp32_norm_quant", 512, 1, M}, b.h, w_.norm(d, 0, 0), b.xq);
  });

  for (uint32_t l = 0; l < d.layers; ++l) {
    launch.list.layer(l);
    const Layer& ly = w_.layers[l];
    const bool ring = d.is_sliding(l);
    linear(ly.qkvg);
    // every row's K and V are written before a row reads them
    beside(s_.qkvg_n(), s_.q_n(), [&](const Scratch& b, Control* ctrl, uint32_t h) {
      mqb::blocks::ArgList more;
      if (!ring) more.ptr(pages_->ptr());
      if (tree) more.ptr(table(h));
      writer(s_, (ring ? n.prep_ring : n.prep_pages) + form)
          .record(dev_, launch, ctrl, b.part, nullptr, ring ? w_.rope.ptr() : ly.kv_so->ptr(), b.qv, b.g,
                  {ly.k->ptr(), ly.v->ptr()}, nullptr, more.all(), M);
    });
    // A half's partials are read before the other half writes them: one after the other.
    each(s_.qkvg_n(), s_.q_n(), [&](const Scratch& b, Control* ctrl, uint32_t h) {
      const bool once = !ring && shared;   // a global layer's keys unpacked once a work-group for all the rows
      const uint32_t blocks = ring ? kSlidingTgt : M <= 2 ? kFullGroups / s_.kv_heads() : kFullTgt;
      const mqb::blocks::StepParts parts{b.attn_acc, b.attn_ms};
      mqb::blocks::ArgList more, rest;
      if (!ring) more.ptr(pages_->ptr());
      if (tree) more.ptr(table(h));
      // a packed cache's scales and offsets lie in one buffer behind the values
      mqb::blocks::StepWalk{{(ring ? n.attn_ring : n.attn_pages) + form, once ? "attention_step_fp32_shared" : "attention_step_fp32",
                             once ? 32u * M : 32u, s_.kv_heads(), blocks, once ? 1u : M},
                            /*scales_behind=*/true}
          .record(dev_, launch, ctrl, b.qv, {ly.k->ptr(), ly.v->ptr(), ring ? nullptr : ly.kv_so->ptr()}, parts,
                  more.all());
      if (ring) {
        rest.ptr(b.g).ptr(b.xq);
        return mqb::blocks::StepFold{{n.attn_ring, "attention_step_fp32_reduce_gate_quant", s_.q_heads() * 32u, 1, M}}.record(
            dev_, launch, ctrl, parts, rest.all());
      }
      rest.ptr(b.g).ptr(b.attn_out).ptr(b.sw_amax);
      mqb::blocks::StepFold{{n.attn_pages, "attention_step_fp32_reduce_gate_h2", 64, 2u * s_.q_heads(), M}}.record(
          dev_, launch, ctrl, parts, rest.all());
      mqb::blocks::run(dev_, launch, {n.prep_ring, "residual_step_fp32_quant_row", 256, s_.q_n() / 256u, M}, b.attn_out, b.sw_amax,
                       2u * s_.q_heads(), s_.q_n(), b.xq);
    });
    linear(ly.o);
    post_add(w_.norm(d, l, 1), w_.norm(d, l, 2));
    linear(ly.gate_up);
    beside(2 * s_.inter(), s_.inter(), [&](const Scratch& b, Control*, uint32_t) {
      mqb::blocks::run(dev_, launch, {n.prep_ring, "residual_step_fp32_swiglu_quant_sg", 1024, 1, M}, b.part, b.xq);
    });
    linear(ly.down);
    post_add(w_.norm(d, l, 3), w_.norm_in(d, l + 1));
    const auto tap = std::ranges::find(kTaps, l);
    if (!s_.taps || tap == kTaps.end()) continue;
    beside(d.hidden, d.hidden, [&](const Scratch& b, Control*, uint32_t h) {
      tap_rows(dev_, launch, s_, b.h, taps_.at(), uint32_t(tap - kTaps.begin()), h * M, M);
    });
  }
  launch.list.layer(l0::Launches::kNone);
  linear(w_.head);
  each(s_.vocab(), d.hidden, [&](const Scratch& b, Control* ctrl, uint32_t) {
    head_rows(dev_, launch, s_, b.part, b.logits, b.argmax_part, ctrl, M);
  });
}

void tap_rows(Device& dev, const Launch& launch, const Dims& s, const void* h, void* taps, uint32_t slot,
              uint32_t row0, uint32_t rows) {
  mqb::blocks::run(dev, launch, {"embedding_int4_offset", "embedding_int4_offset_tap_copy", 256, (s.d.hidden + 255u) / 256u, rows}, h, taps,
                   slot, uint32_t(kTaps.size()), row0);
}

}  // namespace model::muse
