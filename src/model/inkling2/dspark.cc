#include "model/inkling2/dspark.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/head/kernels.h"
#include "kernels/linear/kernels.h"
#include "mqb/loader/forms/int8_rows.h"
#include "mqb/blocks/linear.h"
#include "mqb/speculation/dflash/dflash_sizes.h"
#include "mqb/fiber/tp_protocol.h"

namespace model::inkling2 {
namespace {
const std::string kGlue(kernels::drafter::kDraftRecurrent);
constexpr uint32_t kBlock = kRows, kDraftRing = 2048, kDraftPartitions = 128;
constexpr size_t kRank = D::markov_rank;

// The scratch of its lists, one buffer: the block's rows, the linears' fp32 outputs, the attention's partial sums, the
// context's rows of a step, the walk's, the logits, two rows of a sum between the cards, the RoPE table.
struct Room {
  size_t resid = 0, norm = 0, act = 0, attention = 0, q = 0, kk = 0, vv = 0, u = 0, parts = 0, mix = 0, ctx_k = 0,
         ctx_v = 0, state = 0, latent = 0, rnn = 0, raw = 0, logits = 0, fold = 0, ids = 0, best = 0, both = 0, rope = 0,
         bytes = 0;
  explicit Room(uint32_t max_len) {
    constexpr size_t m = kBlock, H = D::hidden;
    const auto take = [&](size_t& at, size_t n) { at = bytes, bytes += (n + 63) / 64 * 64; };
    take(resid, m * H * kF32);
    take(norm, m * H * kF32);
    take(act, m * D::draft_inter * kBf16);
    take(attention, m * D::q_n * kBf16);
    take(q, m * std::max<size_t>(D::q_n, D::draft_inter) * kF32);
    take(kk, m * D::kv_n * kF32);
    take(vv, m * D::kv_n * kF32);
    take(u, m * D::draft_inter * kF32);
    take(parts, m * D::q_heads * kDraftPartitions * (D::head_dim + 2) * kF32);
    take(mix, m * H * kBf16);
    take(ctx_k, m * D::kv_n * kF32);
    take(ctx_v, m * D::kv_n * kF32);
    take(state, kRank * kBf16);
    take(latent, kRank * kBf16);
    take(rnn, (2 * kRank + 2 * H) * kBf16);
    take(raw, 3 * kRank * kF32);
    take(logits, (m - 1) * D::head_rows * kF32);
    take(fold, size_t(D::head_rows) * kF32);
    take(ids, Share::best_id(1).part_row());
    take(best, H * kF32);
    take(both, H * kF32);
    take(rope, (size_t(max_len) + kBlock) * D::head_dim * kF32);
  }
};

// The card's rows of an int8 weight every card holds whole (k-major tiles across all the head's rows).
std::pair<const void*, const void*> head_share(const Share& s, const std::string& name) {
  const size_t first = size_t(s.part.rank) * kernels::head::kTpHeadHalf;
  return {static_cast<const std::byte*>(s.weight(name)) + first / 16 * mqb::loader::kInt8HeadKBlock * 256,
          static_cast<const float*>(s.scales(name)) + first};
}
std::string layer_of(uint32_t l) { return "layers." + std::to_string(l) + "."; }
}  // namespace

size_t own_draft_bytes(uint32_t max_len) { return Room(max_len).bytes; }

void own_draft_state(StateOf<size_t>& s, const D& d, const Shape& shape, const Part& part) {
  const auto full = size_t(std::ranges::count(d.draft.window, 0u));
  const size_t row = part.kv_n() * kBf16;
  s.draft_window_k = s.draft_window_v = shape.requests * (D::draft_layers - full) * kDraftRing * row;
  s.draft_full_k = s.draft_full_v = shape.requests * full * shape.max_len * row;
  s.draft_tap = shape.requests * kTapRow;
}

void upload_own_draft(Share& s) {
  const std::vector<float> rope =
      mqb::speculation::dflash::rope_table(s.desc.draft.theta, D::head_dim, s.shape.max_len + kBlock);
  l0::CmdList now = l0::CmdList::immediate(s.ctx);
  now.copy(at(s.scratch.own_draft, Room(s.shape.max_len).rope), rope.data(), rope.size() * kF32);
}

mqb::speculation::BlockHead::Shape Dspark::shape_of(const Inkling2Desc& desc, const Part& part) {
  const auto full = uint32_t(std::ranges::count(desc.draft.window, 0u));
  return {.depth = kBlock - 1, .window_layers = D::draft_layers - full, .window = kDraftRing, .full_layers = full,
          .heads = part.kv_heads(), .head_dim = D::head_dim, .tap_bytes = kTapRow};
}

mqb::speculation::BlockHead::Memory Dspark::memory(mqb::speculation::Request r) const {
  const auto offset = [&](const Buffer& all) { return all->size() / s_.shape.requests * r; };
  const auto of = [&](const Buffer& all) { return at(all, offset(all)); };
  const StateOf<Buffer>& s = s_.state;
  return {of(s.draft_window_k), of(s.draft_window_v), of(s.draft_full_k), of(s.draft_full_v), of(s.draft_tap),
          offset(s.draft_window_k), offset(s.draft_full_k)};
}

Dspark::Context Dspark::context(const Memory& m, uint32_t layer) const {
  const auto& window = s_.desc.draft.window;
  const bool local = window[layer] != 0;
  uint32_t slot = 0;   // the layers of its kind before it
  for (uint32_t l = 0; l < layer; ++l) slot += (window[l] != 0) == local;
  const size_t off = size_t(slot) * (local ? kDraftRing : s_.shape.max_len) * s_.part.kv_n() * kBf16;
  return {static_cast<std::byte*>(local ? m.window_k : m.full_k) + off,
          static_cast<std::byte*>(local ? m.window_v : m.full_v) + off, local ? kDraftRing : 0u};
}

const void* Dspark::fuse(uint32_t row) const {
  return static_cast<const float*>(weight("fuse_weight")) + size_t(row) * kTapVisits.size();
}

// On the bf16 wire past one row: a draft's crossings only propose.
void Dspark::cross(const Into& into, uint32_t rows, const void* part, void* sum) const {
  const CardSeat::Landing& l = *decode_.landing(rows);
  s_.launch(into, kernels::cards::tp_mail_cross(rows, s_.part.rank), "cards_step_mail", 256,
      kernels::cards::kTpMailFoldG, rows, part, l.out[0], l.in[0],
            l.take_ctr, l.state, mqb::fiber::tp::spin_rounds(mqb::fiber::tp::Wait::Word, l.limit), sum);
}

void Dspark::draft(const Memory& mem, void* ctrl, const void* dctl, l0::CmdList& list) {
  constexpr uint32_t m = kBlock;
  const Into into{list};
  const Room r(s_.shape.max_len);
  const Part& p = s_.part;
  const bool split = p.split();
  const uint32_t inter = D::draft_inter / p.cards;
  const std::string prep(split ? kernels::drafter::kTpDraftPrep : kernels::drafter::kDraftPrep);
  void *const resid = scratch(r.resid), *const norm = scratch(r.norm), *const act = scratch(r.act);
  void *const attention = scratch(r.attention), *const q = scratch(r.q), *const kk = scratch(r.kk);
  void *const vv = scratch(r.vv), *const u = scratch(r.u), *const parts = scratch(r.parts), *const rope = scratch(r.rope);
  const float eps = s_.desc.draft.eps, scale = 1.f / std::sqrt(float(D::head_dim));

  s_.launch(into, kGlue, "drafter_dspark_embed", 256, m, 1, ctrl, weight(kRoot + "embed.weight"),
            weight(kRoot + "embed_norm.weight"), weight("mask_embed"), resid, s_.desc.eps);
  // a sublayer's output, every card's part of it added, onto the residual
  const auto add = [&] {
    if (split) cross(into, m, q, u);
    s_.launch(into, prep, "drafter_prep_add", 256, D::hidden / 256, m, split ? u : q, resid);
  };
  for (uint32_t l = 0; l < D::draft_layers; ++l) {
    const std::string layer = layer_of(l), a = layer + "self_attn.";
    const Context c = context(mem, l);
    const bool local = c.ring != 0;
    s_.launch(into, prep, "drafter_prep_norm", 256, 1, m, resid, weight(layer + "input_layernorm.weight"), norm, act);
    s_.linear(into, a + "q_proj.weight", m, act, q);
    s_.linear(into, a + "k_proj.weight", m, act, kk);
    s_.linear(into, a + "v_proj.weight", m, act, vv);
    s_.launch(into, prep, "drafter_prep_qkv_fp32", 128, p.q_heads() + 2 * p.kv_heads(), m, ctrl, q, kk, vv,
              weight(a + "q_norm.weight"), weight(a + "k_norm.weight"), rope, q, kk, vv);
    // The layer over every position: its part on DPAS, its reduce the scalar binary's.
    const std::string module(local ? (split ? kernels::drafter::kTpDraftWindow : kernels::drafter::kDraftWindow)
                                   : (split ? kernels::drafter::kTpDraftGlobal : kernels::drafter::kDraftGlobal));
    const std::string part = local ? module : std::string(split ? kernels::drafter::kTpDraftGlobalDpas : kernels::drafter::kDraftGlobalDpas);
    s_.launch(into, part, "drafter_attn_part", local ? 128 : 16 * D::q_heads / D::kv_heads, p.kv_heads(),
              local ? kDraftRing / kernels::drafter::kAttnPb : kDraftPartitions, ctrl, dctl, q, c.k, c.v, scale, parts);
    s_.launch(into, module, "drafter_attn_reduce", 128, p.q_heads(), m, ctrl, dctl, parts, q, kk, vv, scale, attention);
    s_.linear(into, a + "o_proj.weight", m, attention, q);
    add();
    s_.launch(into, prep, "drafter_prep_norm", 256, 1, m, resid, weight(layer + "post_attention_layernorm.weight"), norm, act);
    s_.linear(into, layer + "mlp.gate_proj.weight", m, act, q);
    s_.linear(into, layer + "mlp.up_proj.weight", m, act, u);
    s_.launch(into, kGlue, "drafter_dspark_silu", 128, m * inter / 128, 1, q, u, act);
    s_.linear(into, layer + "mlp.down_proj.weight", m, act, q);
    add();
  }

  s_.launch(into, prep, "drafter_prep_norm", 256, 1, m, resid, weight("norm.weight"), norm, act);
  const auto* hidden = static_cast<const std::byte*>(act);
  const std::string head = kRoot + "unembed.weight", fold = "markov_head.fold.weight";
  void* const logits = scratch(r.logits);
  const uint32_t rows = split ? kernels::head::kTpHeadHalf : D::head_rows;
  if (split) {
    const auto [w, sc] = head_share(s_, head);
    s_.launch(into, std::string(kernels::linear::kTpDraftHead), "linear_rows_int8", 64, rows / 64, 1, w, sc, hidden + D::hidden * kBf16,
              logits);
  } else {
    s_.linear(into, head, m - 1, hidden + D::hidden * kBf16, logits);
  }
  // The walk: a draft's fold of the recurrent state onto its row of logits, its best id, read by the next.
  void *const state = scratch(r.state), *const latent = scratch(r.latent), *const rnn = scratch(r.rnn);
  void *const raw = scratch(r.raw), *const folded = scratch(r.fold), *const ids = scratch(r.ids);
  void* const tap = scratch(r.mix);
  list.fill(state, 0, kRank * kBf16);
  s_.launch(into, kGlue, "drafter_dspark_mix", 256, 1, 1, mem.tap, fuse(D::draft_layers),
            weight("markov_head.dflare_norm.weight"), tap, eps);
  uint32_t* const chain = static_cast<mqb::blocks::Control*>(ctrl)->cur_token;
  for (uint32_t j = 0; j + 1 < m; ++j) {
    void* const row = static_cast<std::byte*>(logits) + size_t(j) * rows * kF32;
    s_.launch(into, kGlue, "drafter_dspark_markov_input", 128, uint32_t(2 * kRank + 2 * D::hidden) / 128, 1, state,
              weight("markov_head.markov_w1.weight"), hidden + size_t(j + 1) * D::hidden * kBf16, tap, chain + j, rnn);
    s_.linear(into, "markov_head.rnn_proj.weight", 1, rnn, raw);
    s_.launch(into, kGlue, "drafter_dspark_markov_step", 128, uint32_t(kRank) / 128, 1, raw, weight("markov_head.rnn_proj.bias"),
              state, latent);
    if (split) {
      const auto [w, sc] = head_share(s_, fold);
      const std::string recurrent = kernels::drafter::tp_draft_recurrent(p.rank);
      const float* const bias = static_cast<const float*>(weight("markov_head.fold.bias")) + size_t(p.rank) * rows;
      s_.launch(into, std::string(kernels::linear::kTpDraftFold), "linear_step_int8", 64, rows / 64, 1, w, sc, latent, folded);
      s_.launch(into, recurrent, "drafter_dspark_argmax1_tp", 256, (rows + 1023) / 1024, 1, row, folded, bias, ids);
      s_.launch(into, recurrent, "drafter_dspark_argmax2_tp", 256, 1, 1, ids, scratch(r.best));
      cross(into, 1, scratch(r.best), scratch(r.both));
      s_.launch(into, recurrent, "drafter_dspark_pick", 1, 1, 1, scratch(r.both), chain + j + 1);
      continue;
    }
    s_.linear(into, fold, 1, latent, folded);
    s_.launch(into, kGlue, "drafter_dspark_argmax1", 256, uint32_t(kernels::drafter::kDraftArgmaxChunks), 1, row, folded,
              weight("markov_head.fold.bias"), ids);
    s_.launch(into, kGlue, "drafter_dspark_argmax2", 256, 1, 1, ids, chain + j + 1);
  }
}

void Dspark::follow(const Memory& mem, const void* dctl, const void* taps, uint32_t rows, l0::CmdList& list) {
  if (rows == 0 || rows > kBlock) throw std::logic_error("Inkling 2 Mini: a draft follows 1 to 8 rows of a step");
  const Into into{list};
  const Room r(s_.shape.max_len);
  const std::string prep(s_.part.split() ? kernels::drafter::kTpDraftPrep : kernels::drafter::kDraftPrep);
  s_.launch(into, kGlue, "drafter_dspark_tap_keep", 256, uint32_t(kTapRow / kBf16 / 256), 1, dctl, taps, mem.tap);
  for (uint32_t l = 0; l < D::draft_layers; ++l) {
    const std::string layer = layer_of(l), a = layer + "self_attn.";
    const Context c = context(mem, l);
    s_.launch(into, kGlue, "drafter_dspark_mix", 256, rows, 1, taps, fuse(l), weight(layer + "dflare_norm.weight"),
              scratch(r.mix), s_.desc.draft.eps);
    s_.linear(into, a + "k_proj_ctx.weight", rows, scratch(r.mix), scratch(r.ctx_k));
    s_.linear(into, a + "v_proj_ctx.weight", rows, scratch(r.mix), scratch(r.ctx_v));
    s_.launch(into, prep, "drafter_prep_context_fp32", 128, s_.part.kv_heads(), rows, dctl, scratch(r.ctx_k), scratch(r.ctx_v),
              weight(a + "k_norm_ctx.weight"), scratch(r.rope), c.k, c.v, c.ring);
  }
}

// `rows` rows times a bf16 weight, its columns unpacked a slab at a time; whole tiles of rows are read and written.
void Dspark::project(const Into& into, const std::string& name, uint32_t rows, const void* x, void* out,
                     void* slab) const {
  mqb::blocks::PromptLinear linear;
  linear.w = s_.matrix(name);
  linear.product.narrow = kNarrowTile;
  linear.columns = kPromptSlab;
  linear.slab = slab;
  const auto unpack = [&](void* to, uint32_t n0, uint32_t n) {
    s_.launch(into, "linear_unpack_tiles_1024", "linear_unpack_tiles_1024", 64, n / 64, linear.w.K / 8, weight(name), to, linear.w.K, n0, n,
              0u);
  };
  linear.record(s_.kernels, into, unpack, rows, mqb::blocks::round_up(rows, 256), x, out, linear.w.N);
}

void Dspark::prompt(const Memory& mem, const void* taps, uint32_t pos, uint32_t n, void* room, size_t room_bytes,
                    l0::CmdList& list) {
  const Into into{list};
  const Room r(s_.shape.max_len);
  const std::string store(s_.part.split() ? kernels::drafter::kTpDraftContextPrompt : kernels::drafter::kDraftContextPrompt);
  const size_t kv = size_t(s_.part.kv_n()) * kF32, slab = size_t(D::hidden) * kPromptSlab * kBf16;
  const auto padded = [](uint32_t rows) { return size_t(mqb::blocks::round_up(rows, 256)); };
  const auto bytes = [&](uint32_t rows) { return slab + padded(rows) * (D::hidden * kBf16 + 2 * kv); };
  uint32_t most = std::min(n, kDraftRing);   // a ring's rows a launch: no two of one launch write a slot
  while (most > 256 && bytes(most) > room_bytes) most = uint32_t(padded(most / 2));
  if (bytes(most) > room_bytes)
    throw std::runtime_error("Inkling 2 Mini: a prompt chunk's scratch of " + std::to_string(room_bytes) +
                             " B is too small for its drafter's rows");
  auto* const unpacked = static_cast<std::byte*>(room);
  auto* const mix = unpacked + slab;
  auto* const key = mix + padded(most) * D::hidden * kBf16;
  auto* const value = key + padded(most) * kv;
  list.copy(mem.tap, static_cast<const std::byte*>(taps) + size_t(n - 1) * kTapRow, kTapRow);
  for (uint32_t off = 0, rows = 0; off < n; off += rows) {
    rows = std::min(most, n - off);
    for (uint32_t l = 0; l < D::draft_layers; ++l) {
      const std::string layer = layer_of(l), a = layer + "self_attn.";
      const Context c = context(mem, l);
      s_.launch(into, kGlue, "drafter_dspark_mix", 256, rows, 1, static_cast<const std::byte*>(taps) + size_t(off) * kTapRow,
                fuse(l), weight(layer + "dflare_norm.weight"), mix, s_.desc.draft.eps);
      project(into, a + "k_proj_ctx.weight", rows, mix, key, unpacked);
      project(into, a + "v_proj_ctx.weight", rows, mix, value, unpacked);
      s_.launch(into, store, "drafter_prep_context_fp32", 128, s_.part.kv_heads(), rows, pos + off, key, value,
                weight(a + "k_norm_ctx.weight"), scratch(r.rope), c.k, c.v, c.ring);
    }
  }
}

}  // namespace model::inkling2
