// The form of checkpoints whose linears are packed in 16-row tiles (mqb/speculation/kinds/dflash/bytes.h: int4 with a scale a group
// of 64 inputs, or int8 with a scale a row), over a model with a bf16 embedding and an int8 output head: DFlash 2 and
// DSpine. The draft rows' candidates come from a 2-bit copy of the head and are ranked by the exact one.
//
// On the cards it lies in one of four ways, by where the model writes its tapped rows and by the build's kernels:
//   one card            the whole drafter; the walk is the list's last launch
//   two, both tapping   every layer's heads and MLP halved, o's and down's sums crossing inside the list; each card
//                       ranks its half of the head's rows, the host joins them (DSpine's walk is a second stage)
//   two, both tapping   the whole drafter on each; each card ranks its half of the head's rows, the two lists cross
//                       and are merged inside the list, and both cards walk
//   two, one tapping    the layers and the 2-bit pass on the card with the taps, the exact ranking and the walk on
//                       the other, which waits on the device for the rows it is sent
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/bf16.h"
#include "common/parallel_for.h"
#include "kernels/cards/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/linear/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/speculation/kinds/dflash/bytes.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/loader/forms/int8_rows.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/speculation/dflash/dflash_sizes.h"
#include "mqb/speculation/kinds/dflash/block.h"
#include "mqb/speculation/kinds/dflash/forms.h"
#include "mqb/speculation/kinds/dflash/tensors.h"

namespace mqb::speculation::dflash {
namespace {

namespace rd = dflash;
using mqb::loader::coarse_bytes;
using Landing = model::CardSeat::Landing;

// ---- which kernels ---------------------------------------------------------------------------------------------------

using Built = kernels::drafter::TiledBuild;
// The build of a checkpoint's shape; null: none.
const Built* built_for(const DFlashDesc& d) {
  for (const Built& b : kernels::drafter::kTiledBuilds) {
    const kernels::drafter::Shape& s = *b.whole;
    const bool block = d.dspine() ? d.code_size == 1024
                                  : d.v2() && d.conv_group == s.group && d.conv_taps == s.ctaps && s.ctaps != 0 &&
                                        (d.softcap_after ? d.softcap : 0.0f) == float(b.cap);
    if (block && d.hidden == s.H && d.inter == s.I && d.q_heads == s.NH && d.kv_heads == s.NKV && d.head_dim == s.HD &&
        d.block == s.M && d.vocab == s.vocab && d.sel_rank == s.rank && d.sel_top_k == kWidth && d.eps == 1e-6f &&
        d.layers == 5 && d.taps.size() == s.ntaps &&
        d.all_rotated() && std::ranges::all_of(d.window, [&](uint32_t w) { return w == s.win; }) &&
        std::ranges::all_of(d.causal, [&](bool c) { return c == s.causal; }))
      return &b;
  }
  return nullptr;
}

enum class Place : uint8_t { Whole, Half, Layers, Head };

// How a checkpoint lies on the cards of a copy.
struct Lay {
  const Built* built = nullptr;
  std::vector<Place> cards{};
  uint32_t layers = 0;     // the card with the taps, where one has them
  bool int4 = false;
  bool half() const { return cards[0] == Place::Half; }
  bool split() const { return std::ranges::contains(cards, Place::Head); }
  bool merges() const { return cards.size() == 2 && cards[0] == Place::Whole; }
  uint32_t head() const { return built->head_rows ? built->head_rows : built->whole->vocab; }   // the head's rows
  const kernels::drafter::Shape& shape() const { return half() ? *built->half : *built->whole; }
  DraftFormat format() const { return int4 ? DraftFormat::Int4G64 : DraftFormat::Int8; }
  unsigned fmt() const { return int4 ? 2u : 1u; }   // kernels::drafter::linear_variant's
  bool fold() const { return int4 && kernels::drafter::int4_folds(shape()); }
};

bool holds(const std::vector<std::string>& names) {
  return std::ranges::all_of(names, blocks::KernelSet::built);
}
// drafter_prep over a row table at `M` rows; `eight`: its store binds eight rings.
std::string prep_seqs(const Lay& y, uint32_t M, bool eight) {
  const kernels::drafter::Shape& s = y.shape();
  const bool other = s.H != kernels::drafter::Shape{}.H;
  const unsigned heads = y.half() || other ? s.NH : 0, H = other ? s.H : 0;
  return eight ? kernels::drafter::prep_seqs_wide_variant(M, y.fold(), heads,
      H) : kernels::drafter::prep_seqs_variant(M, y.fold(), heads, H);
}
std::string attn_seqs(const Lay& y, uint32_t M, uint32_t blocks) {
  if (y.half() && blocks == kernels::drafter::kSeqsMost) return kernels::drafter::tp_attn_seqs16_variant();
  if (y.half() && blocks == kernels::drafter::kSeqsWide) return kernels::drafter::tp_attn_seqs8_variant();
  kernels::drafter::Shape w = y.shape();
  w.M = M;
  return kernels::drafter::attn_seqs_part_variant(w, blocks);
}
// The rows of the head a card ranks: the real ones among them and the first.
struct Rows {
  uint32_t rows = 0, used = 0, first = 0;
};
Rows head_rows(const Lay& y, uint32_t rank) {
  const uint32_t n = y.half() || y.merges() ? y.head() / 2 : y.head(), first = n == y.head() ? 0 : rank * n;
  return {n, std::min(n, y.built->whole->used - first), first};
}
std::string candidate(const Lay& y, uint32_t rank) {
  const Rows r = head_rows(y, rank);
  return kernels::drafter::candidate_variant(r.rows, r.used, y.built->candidates);
}
std::string rerank(const Lay& y, uint32_t rank, unsigned candidates) {
  const Rows r = head_rows(y, rank);   // lists that are merged count their ids from the card's first row
  return kernels::drafter::rerank_half_variant(r.used, y.merges() ? 0 : r.first, candidates, y.shape().H);
}
// The key split of the attention over one request's ring.
uint32_t attn_split(const Lay& y) { return y.half() ? 4 : 2; }

// What takes the drafts on the cards; empty: a drafter in halves gives the host its rows, which takes them.
std::string select(const Lay& y, const DraftList& l) {
  if (y.half()) return {};
  return l.lone ? kernels::drafter::select_variant(true, y.shape(), y.fold(), kernels::drafter::kM, y.built->cap)
                : kernels::drafter::select_seqs_variant(l.rows, y.fold(), l.blocks, y.built->cap);
}

DraftKernels kernels_of(const Lay& y, const DraftList& l);
FollowKernels kernels_of(const Lay& y, const FollowList& l);
// Whether the build holds the kernels a list binds by name.
template <typename List>
bool binds(const Lay& y, const List& l) {
  const auto k = kernels_of(y, l);
  std::vector<std::string> names;
  if constexpr (requires { k.select; }) {
    names = {k.prep, k.part, k.reduce};
    if (!k.select.empty()) names.push_back(k.select);
  } else {
    names = {k.norm.binary, k.store};
  }
  return holds(names);
}

std::vector<std::string> draft_names(const Lay& y, uint32_t rank, const DraftList& l) {
  const kernels::drafter::Shape& s = y.shape();
  if (s.M == kernels::drafter::kSpineM)
    return y.half() ? kernels::drafter::tp_spine_draft_variants(rank, y.built->candidates)
                    : kernels::drafter::spine_draft_variants(y.built->candidates);
  if (l.lone && y.half()) return kernels::drafter::tp_draft_variants(y.fmt(), rank, 2, y.built->candidates, attn_split(y));
  kernels::drafter::Shape w = s;
  w.M = l.rows;
  std::vector<std::string> v = {l.lone ? kernels::drafter::prep_variant(s, y.fold()) : prep_seqs(y, l.rows, false),
                                l.lone ? kernels::drafter::attn_dpas_variant(s, attn_split(y)) : attn_seqs(y, l.rows,
                                    l.blocks),
                                l.lone ? kernels::drafter::attn_variant(s, 1,
                                    4) : kernels::drafter::attn_seqs_reduce_variant(w), candidate(y, rank),
                                rerank(y, rank, y.built->candidates),
                                kernels::linear::gemm_sm_variant(l.rows - 1, *kernels::linear::small_m_tuning(
                                                                         s.H, head_rows(y, rank).rows, 1, 3))};
  if (y.half())
    v.push_back(kernels::cards::tp_draft_sum_variant(kernels::drafter::int4_slices(s.NH * s.HD, s.H), rank, l.rows));
  else
    v.push_back(select(y, l));
  if (y.merges()) v.insert(v.end(), {kernels::drafter::merge_variant(s.H, l.rows - 1, rank),
      kernels::cards::merge_cross_variant(s.H, rank)});
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{s.H, s.NH * s.HD + 2 * s.NKV * s.HD}, {s.NH * s.HD, s.H},
                             {s.H, 2 * s.I}, {s.I, s.H}, {s.H, 2 * s.ctaps * (s.H / s.group)}, {s.H, s.rank}})
    v.push_back(kernels::drafter::linear_variant(y.fmt(), l.rows, K, N));
  return v;
}

std::vector<DraftList> draft_lists(const Lay& y, uint32_t requests, std::span<Taps* const> taps) {
  std::vector<DraftList> all;
  if (y.shape().M == kernels::drafter::kSpineM)
    all = {{16, 1, 1, 16, true}};
  else if (const uint32_t rows = y.built->seqs)
    all = y.int4 ? std::vector<DraftList>{{8, 1, 1, 8, true}, {rows, rows / kernels::drafter::kM,
        rows / kernels::drafter::kM}}
                 : std::vector<DraftList>{{8, 1, 1, 8, true}};
  else if (!y.int4)
    all = y.half() ? std::vector<DraftList>{{8, 1, 1, 8, true}}
                   : std::vector<DraftList>{{8, 1, 1, 8, true}, {8, 4, 4}};
  else if (y.half())
    all = {{8, 1, 1, 8, true}, {16, 4, 4}, {32, 4, 4}, {32, 8, 8}, {32, 16, 16}};
  else
    all = {{8, 1, 1, 8, true}, {8, 4, 4}, {16, 4, 4}, {32, 4, 4}, {32, 8, 8}, {64, 8, 8}, {64, 16, 16}};
  if (!y.half())
    std::erase_if(all, [&](const DraftList& l) { return l.rows > y.built->rows || l.blocks > y.built->blocks; });
  std::vector<DraftList> v;
  for (const DraftList& l : all) {
    if (l.least() > requests) continue;
    if (l.blocks > kernels::drafter::kSeqs && l.blocks / 2 >= requests) continue;   // a list of fewer requests holds them all
    if (!v.empty() && v.back().rows < l.rows && v.back().rows >= requests * kernels::drafter::kM) continue;   // ... and their rows
    bool fits = true;
    for (uint32_t c = 0; c < taps.size() && fits; ++c) {
      const uint32_t rows = y.half() ? l.rows : y.merges() ? 1 : 0;   // the rows that cross
      const Landing* land = rows ? taps[c]->landing(rows) : nullptr;
      fits = holds(draft_names(y, c, l)) && binds(y, l) &&
             (!rows || (land && land->rows == kernels::cards::tp_landing_rows(rows)));
    }
    if (fits) v.push_back(l);
  }
  return v;
}

std::vector<FollowList> follow_lists(const Lay& y, uint32_t requests) {
  const kernels::drafter::Shape& s = y.shape();
  if (s.M == kernels::drafter::kSpineM) return {{16, 1, true}};
  const uint32_t blocks = requests > kernels::drafter::kSeqs ? kernels::drafter::kSeqsWide : kernels::drafter::kSeqs;
  std::vector<FollowList> all = {{kernels::drafter::kM, 1, true}};
  if (const uint32_t rows = y.built->seqs) {
    if (y.int4)
      for (const uint32_t n : {kernels::drafter::kM, rows / 2}) all.push_back({.rows = n, .blocks =
          rows / kernels::drafter::kM, .table_rows = rows});
  } else {
    if (!y.half()) all.push_back({kernels::drafter::kM, blocks});
    if (y.int4) all.push_back({kernels::drafter::kSeqsRows, blocks});
  }
  std::vector<FollowList> v;
  for (const FollowList& l : all) {
    if (l.least() > requests) continue;
    std::vector<std::string> names = {l.lone ? kernels::drafter::prep_variant(s, y.fold()) : prep_seqs(y, l.table(), false),
                                      kernels::drafter::linear_variant(y.fmt(), l.rows, s.ntaps * s.H, s.H),
                                      kernels::drafter::linear_variant(y.fmt(), l.rows, s.H, 2 * s.NKV * s.HD)};
    if (l.blocks == kernels::drafter::kSeqsWide) names.push_back(prep_seqs(y, l.rows, true));
    if (holds(names) && binds(y, l)) v.push_back(l);
  }
  return v;
}

DraftKernels kernels_of(const Lay& y, const DraftList& l) {
  const kernels::drafter::Shape& s = y.shape();
  const uint32_t G = s.NH / s.NKV;
  if (!l.lone) {
    kernels::drafter::Shape w = s;
    w.M = l.rows;
    return {.prep = prep_seqs(y, l.rows, false), .part = attn_seqs(y, l.rows, l.blocks),
            .reduce = kernels::drafter::attn_seqs_reduce_variant(w), .select = select(y, l), .part_lanes = 16 * G,
            .part_positions = kernels::drafter::kAttnPb, .part_blocks = l.blocks};
  }
  const bool spine = s.M == kernels::drafter::kSpineM, rb2 = spine && kernels::drafter::spine_attn_rb2(s);
  const uint32_t ks = spine ? kernels::drafter::kSpineAttnKs : attn_split(y);
  return {.prep = kernels::drafter::prep_variant(s, y.fold()),
          .part = rb2 ? kernels::drafter::attn_dpas_rb2_variant(s) : kernels::drafter::attn_dpas_variant(s, ks),
          .reduce = spine ? kernels::drafter::attn_dpas_reduce_variant(s) : kernels::drafter::attn_variant(s, 1, 4),
          .select = spine ? kernels::drafter::select_dspine_variant(s) : select(y, l),
          .part_lanes = 16 * G * ks * (rb2 ? 2 : 1), .part_positions = spine ?
              kernels::drafter::kSpineAttnPb : kernels::drafter::kAttnPb,
          .part_blocks = spine && !rb2 ? l.rows / kernels::drafter::kM : 1u};
}
FollowKernels kernels_of(const Lay& y, const FollowList& l) {
  const std::string prep = l.lone ? kernels::drafter::prep_variant(y.shape(), y.fold()) : prep_seqs(y, l.table(), false);
  return {.norm = {prep, y.fold() ? "drafter_prep_norm_fc" : "drafter_prep_norm"},
          .store = l.lone ? prep : prep_seqs(y, l.table(), l.blocks == kernels::drafter::kSeqsWide)};
}

// ---- memory ----------------------------------------------------------------------------------------------------------

// By dflash_sizes.h's formula at the widest list's rows. `own`: this card's part of a sum that crosses, where the
// layers are halved.
std::vector<Entry> layers_scratch(const rd::DFlashSizes& s, size_t own) {
  return {{&Scratch::rope, s.rope},     {&Scratch::resid, s.resid},   {&Scratch::h, s.h},
          {&Scratch::x, s.x},           {&Scratch::xa, s.xa},         {&Scratch::gout, s.gout},
          {&Scratch::co, s.co},         {&Scratch::q, s.q},           {&Scratch::kb, s.kb},
          {&Scratch::vb, s.vb},         {&Scratch::part, s.part},     {&Scratch::kv, s.kv},
          {&Scratch::logits, s.logits}, {&Scratch::top, s.tpart},   {&Scratch::cand, s.cand},
          {&Scratch::unary, s.unary},   {&Scratch::hid, s.hid},       {&Scratch::picks, s.candidate},
          {&Scratch::rowsum, s.rowsum}, {&Scratch::raw, s.ds_raw},    {&Scratch::codes, s.ds_packed},
          {&Scratch::rms, s.ds_rms},    {&Scratch::base, s.ds_base},  {&Scratch::own, own}};
}
// The head's card of a split drafter: the rows and the picks it is sent, a place a pass, and its own lists' scratch.
std::vector<Entry> head_scratch(const rd::DFlashSizes& s, uint32_t passes) {
  return {{&Scratch::x, passes * s.x}, {&Scratch::picks, passes * s.candidate}, {&Scratch::top, s.candidate},
          {&Scratch::cand, s.cand},    {&Scratch::unary, s.unary},              {&Scratch::hid, s.hid}};
}
uint32_t widest(std::span<const DraftList> lists) {
  uint32_t rows = 0;
  for (const DraftList& l : lists) rows = std::max(rows, l.rows);
  return rows;
}
// The rows the scratch holds: a list that takes kept rows projects them in the drafts' scratch, and may be wider.
uint32_t widest(std::span<const DraftList> drafts, std::span<const FollowList> follows) {
  uint32_t rows = widest(drafts);
  for (const FollowList& l : follows) rows = std::max(rows, l.rows);
  return rows;
}
size_t own_bytes(const Lay& y, std::span<const DraftList> lists) {   // fp32 [rows][hidden]
  return y.half() ? size_t(widest(lists)) * y.shape().H * 4 : 0;
}
// The angles' table lies in host memory where few requests get as long as it is (Taps::first_len).
bool host_angles(const Lay& y, const Taps& taps) { return !y.built->inv_freq && taps.first_len() < taps.max_len(); }
rd::DFlashSizes sizes(const Lay& y, const DFlashDesc& card, const Taps& taps, uint32_t rows) {
  rd::DFlashSizes s = rd::sizes(card, card.hidden, head_rows(y, 0).rows, taps.max_len(), y.format(), true, rows);
  if (host_angles(y, taps)) s.rope = 0;
  if (y.built->inv_freq) s.rope = size_t(card.head_dim) / 2 * 4;
  return s;
}
DFlashDesc card_desc(const Lay& y, const DFlashDesc& d) {
  return y.half() ? dflash_tp_card_desc(d) : d;
}
size_t selector_bytes(const DFlashDesc& d, DraftFormat f) {   // the projection and the two codebooks
  return dflash_linear_bytes(d.hidden, d.sel_rank, f) + size_t(2) * d.vocab * d.sel_rank * 2;
}

// ---- weights ---------------------------------------------------------------------------------------------------------

// The model's head as a card's lists read it.
struct HeadView {
  const void *exact = nullptr, *scales = nullptr, *coarse = nullptr;
};
// The rows `r` of a head this card holds whole or in that share.
HeadView view(const Head& h, const Rows& r) {
  HeadView v{h.exact.data, h.exact.scales, h.coarse.data};
  const uint32_t skip = r.first - h.first;
  if (skip == 0) return v;
  if (!mqb::loader::int8_k_major(h.rows)) throw std::logic_error("speculation::dflash: a share of a head that is tiled by rows");
  v.exact = static_cast<const uint8_t*>(v.exact) + size_t(skip) / 16 * mqb::loader::kInt8HeadKBlock * 256;
  v.scales = static_cast<const float*>(v.scales) + skip;
  if (v.coarse) v.coarse = static_cast<const uint8_t*>(v.coarse) + coarse_bytes(h.exact.K, skip);
  return v;
}
// The whole int8 head on `ctx`'s card from the cards' shares of its rows, card after card (the copies over peer access):
// a head's tiles are k-blocked (mqb::loader::int8_tiled_index), so each k-block is the shares' tiles in turn.
struct WholeHead {
  std::unique_ptr<l0::Mem> tiles, scales;
};
WholeHead whole_head(l0::Context& ctx, std::span<Taps* const> cards, uint32_t K, uint32_t N) {
  WholeHead w{std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(K) * N),
              std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(N) * 4)};
  l0::CmdList now = l0::CmdList::immediate(ctx);
  const bool blocked = mqb::loader::int8_k_major(N);
  const uint32_t blocks = blocked ? K / 16 / mqb::loader::kInt8HeadKBlock : 1;
  for (Taps* t : cards) {
    const Head h = t->head();
    if (mqb::loader::int8_k_major(h.rows) != blocked)
      throw std::runtime_error("speculation::dflash: a card's share of the head is tiled in another order");
    const size_t share = size_t(K) * h.rows / blocks, whole = size_t(K) * N / blocks, first = size_t(K) * h.first / blocks;
    for (uint32_t b = 0; b < blocks; ++b)
      now.copy(w.tiles->as<uint8_t>() + b * whole + first, static_cast<const uint8_t*>(h.exact.data) + b * share, share);
    now.copy(w.scales->as<float>() + h.first, h.exact.scales, size_t(h.rows) * 4);
  }
  return w;
}

// The 2-bit copy of `N` rows of an int8 head, made here of its tiles and scales.
std::unique_ptr<l0::Mem> coarse_copy(Memory& memory, const HeadView& h, uint32_t K, uint32_t N) {
  l0::CmdList now = l0::CmdList::immediate(memory.ctx);
  const l0::Mem tiles(memory.ctx, l0::MemKind::Host, size_t(K) * N);
  std::vector<float> scales(N);
  now.copy(tiles.ptr(), h.exact, tiles.size());
  now.copy(scales.data(), h.scales, scales.size() * 4);
  std::vector<uint8_t> out(coarse_bytes(K, N));
  const uint32_t units = N / 16;   // of 16 rows
  const size_t each = out.size() / units;
  constexpr uint32_t kUnits = 64;   // a thread's at a time
  common::parallel_for((units + kUnits - 1) / kUnits, 0, [&](size_t b) {
    const uint32_t u0 = uint32_t(b) * kUnits, u1 = std::min(units, u0 + kUnits);
    mqb::loader::coarse(tiles.as<int8_t>(), scales.data(), K, N, u0, u1, out.data() + u0 * each);
  });
  auto m = memory.make(out.size());
  now.copy(m->ptr(), out.data(), out.size());
  return m;
}

// The mask's row, fp32: the checkpoint's own, or the model's embedding row.
struct Mask {
  std::vector<float> row;
  bool own = false;
};
Mask mask_of(l0::Context& ctx, const mqb::loader::Checkpoint& files, const DFlashDesc& d, const Embedding& e) {
  Mask m{own_mask(files, d), true};
  if (!m.row.empty()) return m;
  std::vector<uint16_t> bf16(d.hidden);
  l0::CmdList::immediate(ctx).copy(bf16.data(), at(e.table.data, size_t(d.mask_id) * bf16.size() * 2), bf16.size() * 2);
  m.own = false;
  for (const uint16_t x : bf16) m.row.push_back(common::bf16_to_f32(x));
  return m;
}
// ... as a list embeds it behind the embedding's norm, bf16: the checkpoint's own as it is, the model's row under that norm.
std::vector<uint16_t> normed_mask(l0::CmdList& now, const Mask& m, const Embedding& e, uint32_t H) {
  std::vector<float> norm(H, 1.0f);
  float inv = 1.0f;
  if (!m.own) {
    now.copy(norm.data(), e.norm, size_t(H) * 4);
    float squares = 0.0f;
    for (const float x : m.row) squares += x * x;
    inv = 1.0f / std::sqrt(squares / float(H) + e.eps);
  }
  std::vector<uint16_t> out(H);
  for (uint32_t i = 0; i < H; ++i) out[i] = common::f32_to_bf16((m.row[i] * inv) * norm[i]);
  return out;
}

// A weight as the layers' linears read it: int4 with the scales in its tiles, int8 with a scale an output, or DSpine's
// code bridge, bf16 in groups of the rows that are fastest for its shape.
blocks::StepLinear step(const Slot& w) {
  using blocks::StepLinear;
  if (w.way.out != mqb::loader::Form::Bf16Tiles)
    return {.w = blocks::matrix(w, kernels::drafter::int4_slices(w.K, w.N)), .rule = StepLinear::Rule::Rows};
  const uint32_t rows = kernels::drafter::spine_bridge_rows(w.K, w.N);
  return {.w = blocks::matrix(w), .groups = {rows < kernels::drafter::kSpineM ? rows : 0, "_RGS"}};
}
// Its outputs [first, N) alone: an int4 weight's rows of tiles, or an int8 one's with their scales, lie one behind the
// other.
blocks::StepLinear behind(blocks::StepLinear l, uint32_t first, DraftFormat f) {
  blocks::Matrix& w = l.w;
  const bool int8 = w.form == blocks::Matrix::Form::Int8;
  w.data = at(w.data, int8 ? size_t(first) * w.K : dflash_linear_bytes(w.K, first, f));
  if (int8) w.scales = at(w.scales, size_t(first) * 4);
  w.N -= first;
  if (!int8) w.slices = kernels::drafter::int4_slices(w.K, w.N);
  return l;
}

Body body_of(const Weights& w, const Lay& y) {
  Body b;
  if (w.sel_proj) b.sel_proj = step(w.sel_proj), b.pred = w.pred.ptr(), b.succ = w.succ.ptr();
  if (w.layers.empty()) return b;
  b.fc = step(w.fc);
  b.hidden_norm = w.hidden_norm.ptr();
  b.final_norm = w.final_norm.ptr();
  b.qk_norm = w.qk_norm.ptr();
  for (const LayerWeights& L : w.layers) {
    Layer& l = b.layers.emplace_back();
    l.qkv = step(L.qkv);
    l.kv = behind(l.qkv, y.shape().NH * y.shape().HD, y.format());
    l.o = step(L.o);
    l.gate_up = step(L.gate_up);
    l.down = l.down_shared = step(L.down);
    l.in_norm = L.norms.ptr();
    l.post_norm = L.norms.as<float>() + w.desc.hidden;
    if (w.desc.v2()) {
      l.attn_kproj = step(L.attn_kproj);
      l.mlp_kproj = step(L.mlp_kproj);
      l.attn_base = L.attn_base.ptr();
      l.mlp_base = L.mlp_base.ptr();
    }
    if (w.codes) b.bridge.read.push_back(step(L.read)), b.bridge.write.push_back(step(L.write));
  }
  if (w.codes) {
    b.bridge.codes = step(w.codes);
    b.bridge.bias = w.bias.ptr();
    b.bridge.tg = w.tg.ptr();
    b.bridge.tsv = w.tsv.ptr();
  }
  return b;
}

// ---- the form --------------------------------------------------------------------------------------------------------

// Whether the model's 2-bit copy holds the `N` rows a card ranks.
bool coarse_in(const Head& h, const Lay& y, uint32_t N) { return h.coarse && (h.rows == N || y.merges()); }

class TiledForm final : public Form {
 public:
  bool fits(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load,
            std::string* why) const override {
    return !lay(d, cards, load, why).cards.empty();
  }

  std::vector<Plan> plan(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load) const override {
    const Lay y = lay(d, cards, load, nullptr);
    const DFlashDesc card = card_desc(y, d);
    const uint32_t requests = cards[0]->requests();
    const std::vector<DraftList> lists = draft_lists(y, requests, cards);
    const rd::DFlashSizes s = sizes(y, card, *cards[0], widest(lists, follow_lists(y, requests)));
    const size_t weights = dflash_weight_bytes(card, d.hidden, y.format()).total();
    const uint32_t N = head_rows(y, 0).rows;
    std::vector<Plan> v;
    for (uint32_t c = 0; c < cards.size(); ++c) {
      Plan& p = v.emplace_back();
      p.places = places(lists, requests);
      const Head h = cards[c]->head();
      if (y.cards[c] == Place::Head) {
        p.bytes = selector_bytes(d, y.format()) + total(head_scratch(s, p.places));
        if (h.rows != h.vocab) p.bytes += size_t(d.hidden) * h.vocab + size_t(h.vocab) * 4;
        continue;
      }
      p.bytes = weights + total(layers_scratch(s, own_bytes(y, lists)));
      if (y.cards[c] == Place::Layers) p.bytes -= selector_bytes(d, y.format());
      if (!coarse_in(h, y, N)) p.bytes += coarse_bytes(d.hidden, N);
      if (cards[c]->embedding().norm) p.bytes += size_t(d.hidden) * 2;
      p.heads = {y.half() ? c * y.shape().NKV : 0, y.shape().NKV};
    }
    return v;
  }

  model::CrossingAsk crossings(const DFlashDesc& d, std::span<Taps* const> cards,
                               const Load& load) const override {
    const Lay y = lay(d, cards, load, nullptr);
    if (!y.split()) return {};
    return {.landings = {}, .events = places(draft_lists(y, cards[0]->requests(), cards), cards[0]->requests())};
  }

  std::vector<std::unique_ptr<Recorder>> make(std::span<l0::Context* const> ctx, std::span<Taps* const> cards,
                                              std::span<const model::CardSeat> own, const Load& load) const override;

 private:
  static Lay lay(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load, std::string* why);
};

Lay TiledForm::lay(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load, std::string* why) {
  Lay y;
  const auto no = [&](const std::string& what) {
    if (why) *why = what;
    return Lay{};
  };
  y.built = built_for(d);
  if (!y.built) return {};   // another form's shapes
  y.int4 = gptq(*mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(std::string(load.path))));
  if (d.dspine() && !y.int4) return no("DSpine's kernels read its packed int4 export");
  const TapRows t = cards[0]->rows();
  if (t.block != 0 || t.hidden != d.hidden || t.slots != d.taps.size())
    return no("the model's tapped rows are not " + std::to_string(d.taps.size()) + " slots of " +
              std::to_string(d.hidden) + " values side by side");
  const auto here = uint32_t(std::ranges::count_if(cards, [](Taps* c) { return c->here(); }));
  if (cards.size() == 1 && here == 1) {
    y.cards = {Place::Whole};
  } else if (cards.size() == 2 && here == 2 && (y.built->half || y.built->merges)) {
    y.cards.assign(2, y.built->half ? Place::Half : Place::Whole);
  } else if (cards.size() == 2 && here == 1 && d.v2()) {
    y.layers = cards[0]->here() ? 0 : 1;
    y.cards = {Place::Head, Place::Head};
    y.cards[y.layers] = Place::Layers;
  } else {
    return no("its kernels are built for one card and for two, " + std::to_string(cards.size()) + " were asked, " +
              std::to_string(here) + " of them with the model's tapped rows");
  }
  uint32_t next = 0;   // the cards' shares of the head, in rank order
  for (uint32_t c = 0; c < cards.size(); ++c) {
    const Head h = cards[c]->head();
    if (h.exact.bits != 8 || h.exact.K != d.hidden || h.vocab != y.head() || !h.exact.scales)
      return no("it ranks its candidates by an int8 output head of " + std::to_string(y.head()) + " rows of its width");
    const Rows want = head_rows(y, c);
    if (y.half() && (h.rows != want.rows || h.first != want.first))
      return no("the head's rows are not halved between the cards");
    if (h.rows != h.vocab && h.first != next) return no("the cards' shares of the head are not in rank order");
    next = h.first + h.rows;
    if (y.cards[c] == Place::Whole && h.rows != h.vocab) return no("the card does not hold the whole head");
    if (y.cards[c] == Place::Head) continue;
    const Embedding e = cards[c]->embedding();
    if (!e.table || e.table.bits != 16 || e.table.K != d.hidden || e.table.N < d.vocab)
      return no("it embeds its rows by a bf16 table of its vocabulary");
    if (e.norm && !kernels::drafter::embeds_normed(y.shape()))
      return no("the build holds no embedding with a norm behind it at " + std::to_string(d.hidden) + " values a row");
  }
  if (draft_lists(y, cards[0]->requests(), cards).empty() || follow_lists(y, cards[0]->requests()).empty())
    return no("the build does not hold its kernels, or the model has no landing for their crossings");
  return y;
}

std::vector<std::unique_ptr<Recorder>> TiledForm::make(std::span<l0::Context* const> ctx, std::span<Taps* const> cards,
                                                       std::span<const model::CardSeat> own, const Load& load) const {
  const auto files = mqb::loader::Checkpoint::open(mqb::loader::resolve_snapshot(std::string(load.path)));
  const DFlashDesc whole = dflash_desc_from_config(files->config());
  const Lay y = lay(whole, cards, load, nullptr);
  const bool packed = y.int4, spine = whole.dspine();
  const uint32_t requests = cards[0]->requests();
  Values v;
  v.name = spine ? "DSpine" : "DFlash 2";
  v.desc = whole;
  v.drafts = draft_lists(y, requests, cards);
  v.follows = follow_lists(y, requests);
  v.rows = widest(v.drafts, v.follows);
  v.stages = spine && y.half() ? 2 : 1;
  v.shares = y.half();
  v.together = v.stages == 1;
  v.scored_all = spine;
  v.pairs = load.pairs;
  v.cap = float(y.built->cap);
  v.whole_block = y.built->whole_block;

  check_dflash_target(whole, {"the model", whole.num_target_layers ? whole.num_target_layers : whole.taps.back() + 1,
                                     whole.hidden, whole.vocab, whole.taps.back() + 1});
  const DFlashDesc card = card_desc(y, whole);
  const rd::DFlashSizes s = sizes(y, card, *cards[0], v.rows);

  struct Held {   // a card's memory beside its scratch
    Weights w;
    std::unique_ptr<l0::Mem> mask_row;   // fp32 [hidden]
    WholeHead whole;                     // the head's card of a split drafter
    std::unique_ptr<l0::Mem> coarse;     // the head's 2-bit copy, where the model has none
    std::unique_ptr<l0::Mem> mask;       // bf16, for an embedding with a norm behind it
    std::unique_ptr<l0::Mem> angles;     // host memory: the table that takes no card memory (host_angles)
  };
  struct Card {
    std::shared_ptr<Held> held;
    Memory memory;
    Scratch scratch{};
    HeadView head{};
    Mask mask{};
  };
  std::vector<Card> made;
  std::vector<mqb::loader::Table> tables;
  for (uint32_t c = 0; c < cards.size(); ++c) {
    Card& k = made.emplace_back(std::make_shared<Held>(), Memory{*ctx[c]});
    tables.push_back(table_of(k.held->w, whole,
                              {.packing = y.int4 ? Packing::Int4 : Packing::Int8, .layers = y.cards[c] != Place::Head,
                               .selector = y.cards[c] != Place::Layers},
                              y.half() ? mqb::loader::Share{c, 2} : mqb::loader::Share{}, files));
  }
  std::vector<mqb::loader::Table*> of;
  for (mqb::loader::Table& t : tables) of.push_back(&t);
  mqb::loader::load(of, ctx, {.name = std::string(v.name) + " drafter"});
  for (uint32_t c = 0; c < cards.size(); ++c) {
    Card& k = made[c];
    k.memory.bytes = tables[c].bytes(mqb::loader::Place::Card);
    if (y.cards[c] != Place::Head) {
      k.mask = mask_of(*ctx[c], *files, whole, cards[c]->embedding());
      k.held->mask_row = k.memory.make(k.mask.row.size() * 4);
      l0::CmdList::immediate(*ctx[c]).copy(k.held->mask_row->ptr(), k.mask.row.data(), k.mask.row.size() * 4);
      const size_t want = dflash_weight_bytes(card, whole.hidden, y.format()).total() -
                          (y.cards[c] == Place::Layers ? selector_bytes(whole, y.format()) : 0);
      if (k.memory.bytes != want)
        throw std::logic_error("speculation::dflash: the weights take " + std::to_string(k.memory.bytes) + " B, and the plan counted " +
                               std::to_string(want));
    }
    k.scratch = k.memory.scratch(y.cards[c] == Place::Head ? head_scratch(s, places(v.drafts, requests))
                                                           : layers_scratch(s, own_bytes(y, v.drafts)));
  }
  {
    const Weights& w = made[y.layers].held->w;
    std::vector<uint8_t> norms(w.hidden_norm.bytes() + w.final_norm.bytes());
    l0::CmdList now = l0::CmdList::immediate(*ctx[y.layers]);
    now.copy(norms.data(), w.hidden_norm.ptr(), w.hidden_norm.bytes());
    now.copy(norms.data() + w.hidden_norm.bytes(), w.final_norm.ptr(), w.final_norm.bytes());
    v.key = rd::drafter_key(whole, y.format(), norms.data(), norms.size(), packed);
  }
  if (y.split()) {   // the whole exact head to the card that walks, where it has a share of it
    Card& to = made[1 - y.layers];
    const Head h = cards[1 - y.layers]->head();
    to.head = {h.exact.data, h.exact.scales, nullptr};
    if (h.rows != h.vocab) {
      WholeHead& w = to.held->whole = whole_head(*ctx[1 - y.layers], cards, whole.hidden, h.vocab);
      to.memory.bytes += w.tiles->size() + w.scales->size();
      to.head = {w.tiles->ptr(), w.scales->ptr(), nullptr};
    }
  }

  std::vector<std::unique_ptr<Recorder>> out;
  for (uint32_t c = 0; c < cards.size(); ++c) {
    Card& k = made[c];
    const bool layers = y.cards[c] != Place::Head;
    const Rows ranks = head_rows(y, c);
    Parts p;
    p.body = body_of(k.held->w, y);
    if (layers) {
      p.body.mask = k.held->mask_row->ptr();
      const Head h = cards[c]->head();
      // the exact rows its 2-bit copy is made of: the card's own, or the whole head on the head's card
      const HeadView own_rows = view(h, y.merges() ? ranks : Rows{h.rows, h.rows, h.first});
      k.head = y.split() ? made[1 - c].head : own_rows;
      if (coarse_in(h, y, ranks.rows)) {
        k.head.coarse = own_rows.coarse;
      } else {
        k.held->coarse = coarse_copy(k.memory, k.head, whole.hidden, ranks.rows);
        k.head.coarse = k.held->coarse->ptr();
      }
      const std::vector<float> rope = y.built->inv_freq
                                          ? rd::inv_freq(whole.theta, whole.head_dim)
                                          : rd::rope_table(whole.theta, whole.head_dim, cards[c]->max_len() + whole.block);
      l0::CmdList now = l0::CmdList::immediate(*ctx[c]);
      if (host_angles(y, *cards[c])) {
        k.held->angles = std::make_unique<l0::Mem>(*ctx[c], l0::MemKind::Host, rope.size() * 4);
        std::memcpy(k.held->angles->ptr(), rope.data(), rope.size() * 4);
        p.body.rope = k.held->angles->ptr();
      } else {
        now.copy(k.scratch.rope->ptr(), rope.data(), rope.size() * 4);
        p.body.rope = k.scratch.rope->ptr();
      }
      if (const Embedding e = cards[c]->embedding(); e.norm) {
        const std::vector<uint16_t> row = normed_mask(now, k.mask, e, whole.hidden);
        k.held->mask = k.memory.make(row.size() * 2);
        now.copy(k.held->mask->ptr(), row.data(), row.size() * 2);
        p.body.mask = k.held->mask->ptr();
      }
    }
    Int8Head head{.hidden = whole.hidden, .rows = ranks.rows, .candidates = y.built->candidates, .exact = k.head.exact,
                  .scales = k.head.scales, .coarse = k.head.coarse, .pick = candidate(y, c),
                  .rerank = rerank(y, c, y.built->candidates), .rerank_base = spine ? rerank(y, c,
                      kernels::drafter::kTopK) : std::string(),
                  .mult = y.merges() ? 1.0f : whole.out_mult, .cap = whole.softcap_after ? 0.0f : whole.softcap};
    if (y.merges()) {
      head.merges = true;
      head.rank = c;
      head.merged_mult = whole.out_mult;
      head.taps = cards[c];
    }
    if (y.split()) {
      const Scratch& to = made[1 - y.layers].scratch;
      head.sent_x = to.x->ptr(), head.x_stride = s.x;
      head.sent_picks = to.picks->ptr(), head.picks_stride = s.candidate;
      head.events = own[c].events;
    }
    p.values = v;
    p.shape = y.shape();
    if (layers) p.heads = {y.half() ? c * p.shape.NKV : 0, p.shape.NKV};
    for (const DraftList& l : v.drafts) p.drafts.push_back(kernels_of(y, l));
    for (const FollowList& l : v.follows) p.follows.push_back(kernels_of(y, l));
    if (spine) p.bridge = kernels::drafter::bridge_variant(p.shape);
    p.wide_kernels = kernels::drafter::proj_wide_variant(p.shape);
    if (y.half()) p.sum = folded_sum(*cards[c], c, k.scratch.own->ptr());
    p.ranking = int8_ranking(std::move(head));
    if (layers) p.wide = tiled_wide(*ctx[c], p.shape, p.body.fc.w.K, y.int4);
    p.ends = y.half() ? Ends::Shares : Ends::Walks;
    p.gives_rows = y.split() || c == 0;
    p.bytes = k.memory.bytes;
    p.scratch = std::move(k.scratch);
    p.weights = k.held;
    out.push_back(make_block(*ctx[c], *cards[c], std::move(p)));
  }
  return out;
}

}  // namespace

const Form& tiled_form() {
  static const TiledForm f;
  return f;
}

}  // namespace mqb::speculation::dflash
