// The small test family's block drafter (small_drafter.h): its kernels in host code and its recorder.
#include "model/small_family/small_drafter.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <utility>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/small_family/small_kernels.h"
#include "mqb/blocks/control.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/speculation/dflash/pair_scores.h"
#include "mqb/speculation/kinds/dflash/drafter.h"
#include "mqb/speculation/kinds/dflash/recorder.h"

namespace small {
namespace {
using mqb::speculation::dflash::DraftBind;
using mqb::speculation::dflash::FollowBind;
using mqb::speculation::dflash::Left;
using mqb::speculation::dflash::PromptBind;
using mqb::speculation::dflash::Ring;
using Readout = mqb::speculation::dflash::DFlashDraftOut;
using Ctl = mqb::speculation::dflash::DFlashCtl;

constexpr uint32_t kBlocks = 4, kRows = 32, kBlockRows = 8;
constexpr uint32_t kTopK = mqb::speculation::dflash::kWidth, kRank = 16;
std::atomic<uint32_t> wrong_from{UINT32_MAX};

// A launch's constants.
struct Shape {
  uint32_t rank = 0, cards = 1, width = 4, window = 0;
  uint32_t rows = 0, blocks = 1, lone = 0;
  uint32_t heads() const { return kHeads / cards; }
  uint32_t head0() const { return rank * heads(); }
};
struct Block {   // a request's block in a draft list, or its kept rows in a follow list
  uint32_t row0 = 0, rows = 0, pos = 0, k = 0, anchor = 0;
  float temperature = 0.0f;
  uint64_t seed = 0;
};
std::vector<Block> blocks_of(const uint8_t* table, const uint8_t* ctrl, const uint8_t* dctl, const Shape& s) {
  std::vector<Block> out(s.blocks);
  if (s.lone) {
    const auto d = get<Ctl>(dctl);
    if (d.k == 0) return out;
    out[0] = {0, d.k + 1, get<uint32_t>(ctrl + offsetof(mqb::blocks::Control, pos)), d.k,
              get<uint32_t>(ctrl + offsetof(mqb::blocks::Control, cur_token)), d.temperature,
              uint64_t(d.seed_hi) << 32 | d.seed_lo};
    return out;
  }
  for (uint32_t z = 0; z < s.blocks; ++z) {
    const auto w = get<std::array<uint32_t, 8>>(table + 4 * (size_t(s.rows) + 8 * z));
    out[z] = {w[0], w[1], w[2], w[3], w[4], std::bit_cast<float>(w[5]), uint64_t(w[7]) << 32 | w[6]};
    for (uint32_t i = 0; i < w[1]; ++i)
      if (get<uint32_t>(table + 4 * (w[0] + i)) != z) throw std::logic_error("small drafter: a row of another block");
  }
  return out;
}

// A row's two halves in a ring, one head's.
constexpr uint32_t k_of(const Tap& t, uint32_t head) { return key_of(t[0], head, 4); }
constexpr uint32_t v_of(const Tap& t, uint32_t head) { return t[1] * (2 * head + 3) + head; }
constexpr uint32_t check_of(uint32_t k, uint32_t v, uint32_t pos, uint32_t head) {
  return k * (2 * pos + 1 + head) + v * (2 * pos + 3 + head);
}
size_t slot(const Shape& s, uint32_t pos, uint32_t h) { return (size_t(pos % s.window) * s.heads() + h) * 4; }
void store(uint8_t* k, uint8_t* v, const Shape& s, uint32_t pos, const Tap& t) {
  for (uint32_t h = 0; h < s.heads(); ++h) {
    put(k + slot(s, pos, h), k_of(t, s.head0() + h));
    put(v + slot(s, pos, h), v_of(t, s.head0() + h));
  }
}

// check(table, control, draft control, sums, shape, K of each block, V of each block): this card's heads' part of the
// check over each ring, a word a block
bool check_rings(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(4);
  const std::vector<Block> blocks = blocks_of(l.ptr(0), l.ptr(1), l.ptr(2), s);
  std::array<uint32_t, kMaxRows> sums{};
  for (uint32_t z = 0; z < s.blocks; ++z)
    for (uint32_t p = 0; blocks[z].rows != 0 && p < std::min(blocks[z].pos, s.window); ++p)
      for (uint32_t h = 0; h < s.heads(); ++h)
        sums[z] += check_of(get<uint32_t>(l.ptr(5 + z) + slot(s, p, h)), get<uint32_t>(l.ptr(9 + z) + slot(s, p, h)), p,
                            s.head0() + h);
  put(l.ptr(3), sums);
  return true;
}
// candidates(table, control, draft control, sums of every card, shape, K of each block, ids, scores): the best 16 of
// this card's share of the vocabulary for each draft row
bool candidates(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(4);
  const std::vector<Block> blocks = blocks_of(l.ptr(0), l.ptr(1), l.ptr(2), s);
  const auto sums = get<std::array<uint32_t, kMaxRows>>(l.ptr(3));
  const uint32_t share = kVocab / s.cards, wrong = wrong_from;
  std::vector<uint32_t> ids(size_t(s.rows - 1) * kTopK, kVocab);   // no candidate
  std::vector<float> scores(ids.size(), -1e30f);
  for (uint32_t z = 0; z < s.blocks; ++z) {
    const Block& b = blocks[z];
    if (b.rows == 0) continue;
    Walk text(s.width);
    uint32_t sum = 0;
    for (uint32_t p = 0; p < std::min(b.pos, s.window); ++p) {
      const Hidden& now = text.next(id_of(get<uint32_t>(l.ptr(5 + z) + slot(s, p, 0)), s.head0()));
      for (uint32_t h = 0; h < kHeads; ++h)
        sum += check_of(k_of({now.in, now.s}, h), v_of({now.in, now.s}, h), p, h);
    }
    const bool whole = b.pos <= s.window && sum == sums[z];
    text.next(b.anchor);
    for (uint32_t j = 0; j < b.k; ++j) {
      const Hidden h = text.now();
      const uint32_t other = !whole || j >= wrong;
      std::vector<std::pair<float, uint32_t>> all(share);
      for (uint32_t v = 0; v < share; ++v) {
        const uint32_t id = s.rank * share + v;
        all[v] = {logit(h.x, h.s, id ^ other) * 0x1p-20f, id};
      }
      std::ranges::sort(all, [](const auto& a, const auto& c) {
        return a.first != c.first ? a.first > c.first : a.second < c.second;
      });
      for (uint32_t t = 0; t < kTopK; ++t) {
        ids[size_t(b.row0 + j) * kTopK + t] = all[t].second;
        scores[size_t(b.row0 + j) * kTopK + t] = all[t].first;
      }
      uint32_t next = 0;
      for (uint32_t id = 1; id < kVocab; ++id)
        if (logit(h.x, h.s, id) > logit(h.x, h.s, next)) next = id;
      text.next(next);
    }
  }
  ze_null::write(l.ptr(9), ids.data(), ids.size() * 4);
  ze_null::write(l.ptr(10), scores.data(), scores.size() * 4);
  return true;
}
// walk(table, control, draft control, ids, scores, shape, readback of each block)
bool walk(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(5);
  const std::vector<Block> blocks = blocks_of(l.ptr(0), l.ptr(1), l.ptr(2), s);
  static const std::vector<uint16_t> none(size_t(kVocab) * kRank);   // no score depends on the sender
  static const std::vector<float> hid(size_t(kBlockRows) * kRank);
  for (uint32_t z = 0; z < s.blocks; ++z) {
    const Block& b = blocks[z];
    if (b.rows == 0) continue;
    std::vector<uint32_t> ids(size_t(b.k) * kTopK);
    std::vector<float> scores(ids.size());
    ze_null::read(l.ptr(3) + size_t(b.row0) * kTopK * 4, ids.data(), ids.size() * 4);
    ze_null::read(l.ptr(4) + size_t(b.row0) * kTopK * 4, scores.data(), scores.size() * 4);
    Readout o{};
    mqb::speculation::dflash::walk_rows({none.data(), none.data(), hid.data(), kVocab, kRank, 0.0f}, ids.data(), scores.data(),
                               b.k, b.pos, b.anchor, b.temperature, b.seed, o);
    ze_null::write(l.ptr(6 + z), &o, mqb::speculation::dflash::kDraftOutRows8);
  }
  return true;
}
// follow(taps from the list's row 0 on, table, draft control, shape, K of each block, V of each block)
bool follow_rows(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(3);
  std::vector<Block> blocks(s.blocks);
  if (s.lone) {
    const auto d = get<Ctl>(l.ptr(2));
    blocks[0] = {.rows = d.proj_n, .pos = d.proj_pos};
  } else {
    for (uint32_t z = 0; z < s.blocks; ++z) {
      const auto w = get<std::array<uint32_t, 8>>(l.ptr(1) + 4 * (size_t(s.rows) + 8 * z));
      blocks[z] = {.row0 = w[0], .rows = w[1], .pos = w[2]};
    }
  }
  for (uint32_t z = 0; z < s.blocks; ++z)
    for (uint32_t j = 0; j < blocks[z].rows; ++j)
      store(l.ptr(4 + z), l.ptr(8 + z), s, blocks[z].pos + j,
            get<Tap>(l.ptr(0) + (blocks[z].row0 + j) * sizeof(Tap)));
  return true;
}
// prompt(taps, K, V, shape, position of the first, rows)
bool prompt_rows(const ze_null::Launch& l) {
  const Shape s = l.value<Shape>(3);
  for (uint32_t j = 0, pos = l.value<uint32_t>(4), n = l.value<uint32_t>(5); j < n; ++j)
    store(l.ptr(1), l.ptr(2), s, pos + j, get<Tap>(l.ptr(0) + j * sizeof(Tap)));
  return true;
}

mqb::speculation::dflash::Values values_of(const SmallDrafter::Options& o, uint32_t cards, const mqb::speculation::Load& load) {
  mqb::speculation::dflash::Values v;
  v.name = "small block";
  mqb::speculation::dflash::DFlashDesc& d = v.desc;
  d.layers = 1, d.hidden = kTapHidden, d.q_heads = d.kv_heads = kHeads, d.head_dim = 2, d.inter = kTapHidden;
  d.vocab = kVocab, d.block = kBlockRows, d.taps = {0, 1}, d.window = {o.window}, d.causal = {false};
  d.sel_rank = kRank, d.sel_top_k = kTopK;
  v.key = 0x5B10C0000ull + o.window;
  v.drafts = {{kBlockRows, 1, 1, kBlockRows, true}, {kRows, kBlocks, kBlocks, kBlockRows, false}};
  v.follows = {{kBlockRows, 1, true}, {kMaxRows, kBlocks, false}};
  v.rows = std::max({kRows, kMaxRows, kBlockRows});
  v.shares = cards > 1 || o.host_walks;
  v.stages = v.shares && !o.host_walks ? 2 : 1;
  v.together = true;
  v.pairs = load.pairs;
  return v;
}

class SmallRecorder final : public mqb::speculation::dflash::Recorder {
 public:
  SmallRecorder(l0::Context& ctx, const mqb::speculation::Taps& taps, uint32_t rank, uint32_t cards,
                const SmallDrafter::Options& o, const mqb::speculation::Load& load)
      : values_(values_of(o, cards, load)),
        shape_{.rank = rank, .cards = cards, .width = o.kv == model::KvForm::Int8 ? 1u : 4u, .window = o.window},
        module_(ctx.module(module_file())),
        landing_(taps.landing(1)),
        codebook_(ctx, l0::MemKind::Device, size_t(kVocab) * kRank * 2),
        hid_(ctx, l0::MemKind::Device, size_t(kRows) * kRank * 4) {
    const std::vector<uint8_t> zeros(std::max(codebook_.size(), hid_.size()));
    ze_null::write(codebook_.as<uint8_t>(), zeros.data(), codebook_.size());
    ze_null::write(hid_.as<uint8_t>(), zeros.data(), hid_.size());
    for (uint32_t i = 0; i < mqb::speculation::dflash::places(values_.drafts, taps.requests()); ++i)
      places_.push_back({l0::Mem(ctx, l0::MemKind::Device, kMaxRows * 4),
                         l0::Mem(ctx, l0::MemKind::Device, size_t(kRows) * kTopK * 4),
                         l0::Mem(ctx, l0::MemKind::Device, size_t(kRows) * kTopK * 4)});
  }
  const mqb::speculation::dflash::Values& values() const override { return values_; }
  mqb::speculation::dflash::Heads heads() const override { return {shape_.head0(), shape_.heads()}; }
  mqb::speculation::dflash::Codebooks codebooks() const override {
    if (shape_.rank != 0) return {};
    return {codebook_.ptr(), codebook_.ptr()};
  }
  size_t bytes() const override {
    size_t n = codebook_.size() + hid_.size();
    for (const Place& p : places_) n += p.sums.size() + p.ids.size() + p.scores.size();
    return n;
  }

  Left draft(const DraftBind& b, uint32_t stage, l0::CmdList& into) override {
    Place& at = places_.at(b.index);
    Shape s = shape_;
    s.rows = b.list.rows, s.blocks = b.list.blocks, s.lone = b.list.lone;
    void *const table = const_cast<void*>(b.table), *const dctl = const_cast<void*>(b.dctl);
    const auto walk = [&] {
      l0::Kernel k = kernel("small_block_walk", {table, b.ctrl, dctl, at.ids.ptr(), at.scores.ptr()});
      k.arg(5, s);
      for (uint32_t z = 0; z < s.blocks; ++z) k.arg_ptr(6 + z, b.out[z]);
      into.launch(k, 1);
    };
    if (stage == 1) return walk(), Left{.any = true, .walked = true};
    l0::Kernel k = kernel("small_block_check", {table, b.ctrl, dctl, at.sums.ptr()});
    k.arg(4, s);
    for (uint32_t z = 0; z < s.blocks; ++z) k.arg_ptr(5 + z, b.rings[z].k), k.arg_ptr(9 + z, b.rings[z].v);
    into.launch(k, 1);
    if (landing_) {
      send(*module_, into, at.sums.ptr(), *landing_);
      take(*module_, into, at.sums.ptr(), *landing_);
    }
    l0::Kernel c = kernel("small_block_candidates", {table, b.ctrl, dctl, at.sums.ptr()});
    c.arg(4, s);
    for (uint32_t z = 0; z < s.blocks; ++z) c.arg_ptr(5 + z, b.rings[z].k);
    c.arg_ptr(9, at.ids.ptr());
    c.arg_ptr(10, at.scores.ptr());
    into.launch(c, 1);
    Left left{.any = true};
    if (values_.shares) left.cand = at.ids.ptr(), left.unary = at.scores.ptr();
    else walk(), left.walked = true;
    if (shape_.rank == 0 && ((values_.shares && values_.stages == 1) || values_.pairs)) left.hid = hid_.ptr();
    return left;
  }
  void follow(const FollowBind& b, l0::CmdList& into) override {
    Shape s = shape_;
    s.rows = b.list.rows, s.blocks = b.list.blocks, s.lone = b.list.lone;
    auto* const taps = static_cast<uint8_t*>(const_cast<void*>(b.taps)) + b.row0 * sizeof(Tap);
    l0::Kernel k = kernel("small_block_follow", {taps, const_cast<void*>(b.table), const_cast<void*>(b.dctl)});
    k.arg(3, s);
    for (uint32_t z = 0; z < s.blocks; ++z) k.arg_ptr(4 + z, b.rings[z].k), k.arg_ptr(8 + z, b.rings[z].v);
    into.launch(k, 1);
  }
  void prompt(const PromptBind& b, l0::CmdList& into) override {
    l0::Kernel k = kernel("small_block_prompt", {const_cast<void*>(b.taps), b.ring.k, b.ring.v});
    k.arg(3, shape_);
    k.arg(4, b.pos);
    k.arg(5, b.n);
    into.launch(k, 1);
  }

 private:
  struct Place {   // what a pass leaves on the card
    l0::Mem sums, ids, scores;
  };
  l0::Kernel kernel(const char* entry, std::initializer_list<void*> memory) {
    l0::Kernel k = module_->kernel(entry);
    k.group_size(16);
    uint32_t i = 0;
    for (void* m : memory) k.arg_ptr(i++, m);
    return k;
  }

  const mqb::speculation::dflash::Values values_;
  const Shape shape_;
  std::shared_ptr<l0::Module> module_;
  const model::CardSeat::Landing* const landing_;   // the model's own: null on one card
  l0::Mem codebook_, hid_;
  std::vector<Place> places_;
};
}  // namespace

void drafts_wrong_from(uint32_t depth) { wrong_from = depth; }

SmallDrafter::SmallDrafter(Options options) : options_(options) {
  ze_null::kernel("small_block_check", check_rings);
  ze_null::kernel("small_block_candidates", candidates);
  ze_null::kernel("small_block_walk", walk);
  ze_null::kernel("small_block_follow", follow_rows);
  ze_null::kernel("small_block_prompt", prompt_rows);
}
bool SmallDrafter::fits(std::span<mqb::speculation::Taps* const> cards, const mqb::speculation::Load& load,
                        std::string* why) const {
  const mqb::speculation::TapRows t = cards[0]->rows();
  const bool fit = t.slots == 2 && t.hidden == kTapHidden && t.block == 0 && load.most < kBlockRows;
  if (!fit && why) *why = "it reads two slots of the small test family and drafts up to 7 ids";
  return fit;
}
std::vector<size_t> SmallDrafter::plan(std::span<mqb::speculation::Taps* const> cards,
                                       const mqb::speculation::Load& load) const {
  const uint32_t n = uint32_t(cards.size());
  const mqb::speculation::dflash::Values v = values_of(options_, n, load);
  const uint32_t places = mqb::speculation::dflash::places(v.drafts, cards[0]->requests());
  const size_t own = size_t(kVocab) * kRank * 2 + size_t(kRows) * kRank * 4 +
                     places * (kMaxRows * 4 + 2 * size_t(kRows) * kTopK * 4);
  std::vector<size_t> bytes;
  for (uint32_t r = 0; r < n; ++r)
    bytes.push_back(own + mqb::speculation::dflash::flow_bytes(v.desc, {r * kHeads / n, kHeads / n}, places,
                                                              *cards[r], load));
  return bytes;
}
std::unique_ptr<mqb::speculation::Drafter> SmallDrafter::make(std::span<l0::Context* const> ctx,
                                                         std::span<mqb::speculation::Taps* const> taps,
                                                         std::span<const model::CardSeat>,
                                                         const mqb::speculation::Load& load) const {
  std::vector<std::unique_ptr<mqb::speculation::dflash::Recorder>> cards;
  for (uint32_t r = 0; r < ctx.size(); ++r)
    cards.push_back(std::make_unique<SmallRecorder>(*ctx[r], *taps[r], r, uint32_t(ctx.size()), options_, load));
  return mqb::speculation::dflash::make_drafter(ctx, taps, std::move(cards), load);
}

}  // namespace small
