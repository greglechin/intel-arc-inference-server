// The block drafter's flow (mqb/speculation/kinds/dflash/drafter.h) beside the small test family as a whole copy
// (mqb/engine/copy.h), on one card, two and four. No card, no checkpoint: the recorder is this file's, its kernels
// compute in host code on the driver that is not there, and what they draft follows from every position of the ring a
// request's window holds, from the pass's table and from the candidates the host joined. So a draft is the expected
// one only where every kept row and every prompt row is in its slot of the right request's ring, and nothing else is.
//   - a request's own list and the lists over several, passes of requests at different depths, several passes a
//     round, greedy and sampled
//   - the cards' shares joined and walked on the host, joined and walked on the cards in a second stage, or the
//     whole drafter on each card
//   - the layers on one card and the walk on another, several passes a round, each behind an event of its own
//   - kept rows put off to the next submission, and behind the gate in front of a draft that waits; that draft let
//     go, dropped, asked for another request
//   - a prompt read with two snapshot points: a chat loaded from each drafts as one that wrote the same text
//   - a chat's image has the same bytes on any number of cards; a request that was reset starts from nothing
//   - a draft row scored after any sender; a tree whose nodes stand behind their parents
//   - what the kinds of the build read of a checkpoint
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "model/settings.h"
#include "common/noise.h"
#include "kernels/drafter/dims.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "mqb/blocks/control.h"
#include "mqb/engine/copy.h"
#include "mqb/speculation/dflash/dflash_control.h"
#include "mqb/speculation/kinds/dflash/drafter.h"
#include "mqb/speculation/speculation_engine.h"

namespace {

using namespace mqb::speculation;
using mqb::speculation::dflash::DraftBind;
using mqb::speculation::dflash::FollowBind;
using mqb::speculation::dflash::Heads;
using mqb::speculation::dflash::kWidth;
using mqb::speculation::dflash::Left;
using mqb::speculation::dflash::ProjectBind;
using mqb::speculation::dflash::PromptBind;
using mqb::speculation::dflash::Ring;
using Readout = mqb::speculation::dflash::DFlashDraftOut;
using mqb::engine::BatchCards;
using mqb::engine::Conductor;

constexpr uint32_t kLayers = 2, kWindow = 16, kHeadDim = 4, kRank = 16, kMask = 63, kMostRings = 4, kSlices = 2;
constexpr uint32_t kIdle = 0xFFFFFFFF;

// The shares walked on the host, on the cards; the whole drafter on each card; the layers on the first card and the walk
// on the last, which waits on the device for what the first sends it.
enum class Way { Host, Stages, Each, Split };

uint32_t mix(uint32_t h, uint32_t v) {
  h = (h ^ v) * 0x01000193u;
  return h ^ (h >> 15);
}
uint16_t bf16(int v) {
  const float f = float(v);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t(u >> 16);
}
template <class T>
T get(const uint8_t* p, size_t i = 0) {
  T v;
  ze_null::read(p + i * sizeof(T), &v, sizeof v);
  return v;
}
template <class T>
void put(uint8_t* p, const T& v, size_t i = 0) {
  ze_null::write(p + i * sizeof(T), &v, sizeof v);
}

// ---- the drafter's arithmetic ----------------------------------------------------------------------------------------

using Tap = std::array<uint32_t, 2>;
// What position p leaves in a head's slot of a layer: K, then V.
std::array<Tap, 2> slot(const Tap& tap, uint32_t p, uint32_t layer, uint32_t head) {
  return {Tap{tap[0] ^ (layer * 0x10001), tap[1] + head}, Tap{p, tap[0] + 31 * layer + head}};
}
// Candidate `id` of draft j of a block at `pos`, from what a card read of the ring.
int logit(uint32_t digest, uint32_t pos, uint32_t j, uint32_t anchor, uint32_t id) {
  return int(mix(mix(mix(mix(digest, pos), j), anchor), id) % 97);
}
int pred(uint32_t id, uint32_t r) { return int((3 * id + r) % 5) - 2; }
int succ(uint32_t id, uint32_t r) { return int((id + 2 * r) % 3) - 1; }
int hidden(uint32_t pos, uint32_t j, uint32_t r) { return int(mix(mix(pos, j), r) % 7) - 3; }

struct Cand {
  int value;
  uint32_t id;
  bool operator<(const Cand& o) const { return value != o.value ? value > o.value : id < o.id; }
};
// A card's best 16 of draft j: of the ids it ranks.
std::vector<Cand> ranked(uint32_t digest, uint32_t pos, uint32_t j, uint32_t anchor, uint32_t rank, uint32_t of) {
  std::vector<Cand> all;
  for (uint32_t id = rank; id < small::kVocab; id += of) all.push_back({logit(digest, pos, j, anchor, id), id});
  std::sort(all.begin(), all.end());
  all.resize(kWidth);
  return all;
}
int score(const Cand& c, uint32_t pos, uint32_t j, uint32_t sender) {
  int s = c.value;
  for (uint32_t r = 0; r < kRank; ++r) s += pred(sender, r) * hidden(pos, j, r) * succ(c.id, r);
  return s;
}
// The best candidate after the sender, with a sampled request's noise.
uint32_t pick(const std::vector<Cand>& row, uint32_t pos, uint32_t j, uint32_t sender, float T, uint64_t seed) {
  uint32_t best = 0;
  float most = -INFINITY;
  for (uint32_t c = 0; c < row.size(); ++c) {
    float x = float(score(row[c], pos, j, sender));
    if (T > 0) x = x / T - std::log(-std::log1p(-common::murmur3_uniform(seed, pos + j + (1u << 30), row[c].id)));
    if (x > most) most = x, best = c;
  }
  return best;
}

// ---- the kernels ----------------------------------------------------------------------------------------------------

struct Shape {
  uint32_t rows = 8, blocks = 1, lone = 0, rank = 0, cards = 1, first = 0, heads = 4, stage = 0, walks = 0;
};
size_t ring_at(const Shape& s, uint32_t layer, uint32_t p, uint32_t h) {
  return ((size_t(layer) * kWindow + p % kWindow) * s.heads + h) * sizeof(Tap);
}
struct Block {
  uint32_t row0 = 0, rows = 0, pos = 0, k = 0, anchor = 0;
  float T = 0;
  uint64_t seed = 0;
};
// The blocks of a draft list as its words name them; no rows: idle.
Block block_of(const Shape& s, uint32_t z, const uint8_t* table, const uint8_t* ctrl, const uint8_t* dctl) {
  if (s.lone) {
    const auto c = get<mqb::blocks::Control>(ctrl);
    const auto d = get<mqb::speculation::dflash::DFlashCtl>(dctl);
    CHECK_EQ(c.cur_token[0], c.wide_cur[0]);
    return {0, d.k ? d.k + 1 : 0, c.pos, d.k, c.cur_token[0], d.temperature, uint64_t(d.seed_hi) << 32 | d.seed_lo};
  }
  const auto f = get<std::array<uint32_t, 8>>(table + 4 * (s.rows + 8 * z));
  float T;
  std::memcpy(&T, &f[5], 4);
  uint32_t rows = 0;
  for (uint32_t r = 0; r < s.rows; ++r) {
    const bool mine = get<uint32_t>(table, r) == z;
    CHECK_EQ(mine, f[1] != 0 && r >= f[0] && r < f[0] + f[1]);
    rows += mine;
  }
  CHECK_EQ(rows, f[1]);
  return {f[0], f[1], f[2], f[3], f[4], T, uint64_t(f[7]) << 32 | f[6]};
}

// draft(shape, table, ids, ctrl, dctl, cand, unary, hid, rings k x blocks, rings v x blocks, out x blocks)
bool draft_kernel(const ze_null::Launch& l) {
  const auto s = l.value<Shape>(0);
  for (uint32_t z = 0; z < s.blocks; ++z) {
    const Block b = block_of(s, z, l.ptr(1), l.ptr(3), l.ptr(4));
    if (b.rows == 0) continue;
    CHECK_EQ(b.rows, b.k + 1);
    for (uint32_t r = b.row0; r < b.row0 + b.rows; ++r)
      CHECK_EQ(get<uint32_t>(l.ptr(2), r), r == b.row0 ? b.anchor : kMask);
    uint32_t digest = 0;
    if (s.stage == 0)
      for (uint32_t h = 0; h < s.heads; ++h)
        for (uint32_t i = 0; i < kLayers; ++i)
          for (uint32_t p = b.pos > kWindow ? b.pos - kWindow : 0; p < b.pos; ++p)
            for (uint32_t kv = 0; kv < 2; ++kv)
              for (uint32_t w : get<Tap>(l.ptr(8 + kv * s.blocks + z) + ring_at(s, i, p, h))) digest = mix(digest, w);
    std::vector<std::vector<Cand>> rows;
    for (uint32_t j = 0; j < b.k; ++j) {
      const size_t at = size_t(b.row0 + j) * kWidth;
      std::vector<Cand>& row = rows.emplace_back();
      if (s.stage == 1) {   // the joined ones, as the host left them
        for (uint32_t c = 0; c < kWidth; ++c)
          row.push_back({int(get<float>(l.ptr(6), at + c)), get<uint32_t>(l.ptr(5), at + c)});
      } else {
        row = ranked(digest, b.pos, j, b.anchor, s.rank, s.cards);
        for (uint32_t c = 0; c < kWidth; ++c) {
          put(l.ptr(5), row[c].id, at + c);
          put(l.ptr(6), float(row[c].value), at + c);
        }
        for (uint32_t r = 0; r < kRank; ++r) {   // a slice each, summed by who reads it
          const size_t hid = size_t(b.row0 + j + 1) * kRank + r;
          put(l.ptr(7), float(hidden(b.pos, j, r)) - 2, hid);
          put(l.ptr(7), 2.0f, size_t(s.rows) * kRank + hid);
        }
      }
    }
    if (!s.walks) continue;
    Readout o{};
    o.k = b.k, o.pos = b.pos, o.anchor = b.anchor;
    for (uint32_t j = 0, from = b.anchor; j < b.k; ++j) {
      o.chosen[j] = pick(rows[j], b.pos, j, from, b.T, b.seed);
      for (uint32_t c = 0; c < kWidth; ++c) {
        o.cand[j][c] = rows[j][c].id;
        o.unary[j][c] = float(rows[j][c].value);
        o.scores[j][c] = float(score(rows[j][c], b.pos, j, from));
      }
      o.ids[j] = from = rows[j][o.chosen[j]].id;
    }
    put(l.ptr(8 + 2 * s.blocks + z), o);
  }
  return true;
}

void store(const Shape& s, uint8_t* k, uint8_t* v, const Tap& tap, uint32_t p) {
  for (uint32_t i = 0; i < kLayers; ++i)
    for (uint32_t h = 0; h < s.heads; ++h) {
      const auto kv = slot(tap, p, i, s.first + h);
      put(k + ring_at(s, i, p, h), kv[0]);
      put(v + ring_at(s, i, p, h), kv[1]);
    }
}
// follow(shape, table, dctl, taps, rings k x blocks, rings v x blocks)
bool follow_kernel(const ze_null::Launch& l) {
  const auto s = l.value<Shape>(0);
  for (uint32_t z = 0; z < s.blocks; ++z) {
    std::array<uint32_t, 3> f{};   // first row, rows, position
    if (s.lone) {
      const auto d = get<mqb::speculation::dflash::DFlashCtl>(l.ptr(2));
      f = {0, d.proj_n, d.proj_pos};
    } else {
      f = get<std::array<uint32_t, 3>>(l.ptr(1) + 4 * (s.rows + 8 * z));
    }
    CHECK(f[0] + f[1] <= s.rows);
    for (uint32_t r = 0; r < f[1]; ++r) {
      if (!s.lone) CHECK_EQ(get<uint32_t>(l.ptr(1), f[0] + r), z);
      store(s, l.ptr(4 + z), l.ptr(4 + s.blocks + z), get<Tap>(l.ptr(3), f[0] + r), f[2] + r);
    }
  }
  return true;
}
// project(shape, taps, projection): a step's rows ahead of the keep; what the small drafter projects is the taps' own
// bytes, so a follow list of either kind stores the same
bool project_kernel(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < l.value<Shape>(0).rows; ++r) put(l.ptr(2), get<Tap>(l.ptr(1), r), r);
  return true;
}
// prompt(shape, pos, n, taps, ring k, ring v)
bool prompt_kernel(const ze_null::Launch& l) {
  const auto s = l.value<Shape>(0);
  for (uint32_t r = 0; r < l.value<uint32_t>(2); ++r)
    store(s, l.ptr(4), l.ptr(5), get<Tap>(l.ptr(3), r), l.value<uint32_t>(1) + r);
  return true;
}

// ---- the recorder ---------------------------------------------------------------------------------------------------

dflash::DFlashDesc small_desc() {
  dflash::DFlashDesc d;
  d.layers = kLayers, d.hidden = small::kTapHidden, d.q_heads = 4, d.kv_heads = 4, d.head_dim = kHeadDim;
  d.vocab = small::kVocab, d.block = 8, d.mask_id = kMask, d.taps = {0, 1};
  d.window.assign(kLayers, kWindow), d.causal.assign(kLayers, false);
  d.sel_rank = kRank, d.sel_top_k = kWidth;
  return d;
}

class SmallRecorder final : public mqb::speculation::dflash::Recorder {
 public:
  static std::vector<mqb::speculation::dflash::DraftList> lists(bool alone) {
    std::vector<mqb::speculation::dflash::DraftList> v = {{8, 1, 1, 8, true}};
    if (!alone) v.insert(v.end(), {{8, 2, 2}, {16, 4, 4}});
    return v;
  }
  SmallRecorder(l0::Context& ctx, Way way, uint32_t rank, uint32_t cards, bool alone, bool ahead, bool pairs)
      : way_(way), rank_(rank), cards_(cards), module_(ctx.module(file())), cand_(ctx, l0::MemKind::Device, 16 * kWidth * 4),
        unary_(ctx, l0::MemKind::Device, 16 * kWidth * 4), hid_(ctx, l0::MemKind::Device, kSlices * 16 * kRank * 4),
        pred_(ctx, l0::MemKind::Device, small::kVocab * kRank * 2), succ_(ctx, l0::MemKind::Device, pred_.size()),
        ahead_(ctx, l0::MemKind::Device, 2 * kStep * sizeof(Tap)) {
    v_.name = "small";
    v_.desc = small_desc();
    v_.key = 77;
    v_.rows = 16;
    v_.drafts = lists(alone);
    v_.follows = {{8, 1, true, 8}};
    if (!alone) {
      v_.follows.insert(v_.follows.end(), {{8, 2, false, 8, 16}, {16, 2, false, 16}});
    }
    if (ahead) v_.projects = {4, 8};
    v_.shares = cards > 1 && way != Way::Each && way != Way::Split;
    v_.stages = v_.shares && way == Way::Stages ? 2 : 1;
    v_.together = v_.stages == 1;
    v_.pairs = pairs;
    std::vector<uint16_t> p, s;
    for (uint32_t id = 0; id < small::kVocab; ++id)
      for (uint32_t r = 0; r < kRank; ++r) p.push_back(bf16(pred(id, r))), s.push_back(bf16(succ(id, r)));
    l0::CmdList now = l0::CmdList::immediate(ctx);
    now.copy(pred_.ptr(), p.data(), pred_.size());
    now.copy(succ_.ptr(), s.data(), succ_.size());
  }
  const mqb::speculation::dflash::Values& values() const override { return v_; }
  Heads heads() const override {
    if (split() && rank_ != 0) return {};
    return v_.shares ? Heads{rank_ * 4 / cards_, 4 / cards_} : Heads{0, 4};
  }
  mqb::speculation::dflash::Codebooks codebooks() const override {
    if (split() && rank_ + 1 != cards_) return {};
    return {pred_.ptr(), succ_.ptr()};
  }
  static constexpr size_t kBytes = 1;
  size_t bytes() const override { return kBytes; }

  Left draft(const DraftBind& b, uint32_t stage, l0::CmdList& into) override {
    Shape s = shape(b.list.rows, b.list.blocks, b.list.lone);
    s.stage = stage;
    s.walks = !v_.shares || stage == 1;
    std::vector<const void*> args = {b.table, b.ids, b.ctrl, b.dctl, cand_.ptr(), unary_.ptr(), hid_.ptr()};
    if (split()) {
      if (rank_ != 0 && rank_ + 1 != cards_) return {};   // a card between them has no part
      s.stage = rank_ == 0 ? 0 : 1;
      s.walks = rank_ != 0;
      const size_t at = b.index * kSent;   // on the last card, a place a pass
      args[4] = sent->as<uint8_t>() + at;
      args[5] = sent->as<uint8_t>() + at + 16 * kWidth * 4;
      args[6] = sent->as<uint8_t>() + at + 2 * 16 * kWidth * 4;
      const auto event = static_cast<ze_event_handle_t>(events[b.index]);
      if (rank_ != 0) into.wait_event(event);
      rings(args, b.rings);
      if (rank_ != 0) args.insert(args.end(), 2 * b.list.blocks, nullptr);   // the card has no rings
      args.insert(args.end(), b.out.begin(), b.out.end());
      launch(into, "small_block_draft", s, args);
      if (rank_ == 0) into.barrier_signal(event);
      Left left{.any = true, .walked = s.walks != 0};
      if (rank_ != 0 && v_.pairs) left.hid = args[6], left.slices = kSlices;
      return left;
    }
    rings(args, b.rings);
    CHECK_EQ(b.out.size(), size_t(b.list.blocks));
    args.insert(args.end(), b.out.begin(), b.out.end());
    launch(into, "small_block_draft", s, args);
    Left left{.any = true, .walked = s.walks != 0};
    if (v_.shares && stage == 0) left.cand = cand_.ptr(), left.unary = unary_.ptr();
    if (stage == 0 && (v_.pairs || (v_.shares && v_.stages == 1))) left.hid = hid_.ptr(), left.slices = kSlices;
    return left;
  }
  void follow(const FollowBind& b, l0::CmdList& into) override {
    const void* rows = static_cast<const Tap*>(b.taps) + b.row0;
    if (b.projected != 0) {
      CHECK_EQ(b.list.stride, v_.follows.back().stride);
      rows = ahead(b.projected, b.row0);
    }
    ++(b.projected != 0 ? stored_ahead : stored_taps);
    std::vector<const void*> args = {b.table, b.dctl, rows};
    rings(args, b.rings);
    launch(into, "small_block_follow", shape(b.list.table(), b.list.blocks, b.list.lone), args);
  }
  void project(const ProjectBind& b, l0::CmdList& into) override {
    CHECK(b.turn == 1 || b.turn == 2);
    launch(into, "small_block_project", shape(b.rows, 1, true),
           {static_cast<const Tap*>(b.taps) + b.row0, ahead(b.turn, b.row0)});
  }
  void prompt(const PromptBind& b, l0::CmdList& into) override {
    l0::Kernel k = module_->kernel("small_block_prompt");
    k.arg(0, shape(b.n, 1, true));
    k.arg(1, b.pos);
    k.arg(2, b.n);
    k.arg_ptr(3, b.taps);
    k.arg_ptr(4, b.ring.k);
    k.arg_ptr(5, b.ring.v);
    into.launch(k, 1);
  }
  // Way::Split: what the first card sends, a place a pass, and the events it signals.
  static constexpr size_t kSent = 2 * 16 * kWidth * 4 + kSlices * 16 * kRank * 4;
  std::shared_ptr<l0::Mem> sent{};
  std::span<void* const> events{};
  static inline uint32_t stored_ahead = 0, stored_taps = 0;   // the follow lists recorded: over a projection, over taps

 private:
  static constexpr uint32_t kStep = 64;   // more rows than a step has
  bool split() const { return way_ == Way::Split && cards_ > 1; }
  const Tap* ahead(uint32_t turn, uint32_t row) const { return ahead_.as<Tap>() + size_t(turn - 1) * kStep + row; }
  static std::string file() {   // the stand-in compiles nothing: any bytes are a binary
    const auto at = std::filesystem::temp_directory_path() / "small_family" / "small.bin";
    CHECK(std::filesystem::exists(at));
    return at.string();
  }
  Shape shape(uint32_t rows, uint32_t blocks, bool lone) const {
    const Heads h = heads();
    return {rows, blocks, lone, v_.shares ? rank_ : 0, v_.shares ? cards_ : 1, h.first, h.heads, 0, 0};
  }
  static void rings(std::vector<const void*>& args, std::span<const Ring> r) {
    for (const Ring& x : r) args.push_back(x.k);
    for (const Ring& x : r) args.push_back(x.v);
  }
  void launch(l0::CmdList& into, const char* entry, const Shape& s, const std::vector<const void*>& args) {
    l0::Kernel k = module_->kernel(entry);
    k.arg(0, s);
    for (uint32_t i = 0; i < args.size(); ++i) k.arg_ptr(1 + i, args[i]);
    into.launch(k, 1);
  }

  const Way way_;
  const uint32_t rank_, cards_;
  std::shared_ptr<l0::Module> module_;
  l0::Mem cand_, unary_, hid_, pred_, succ_, ahead_;
  mqb::speculation::dflash::Values v_;
};

struct SmallKind final : Kind {
  Way way;
  bool alone;   // no lists over several requests
  bool ahead;   // a step's rows are projected right behind it
  mutable Drafter* made = nullptr;
  mutable std::vector<size_t> planned{};
  SmallKind(Way w, bool a, bool p) : way(w), alone(a), ahead(p) {}
  std::string_view name() const override { return "small"; }
  uint32_t number() const override { return kDFlash2; }
  bool fits(std::span<Taps* const>, const Load&, std::string*) const override { return true; }
  std::vector<size_t> plan(std::span<Taps* const> cards, const Load& load) const override {
    std::vector<size_t> v;
    for (Taps* t : cards)
      v.push_back(SmallRecorder::kBytes + mqb::speculation::dflash::flow_bytes(small_desc(), {0, 4},
                      mqb::speculation::dflash::places(SmallRecorder::lists(alone), t->requests()), *t, load));
    return v;
  }
  static constexpr uint32_t kPasses = 8;   // more than a round of four requests takes
  model::CrossingAsk crossings(std::span<Taps* const> cards, const Load&) const override {
    return {.landings = {}, .events = way == Way::Split && cards.size() > 1 ? kPasses : 0};
  }
  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                                std::span<const model::CardSeat> own, const Load& load) const override {
    planned = plan(taps, load);
    std::vector<std::unique_ptr<mqb::speculation::dflash::Recorder>> r;
    const std::shared_ptr<l0::Mem> sent =
        std::make_shared<l0::Mem>(*ctx.back(), l0::MemKind::Device, kPasses * SmallRecorder::kSent);
    for (uint32_t c = 0; c < ctx.size(); ++c) {
      auto one = std::make_unique<SmallRecorder>(*ctx[c], way, c, uint32_t(ctx.size()), alone, ahead, load.pairs);
      CHECK(mqb::speculation::dflash::places(one->values().drafts, taps[c]->requests()) <= kPasses);
      one->sent = sent;
      if (!own.empty()) one->events = own[c].events;
      r.push_back(std::move(one));
    }
    auto d = mqb::speculation::dflash::make_drafter(ctx, taps, std::move(r), load);
    made = d.get();
    return d;
  }
};

// ---- the copy -------------------------------------------------------------------------------------------------------

struct Chat {
  uint32_t request = 0;
  std::vector<uint32_t> text{};   // the ids read so far, and the pending one behind them
  uint32_t pos() const { return uint32_t(text.size()) - 1; }
};
struct Want {
  std::vector<uint32_t> ids;
  std::vector<std::vector<Cand>> rows;
};

struct World {
  const uint32_t n;
  const Way way;
  const bool shares;
  small::SmallText model{};
  SmallKind kind;
  std::unique_ptr<mqb::engine::Copy> copy;
  uint32_t source = 0;

  World(std::span<l0::Context* const> ctx, Way w, bool alone, bool ahead) : n(uint32_t(ctx.size())), way(w),
        shares(n > 1 && w != Way::Each && w != Way::Split), kind(w, alone, ahead) {
    model::CheckpointFacts facts;
    facts.model_type = "small";
    const model::ModelFamily* family = model::family_of(facts);
    CHECK(family != nullptr);
    const model::CopyAsk ask{.max_len = 80, .requests = 4, .pool_pages = 40, .kv = model::KvForm::Bf16,
                             .draft_trees = true};
    mqb::engine::Copy::Prompt prompt;
    prompt.cut.rows = {{0, small::kPromptRows}};
    prompt.cut.lanes = 2, prompt.cut.multiple = 8, prompt.cut.runs = 3, prompt.cut.even = 8;
    prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
    prompt.split = [c = n](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(c, rows); };
    prompt.waits = model::Wait::Word;
    copy = std::make_unique<mqb::engine::Copy>(ctx, *family, facts, ask, prompt, BatchCards::Prices{});
    copy->conductor().set_bounds_ms(2000);
    source = spec().load(kind, {.path = {}, .pairs = true, .aside = {.points = small::kImages}});
    if (n == 1 || way == Way::Each)   // the plan is what it takes, with lists over several requests and without
      for (uint32_t c = 0; c < n; ++c) CHECK_EQ(spec().bytes(c), kind.planned[c]);
  }
  SpeculationEngine& spec() { return copy->drafters(); }
  Conductor& conductor() { return copy->conductor(); }

  Chat start(uint32_t request, uint32_t id) {
    conductor().reset(request);
    conductor().set_pending(request, id);
    return {request, {id}};
  }
  uint32_t list_of(uint32_t rows, uint32_t requests, uint32_t pos, bool trees = false) {
    const std::vector<mqb::berghain::ListFacts>& lists = copy->batch().facts().lists;
    for (uint32_t i = 0; i < lists.size(); ++i)
      if (const mqb::berghain::ListFacts& l = lists[i]; l.rows == rows && l.trees == trees && requests >= l.least &&
                                                   requests <= l.most && pos >= l.from && pos < l.until)
        return i;
    CHECK(false);
    return 0;
  }
  // `chats` step together, `rows` rows each, of which the drafts up to `right` are the model's own.
  void step(std::span<Chat* const> chats, uint32_t list, uint32_t rows, uint32_t right) {
    std::vector<std::vector<uint32_t>> ids;
    std::vector<mqb::berghain::Run> runs;
    ids.reserve(chats.size());
    for (Chat* c : chats) {
      const std::vector<uint32_t> ahead = model.write(c->text, rows);
      std::vector<uint32_t>& v = ids.emplace_back(ahead.begin() + c->pos(), ahead.begin() + c->pos() + rows);
      if (right + 1 < rows) v[right + 1] = (v[right + 1] + 1) % small::kVocab;
      runs.push_back({c->request, v, {}});
    }
    const std::span<const uint32_t> best =
        copy->batch().verify(list_of(list, uint32_t(chats.size()), chats[0]->pos()), runs, {});
    std::vector<mqb::berghain::Keep> keeps;
    for (size_t i = 0; i < chats.size(); ++i) {
      const std::span<const uint32_t> b = best.subspan(i * rows, rows);
      uint32_t kept = 1;
      while (kept < rows && b[kept - 1] == ids[i][kept]) ++kept;
      CHECK_EQ(kept, std::min(right + 1, rows));
      keeps.push_back({chats[i]->request, kept - 1, b[kept - 1], {}});
      chats[i]->text.insert(chats[i]->text.end(), ids[i].begin() + 1, ids[i].begin() + kept);
      chats[i]->text.push_back(b[kept - 1]);
    }
    copy->batch().commit(keeps);
  }
  void step(Chat& c, uint32_t rows, uint32_t right) {
    Chat* const one[1] = {&c};
    step(one, rows, rows, right);
  }

  // A step of a tree whose kept path is every second row: the model's Keep list puts its rows in order.
  void tree_step(Chat& c) {
    const std::vector<uint32_t> text = model.write(c.text, 5);
    const std::vector<uint8_t> parent{0, 0, 0, 2, 2, 4, 4, 6}, path{2, 4, 6};
    std::vector<uint32_t> ids(8);
    ids[0] = c.text.back();
    for (uint32_t j = 0; j < 3; ++j) {
      ids[2 * j + 2] = text[c.pos() + 1 + j];
      ids[2 * j + 1] = (ids[2 * j + 2] + 1) % small::kVocab;
    }
    ids[7] = 1;
    const mqb::berghain::Run run{c.request, ids, parent};
    const std::span<const uint32_t> best = copy->batch().verify(list_of(8, 1, c.pos(), true), {&run, 1}, {});
    CHECK(best[0] == ids[2] && best[2] == ids[4] && best[4] == ids[6]);
    const mqb::berghain::Keep keep{c.request, 3, best[6], path};
    c.text.insert(c.text.end(), {ids[2], ids[4], ids[6], best[6]});
    copy->batch().commit({&keep, 1});
  }

  // What the drafter proposes behind the chat's text, from the text alone.
  Want want(const Chat& c, uint32_t depth, float T = 0, uint64_t seed = 0) const {
    const uint32_t pos = c.pos(), anchor = c.text.back(), cards = shares ? n : 1, heads = 4 / cards;
    std::vector<uint32_t> digest(cards, 0);
    for (uint32_t r = 0; r < cards; ++r)
      for (uint32_t h = 0; h < heads; ++h)
        for (uint32_t i = 0; i < kLayers; ++i)
          for (uint32_t p = pos > kWindow ? pos - kWindow : 0; p < pos; ++p)
            for (const Tap& t : slot(model.taps(std::span(c.text).first(p + 1)), p, i, r * heads + h))
              for (uint32_t w : t) digest[r] = mix(digest[r], w);
    Want w;
    for (uint32_t j = 0, from = anchor; j < depth; ++j) {
      std::vector<Cand> row;
      for (uint32_t r = 0; r < cards; ++r)
        for (const Cand& x : ranked(digest[r], pos, j, anchor, r, cards)) row.push_back(x);
      std::sort(row.begin(), row.end());
      row.resize(kWidth);
      w.ids.push_back(from = row[pick(row, pos, j, from, T, seed)].id);
      w.rows.push_back(row);
    }
    return w;
  }
  static Ask ask(const Chat& c, uint32_t depth, float T = 0, uint64_t seed = 0) {
    return {.request = c.request, .pos = c.pos(), .anchor = c.text.back(), .depth = depth, .temperature = T, .seed = seed};
  }
  void check(const Chat& c, uint32_t depth, float T = 0, uint64_t seed = 0) {
    const Want w = want(c, depth, T, seed);
    const mqb::draft_tree::DraftTree o = spec().offer(source, c.request);
    CHECK_EQ(o.ids.size(), size_t(depth));
    for (uint32_t j = 0; j < depth; ++j) CHECK_EQ(o.ids[j], w.ids[j]);
    for (uint32_t j = 1; j < depth; ++j) CHECK(o.odds[j] <= o.odds[j - 1]);
    // every row after every sender, and a tree of them
    for (uint32_t j = 0; j < depth; ++j)
      for (uint32_t sender : {c.text.back(), w.ids[0], 40u}) {
        float s[kWidth] = {};
        kind.made->scores_after(c.request, j, sender, s);
        for (uint32_t x = 0; x < kWidth; ++x) CHECK_EQ(s[x], float(score(w.rows[j][x], c.pos(), j, sender)));
      }
    const mqb::draft_tree::DraftTree t = spec().offer(source, c.request, 6);
    CHECK(t.size() >= 6);
    for (uint32_t i = 0; i < t.size(); ++i) CHECK(t.parent[i] == mqb::draft_tree::kRoot || t.parent[i] < i);
    std::vector<uint8_t> trunk;
    mqb::draft_tree::trunk(t, trunk);
    CHECK_EQ(trunk.size(), size_t(depth));
    for (uint32_t j = 0; T == 0 && j < depth; ++j) CHECK_EQ(t.ids[trunk[j]], w.ids[j]);
  }
  void draft(const Chat& c, uint32_t depth) {
    const Ask a[1] = {ask(c, depth)};
    spec().draft(source, a);
    check(c, depth);
  }
};

std::vector<uint8_t> image_of(World& w, const Chat& c) {   // the drafter's part of a chat's state
  std::vector<uint8_t> state(w.conductor().state_bytes());
  w.conductor().save_state(c.request, state.data());
  w.conductor().copier().save_wait();
  return {state.end() - ptrdiff_t(w.spec().state_bytes()), state.end()};
}

void rounds(World& w, std::vector<uint8_t>& image) {
  Chat a = w.start(0, 5), b = w.start(1, 9), c = w.start(2, 17), d = w.start(3, 23);
  w.draft(a, 7);   // behind nothing: no row in the window
  // past the window, so every slot is written over
  for (uint32_t i = 0; i < 6; ++i) w.step(a, 4, i % 4), w.draft(a, 1 + i);
  for (uint32_t right : {0u, 3u, 7u}) w.step(b, 8, right);
  w.draft(b, 7);
  for (uint32_t i = 0; i < 5; ++i) {   // two requests in one list, a third beside them
    Chat* const two[2] = {i % 2 ? &d : &c, i % 2 ? &c : &d};
    w.step(two, 8, 2, i % 2);
    if (i == 2) w.step(b, 1, 0);
  }
  // several requests a round: one list, a wider one, more passes than one
  const std::vector<std::vector<std::pair<const Chat*, uint32_t>>> asks = {
      {{&a, 3}, {&c, 3}}, {{&d, 7}, {&b, 2}}, {{&a, 3}, {&b, 3}, {&c, 3}, {&d, 3}}, {{&d, 7}, {&a, 7}, {&b, 5}, {&c, 7}}};
  for (const auto& round : asks) {
    std::vector<Ask> v;
    for (const auto& [x, depth] : round) v.push_back(World::ask(*x, depth, x == &c ? 0.8f : 0.0f, 0x123456789ull + depth));
    w.spec().draft(w.source, v);
    for (const auto& [x, depth] : round) w.check(*x, depth, x == &c ? 0.8f : 0.0f, 0x123456789ull + depth);
  }

  // a tree's kept path, moved by the model, between steps whose rows lie in order; then a draft that waited behind one
  for (uint32_t i = 0; i < 3; ++i) {
    w.step(a, 8, 5);
    w.tree_step(a);
    if (i != 1) w.draft(a, 5);
    w.step(a, 4, 1);
    w.draft(a, 3);
  }
  const Ask before[1] = {World::ask(a, 4)};
  const bool held = w.spec().draft_behind(w.source, before);
  w.tree_step(a);
  const Ask after[1] = {World::ask(a, 4)};
  if (held) w.spec().go(after);
  else w.spec().draft(w.source, after);
  w.check(a, 4);

  // a draft behind a step: let go with the kept rows, dropped, asked for another request
  for (uint32_t way = 0; way < 6; ++way) {
    Chat* const two[2] = {&c, &d};
    const uint32_t depth = 1 + way;
    const std::vector<Ask> first = {World::ask(c, depth), World::ask(d, 2)};
    const bool waits = w.spec().draft_behind(w.source, first);
    CHECK_EQ(waits, w.spec().passes(w.source, first).size() <= w.spec().facts(w.source).held_passes);
    w.step(two, 8, 2, way % 2);
    if (way == 3) {
      w.spec().drop();
      w.draft(d, 4);
      w.draft(c, 4);
      continue;
    }
    if (way == 4) {   // another call comes first
      w.draft(a, 4);
      w.draft(c, 5);
      continue;
    }
    const std::vector<Ask> next = {World::ask(c, depth), World::ask(d, 2)};
    if (waits) w.spec().go(next);
    else w.spec().draft(w.source, next);
    w.check(c, depth);
    w.check(d, 2);
  }

  // the image of a chat, the same whatever the cards; loaded into a request that held another
  const std::vector<uint8_t> now = image_of(w, a);
  if (image.empty()) image = now;
  CHECK(image == now);
  std::vector<uint8_t> state(w.conductor().state_bytes()), rows(w.conductor().kv_bytes(a.pos()));
  w.conductor().save_state(a.request, state.data());
  w.conductor().save_kv(a.request, 0, a.pos(), rows.data());
  w.conductor().copier().save_wait();
  Chat e{b.request, a.text};
  w.conductor().reset(b.request);
  CHECK(w.conductor().take_pages(e.request, e.pos()));
  w.conductor().load_kv(e.request, 0, e.pos(), rows.data());
  w.conductor().load_state(e.request, state.data(), e.pos());
  w.conductor().set_pending(e.request, e.text.back());
  w.draft(e, 6);
  w.step(e, 4, 2);
  w.draft(e, 6);
  Chat f = w.start(0, 33);   // a new text where the old one was
  w.step(f, 4, 3);
  w.draft(f, 7);
}

// A prompt over two snapshot points read in one call, the chats of both saved while it goes on.
void prompt(World& w) {
  std::vector<uint32_t> ids(40);
  for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = ((i + 6) * 2654435761u >> 11) % small::kVocab;
  const std::array<uint32_t, 2> points{16, 32};
  w.conductor().reset(3);
  std::map<uint32_t, std::vector<uint8_t>> states;
  mqb::prefill::Call call;
  const mqb::prefill::Run run{.request = 3, .ids = ids, .last = true, .snaps = points, .to_read = uint32_t(ids.size())};
  call.runs = {&run, 1};
  call.stored = [&](uint32_t request, uint32_t at) {
    std::vector<uint8_t>& s = states[at];
    s.resize(w.conductor().state_bytes());
    w.conductor().save_snapshot(request, at, s.data());
  };
  const mqb::prefill::Read read = w.copy->read(call);
  CHECK(!read.lost);
  CHECK_EQ(states.size(), size_t(2));
  w.conductor().copier().save_wait();
  Chat p{3, ids};
  p.text.push_back(w.copy->prompt().head(3));
  w.draft(p, 7);
  w.step(p, 4, 1);
  w.draft(p, 5);
  std::vector<uint8_t> rows(w.conductor().kv_bytes(points[1]));
  w.conductor().save_kv(3, 0, points[1], rows.data());
  w.conductor().copier().save_wait();
  for (const uint32_t at : points) {
    Chat c{1, {ids.begin(), ids.begin() + at + 1}};
    w.conductor().reset(1);
    CHECK(w.conductor().take_pages(1, at));
    w.conductor().load_kv(1, 0, at, rows.data());
    w.conductor().load_state(1, states.at(at).data(), at);
    w.conductor().set_pending(1, c.text.back());
    w.draft(c, 7);
  }
}

void kinds() {
  const std::string data = B70_TEST_MODELS;
  const Wants w = kind_of(kDSpine)->wants({.path = data + "/qwen38_dspine"});
  CHECK(std::ranges::equal(w.layers, model::kQwen38.taps(model::DrafterKind::DSpine)));
  CHECK_EQ(w.window, 8192u);
  const Wants f = kind_of(kDFlash2)->wants({.path = data + "/flash_next_dflash"});
  CHECK(std::ranges::equal(f.layers, model::kFlashNext.taps(model::DrafterKind::DFlash2)));
  CHECK_EQ(f.window, 2048u);
  kind_of(kDSpine)->check({.path = data + "/qwen38_dspine"}, model::kQwen38);
  kind_of(kDFlash2)->check({.path = data + "/flash_next_dflash"}, model::kFlashNext);
  bool threw = false;
  try {
    kind_of(kDFlash2)->wants({.path = data + "/qwen38_dspine"});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

void places() {
  using mqb::speculation::dflash::DraftList;
  using mqb::speculation::dflash::places;
  const std::vector<DraftList> own = {{16, 1, 1, 16, true}};
  CHECK_EQ(places(own, 16), 16u);
  const std::vector<DraftList> all = {{8, 1, 1, 8, true}, {16, 4, 4}, {32, 16, 16}};
  CHECK_EQ(places(all, 16), 16u + 4u);   // four blocks of eight rows a pass
  const std::vector<DraftList> deep = {{16, 1, 1, 16, true}, {32, 8, 8}};
  CHECK_EQ(places(deep, 4), 8u);
}

}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  kinds();
  places();
  ze_null::cards(4);
  ze_null::whole(true);
  ze_null::kernel("small_block_draft", draft_kernel);
  ze_null::kernel("small_block_follow", follow_kernel);
  ze_null::kernel("small_block_prompt", prompt_kernel);
  ze_null::kernel("small_block_project", project_kernel);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) all.push_back(views.emplace_back(std::make_unique<l0::Context>(first, r)).get());
  std::vector<uint8_t> image;
  for (uint32_t n : {1u, 2u, 4u}) {
    for (Way way : {Way::Host, Way::Stages, Way::Each, Way::Split})
      for (bool alone : {false, true})
        for (bool ahead : {false, true}) {
          World w(std::span<l0::Context* const>(all.data(), n), way, alone, ahead);
          SmallRecorder::stored_ahead = SmallRecorder::stored_taps = 0;
          rounds(w, image);
          prompt(w);
          CHECK_EQ(SmallRecorder::stored_ahead > 0, ahead);
          CHECK(SmallRecorder::stored_taps > 0);   // a moved path's rows are projected after the move
        }
    std::printf("dflash_kind_test: %u card%s OK\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
