// SpeculationEngine (mqb/speculation/speculation_engine.h) over a test model's taps, two test kinds and a conductor
// that runs nothing, on the Level Zero driver that is not there (tests/l0/ze_null.h), for 1, 2 and 4 cards. No card,
// no model.
//   - the passes of a draft against a kind's table of lists, a block drafter's and a step drafter's
//   - a block drafter's stages: every card's list of each pass in one submission a stage, the cards' candidates
//     chained for the join, the readback as an offer: ids, odds that fall, a tree whose nodes stand behind their
//     parents; the model's listener hears the drafts
//   - a step drafter: a submission a stage, the stop below the asked odds, an offer shorter than asked
//   - what the model kept moves a request's expected odds
//   - follows: kept rows put off ride in the front of the next submission once, or run at once; settle runs them
//   - the draft behind a step: handed over with the step's follow in front, let go with the kept rows and the new
//     anchors, its later stages run at its end; dropped; not taken by the step; a table that cannot be written
//   - load and unload: source numbers, the tapping lists recorded again, a chat's pieces one behind the other, the
//     key, a reset on every card, the rows a prompt call stages
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/speculation/draft_pass.h"
#include "mqb/speculation/odds.h"
#include "mqb/speculation/speculation_engine.h"

namespace {

using namespace mqb::speculation;
using mqb::draft_tree::DraftTree;
using mqb::engine::Candidates;

constexpr uint32_t kRequests = 16, kWidth = 4;

struct TestTaps final : Taps {
  uint32_t layers_[2] = {1, 3};
  std::vector<std::pair<Request, std::vector<uint32_t>>> heard;
  TapRows rows() const override { return {layers_, 2, 8, 0}; }
  bool here() const override { return true; }
  const void* step_taps(const model::ListKey&) const override { return this; }
  uint32_t most_step_rows() const override { return 32; }
  Embedding embedding() const override { return {}; }
  Head head() const override { return {}; }
  const model::CardSeat::Landing* landing(uint32_t) const override { return nullptr; }
  uint32_t max_len() const override { return 4096; }
  uint32_t requests() const override { return kRequests; }
  void drafted(Request r, uint32_t, std::span<const uint32_t> ids) override {
    heard.push_back({r, {ids.begin(), ids.end()}});
  }
};

// A list a test part hands out: a real recorded list, known by its name.
struct Lists {
  l0::Context& ctx;
  std::deque<l0::CmdList> made;
  std::map<std::string, l0::CmdList*> by;
  std::map<const l0::CmdList*, std::string> name;
  l0::CmdList* get(const std::string& n) {
    auto it = by.find(n);
    if (it != by.end()) return it->second;
    made.push_back(l0::CmdList::regular(ctx));
    by[n] = &made.back();
    name[&made.back()] = n;
    return &made.back();
  }
};

// ---- a block kind: pair scores, a stage more where the host joins the cards' shares, follows by lists and behind
// a step ----------------------------------------------------------------------------------------------------------
struct BlockDrafter;
struct BlockPart final : Part {
  BlockDrafter& d;
  uint32_t card;
  Lists lists;
  std::vector<Request> resets;
  // a pass's candidates on this card: a share of kWidth a row
  std::map<uint32_t, std::vector<uint32_t>> ids, values;
  BlockPart(BlockDrafter& dr, l0::Context& ctx, uint32_t c) : d(dr), card(c), lists{ctx, {}, {}, {}} {}
  size_t bytes() const override { return 1000 + card; }
  void reset(Request r, l0::CmdList&) override { resets.push_back(r); }
  void state_pieces(Request r, uint32_t, size_t at, bool, bool, std::vector<mqb::mnemosyne::CopyPiece>& out) override {
    mqb::mnemosyne::CopyPiece p;
    p.card = card;
    p.at = at + r;
    p.row_bytes = 128;
    out.push_back(p);
  }
  l0::CmdList* list(const Pass& pass, uint32_t stage) override;
  Candidates found(const Pass& pass, uint32_t stage) override;
  void follow(std::span<const KeptRows>, uint32_t turn, std::vector<l0::CmdList*>& out) override {
    out.push_back(lists.get(turn ? "follow.gate" : "follow"));
  }
  std::vector<PromptTaps> prompts;
  uint32_t image = 0;
  void overwrites(const PromptTaps& t, std::vector<Bytes>& out) override {
    if (t.snap) out.push_back({&image, sizeof image});
  }
  void behind(const model::ListKey&, uint32_t, std::vector<l0::CmdList*>& out) override {
    out.push_back(lists.get("behind"));
  }
  void record_prompt(const PromptTaps& t, l0::CmdList&, void*, size_t) override { prompts.push_back(t); }
};

struct BlockDrafter final : Drafter {
  Facts f;
  uint32_t cards;
  std::vector<std::unique_ptr<BlockPart>> parts;
  struct Out {
    uint32_t depth = 0, pos = 0, anchor = 0;
    std::vector<uint32_t> ids, chosen, cand;
    std::vector<float> scores;
  };
  std::vector<Out> out = std::vector<Out>(kRequests);
  std::vector<Block> filled;                    // the blocks of the last fill that was not `none`
  uint32_t fills = 0, nones = 0, joins = 0;
  bool fail_fill = false;
  std::vector<std::pair<std::vector<KeptRows>, std::vector<KeptRows>>> follows;
  std::vector<uint32_t> turns;

  BlockDrafter(std::span<l0::Context* const> ctx) : cards(uint32_t(ctx.size())) {
    f.name = "blocky";
    f.most = 7;
    f.width = kWidth;
    f.pairs = f.samples = true;
    f.window = 64;
    f.passes = {8, 8, {{16, 0, kRequests, 4}, {32, 0, kRequests, 8}}};
    f.stages = cards > 1 ? 2 : 1;
    f.together = true;
    f.held_passes = 1;
    f.follows = {true, true, false, 32};
    f.key = 0xB10C;
    f.chat_bytes = 128;
    for (uint32_t c = 0; c < cards; ++c) parts.push_back(std::make_unique<BlockPart>(*this, *ctx[c], c));
  }
  const Facts& facts() const override { return f; }
  Part& part(uint32_t card) override { return *parts.at(card); }
  // Draft j of a block is anchor + j + 1, the best of its row's four candidates.
  void fill(const Pass& pass, bool none) override {
    if (none) {
      ++nones;
      return;
    }
    if (fail_fill) {
      fail_fill = false;
      throw std::runtime_error("the table cannot be written");
    }
    ++fills;
    filled.assign(pass.blocks.begin(), pass.blocks.end());
    for (const Block& b : pass.blocks) {
      Out& o = out[b.request];
      o = {b.depth, b.pos, b.anchor, {}, {}, {}, {}};
      for (uint32_t j = 0; j < b.depth; ++j) {
        const uint32_t id = b.anchor + j + 1;
        o.ids.push_back(id);
        o.chosen.push_back(0);
        for (uint32_t c = 0; c < kWidth; ++c) {
          o.cand.push_back(id + 1000 * c);
          o.scores.push_back(3.0f - float(c));
        }
      }
    }
  }
  bool joined(const Pass&, uint32_t stage) override {
    ++joins;
    return stage + 1 == f.stages;
  }
  Readback readback(Request r) override {
    const Out& o = out[r];
    return {o.depth, o.pos, o.anchor, o.ids, o.chosen, o.cand.data(), o.scores.data(), 1.0f};
  }
  void scores_after(Request r, uint32_t j, uint32_t sender, float* s) override {
    const Out& o = out[r];
    const bool walk = sender == (j == 0 ? o.anchor : o.ids[j - 1]);
    for (uint32_t c = 0; c < kWidth; ++c) s[c] = walk ? 3.0f - float(c) : 0.5f - float(c);
  }
  void follow(std::span<const KeptRows> most, std::span<const KeptRows> kept, uint32_t turn) override {
    turns.push_back(turn);
    follows.push_back({{most.begin(), most.end()}, {kept.begin(), kept.end()}});
  }
};

l0::CmdList* BlockPart::list(const Pass& pass, uint32_t stage) {
  return lists.get("pass" + std::to_string(pass.index) + ".list" + std::to_string(pass.list) + ".stage" +
                   std::to_string(stage));
}
Candidates BlockPart::found(const Pass& pass, uint32_t stage) {
  if (stage != 0 || d.cards == 1) return {};
  uint32_t rows = 0;
  for (const Block& b : pass.blocks) rows += b.depth;
  std::vector<uint32_t>& i = ids[pass.index];
  std::vector<uint32_t>& v = values[pass.index];
  i.assign(size_t(rows) * kWidth, card);
  v.assign(size_t(rows) * kWidth, 0);
  for (size_t k = 0; k < v.size(); ++k) {
    const float x = float(card * 10 + k % kWidth);
    std::memcpy(&v[k], &x, 4);
  }
  return {.rows = rows, .ids = i.data(), .values = v.data(), .width = kWidth};
}

struct BlockKind final : Kind {
  mutable BlockDrafter* last = nullptr;
  bool fit = true;
  std::string_view name() const override { return "blocky"; }
  uint32_t number() const override { return kDFlash2; }
  Wants wants(const Load&) const override { return {{1, 3}, 64}; }
  bool fits(std::span<Taps* const>, const Load&, std::string* why) const override {
    if (!fit) *why = "its taps are others";
    return fit;
  }
  std::vector<size_t> plan(std::span<Taps* const> cards, const Load&) const override {
    return std::vector<size_t>(cards.size(), 1000);
  }
  model::CrossingAsk crossings(std::span<Taps* const> cards, const Load&) const override {
    model::CrossingAsk a;
    if (cards.size() > 1) a.landings.push_back({.rows = 8, .row_bytes = 64});
    return a;
  }
  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const>,
                                std::span<const model::CardSeat> own, const Load&) const override {
    CHECK_EQ(own.size(), ctx.size() > 1 ? ctx.size() : size_t(0));
    auto d = std::make_unique<BlockDrafter>(ctx);
    last = d.get();
    return d;
  }
};

// ---- a step kind: a draft a stage, the odds of each, a follow inside the model's Keep list -------------------------
struct StepDrafter;
struct StepPart final : Part {
  Lists lists;
  uint32_t kept_into = 0;
  std::vector<Request> resets;
  explicit StepPart(l0::Context& ctx) : lists{ctx, {}, {}, {}} {}
  size_t bytes() const override { return 10; }
  void reset(Request r, l0::CmdList&) override { resets.push_back(r); }
  void state_pieces(Request r, uint32_t, size_t at, bool, bool, std::vector<mqb::mnemosyne::CopyPiece>& out) override {
    mqb::mnemosyne::CopyPiece p;
    p.at = at + r;
    p.row_bytes = 16;
    out.push_back(p);
  }
  l0::CmdList* list(const Pass& pass, uint32_t stage) override {
    return lists.get("step" + std::to_string(stage) + ".list" + std::to_string(pass.list));
  }
  Candidates found(const Pass&, uint32_t) override { return {}; }
  void record_keep(const model::ListKey&, l0::CmdList&) override { ++kept_into; }
  void record_prompt(const PromptTaps&, l0::CmdList&, void*, size_t) override { CHECK(false); }
};
struct StepDrafter final : Drafter {
  Facts f;
  std::vector<std::unique_ptr<StepPart>> parts;
  std::vector<Stepped> at = std::vector<Stepped>(kRequests);
  std::vector<uint32_t> rows_seen;   // the blocks of each fill
  std::function<size_t()> ran;       // the submissions so far
  std::vector<size_t> ran_at_fill;
  StepDrafter(std::span<l0::Context* const> ctx) {
    f.name = "steppy";
    f.stepwise = true;
    f.most = 3;
    f.passes = {1, 1, {{4, 0, kRequests, 4}, {8, 0, kRequests, 8}}};
    f.stages = 3;
    f.follows.in_keep = true;
    f.key = 0x57E9;
    f.chat_bytes = 16;
    for (l0::Context* c : ctx) parts.push_back(std::make_unique<StepPart>(*c));
  }
  const Facts& facts() const override { return f; }
  Part& part(uint32_t card) override { return *parts.at(card); }
  // A step drafts the id after the one it reads; its odds fall with the position past the request's first.
  void fill(const Pass& pass, bool none) override {
    CHECK(!none);
    rows_seen.push_back(uint32_t(pass.blocks.size()));
    if (ran) ran_at_fill.push_back(ran());
    for (const Block& b : pass.blocks) {
      static constexpr float kP[3] = {0.99f, 0.9f, 0.3f};
      at[b.request] = {b.anchor + 1, kP[std::min(b.pos % 100, 2u)]};
    }
  }
  bool joined(const Pass&, uint32_t) override { return false; }
  Readback readback(Request) override { return {}; }
  Stepped stepped(Request r) override { return at[r]; }
};
struct StepKind final : Kind {
  mutable StepDrafter* last = nullptr;
  std::string_view name() const override { return "steppy"; }
  uint32_t number() const override { return kMtp; }
  bool fits(std::span<Taps* const>, const Load&, std::string*) const override { return true; }
  std::vector<size_t> plan(std::span<Taps* const> cards, const Load&) const override {
    return std::vector<size_t>(cards.size(), 10);
  }
  std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const>,
                                std::span<const model::CardSeat> own, const Load&) const override {
    CHECK(own.empty());
    auto d = std::make_unique<StepDrafter>(ctx);
    last = d.get();
    return d;
  }
};

// ---- a conductor that runs nothing: it writes down what it is handed and joins the cards' shares ---------------------
struct TestCards final : Cards {
  std::vector<l0::Context*> ctx;
  std::deque<l0::CmdList> imm;
  struct Run {
    std::vector<Request> requests;
    std::vector<std::vector<l0::CmdList*>> lists;   // by card
    uint32_t rows = 0, parts = 0;                    // the candidates joined: rows in all, chained parts
  };
  std::vector<Run> runs;
  uint32_t retaps = 0, crossed = 0, opens = 0, ends = 0;
  bool take = true;         // the next step takes a submission held behind it
  bool on_cards = false;
  std::vector<Request> held_requests;
  std::function_ref<void(uint32_t, std::vector<l0::CmdList*>&)> held_lists = nothing;
  std::function_ref<Candidates(uint32_t)> held_found = none;
  bool have = false;
  Run held_run;

  static void nothing(uint32_t, std::vector<l0::CmdList*>&) {}
  static Candidates none(uint32_t) { return {}; }

  explicit TestCards(std::span<l0::Context* const> c) : ctx(c.begin(), c.end()) {
    for (l0::Context* x : ctx) imm.push_back(l0::CmdList::immediate(*x));
  }
  uint32_t count() const override { return uint32_t(ctx.size()); }
  // The join of the cards' shares, part by part: the best kWidth of a row by value, written to every card.
  void join(std::function_ref<Candidates(uint32_t)> found, Run& r) {
    std::vector<Candidates> h;
    for (uint32_t c = 0; c < count(); ++c) h.push_back(found(c));
    for (;;) {
      ++r.parts;
      r.rows += h[0].rows;
      for (uint32_t c = 1; c < count(); ++c) CHECK_EQ(h[c].rows, h[0].rows);
      if (h[0].rows != 0 && h[0].values) {
        const uint32_t W = h[0].width;
        for (uint32_t row = 0; row < h[0].rows; ++row) {
          std::vector<std::pair<float, uint32_t>> all;
          for (uint32_t c = 0; c < count(); ++c)
            for (uint32_t k = 0; k < W; ++k) {
              float v;
              std::memcpy(&v, &h[c].values[size_t(row) * W + k], 4);
              all.push_back({-v, h[c].ids[size_t(row) * W + k]});
            }
          std::sort(all.begin(), all.end());
          for (uint32_t c = 0; c < count(); ++c)
            for (uint32_t k = 0; k < W; ++k) h[c].ids[size_t(row) * W + k] = all[k].second;
        }
      }
      if (!h[0].more) break;
      for (uint32_t c = 0; c < count(); ++c) {
        CHECK(h[c].more != nullptr);
        h[c] = *h[c].more;
      }
    }
  }
  void run(const Submission& s) override {
    Run& r = runs.emplace_back();
    r.requests.assign(s.requests.begin(), s.requests.end());
    r.lists.resize(count());
    for (uint32_t c = 0; c < count(); ++c) s.lists(c, r.lists[c]);
    join(s.found, r);
  }
  void hold(const Submission& s) override {
    held_requests.assign(s.requests.begin(), s.requests.end());
    held_lists = s.lists;
    held_found = s.found;
    have = true;
  }
  // The step the held submission rides behind is submitted.
  void step_submitted() {
    if (!have) return;
    have = false;
    if (!take) return;
    held_run = {};
    held_run.requests = held_requests;
    held_run.lists.resize(count());
    for (uint32_t c = 0; c < count(); ++c) held_lists(c, held_run.lists[c]);
    on_cards = true;
  }
  bool held() const override { return on_cards; }
  bool orders = false;      // what waits at the gate begins with the model's lists for a kept branch
  bool orders_paths() const override { return orders; }
  void open() override {
    CHECK(on_cards);
    ++opens;
  }
  void end() override {
    CHECK(on_cards);
    on_cards = false;
    ++ends;
    join(held_found, held_run);
  }
  l0::CmdList& now(uint32_t card) override { return imm.at(card); }
  std::vector<std::pair<uint32_t, const void*>> waited;   // the saves waited for: card, bytes
  void saved(uint32_t card, const void* base, size_t) override { waited.push_back({card, base}); }
  void retap() override { ++retaps; }
  std::vector<model::CardSeat> crossings(const model::CrossingAsk&) override {
    ++crossed;
    std::vector<model::CardSeat> v(count());
    for (uint32_t c = 0; c < count(); ++c) v[c] = {.rank = c, .cards = count()};
    return v;
  }
};

struct Copy {
  std::vector<std::unique_ptr<TestTaps>> taps_own;
  std::vector<Taps*> taps;
  TestCards cards;
  SpeculationEngine spec;
  BlockKind block;
  StepKind step;
  explicit Copy(std::span<l0::Context* const> ctx) : taps_own(make(ctx.size())), taps(view()), cards(ctx), spec(cards, ctx, taps) {}
  static std::vector<std::unique_ptr<TestTaps>> make(size_t n) {
    std::vector<std::unique_ptr<TestTaps>> v;
    for (size_t i = 0; i < n; ++i) v.push_back(std::make_unique<TestTaps>());
    return v;
  }
  std::vector<Taps*> view() {
    std::vector<Taps*> v;
    for (auto& t : taps_own) v.push_back(t.get());
    return v;
  }
  uint32_t n() const { return uint32_t(taps.size()); }
  const std::string& name(uint32_t card, const l0::CmdList* l) {
    static const std::string unknown = "?";
    for (auto* lists : {block.last ? &block.last->parts[card]->lists : nullptr,
                        step.last ? &step.last->parts[card]->lists : nullptr})
      if (lists)
        if (auto it = lists->name.find(l); it != lists->name.end()) return it->second;
    return unknown;
  }
};

std::vector<Ask> asks_of(uint32_t n, uint32_t depth, uint32_t first = 0) {
  std::vector<Ask> a;
  for (uint32_t i = 0; i < n; ++i) a.push_back({first + i, 100 * (first + i), 1000 * (first + i + 1), depth});
  return a;
}
KeptRows kept_rows(Request r, uint32_t row0, uint32_t n, uint32_t pos) {
  KeptRows k;
  k.request = r;
  k.row0 = row0;
  k.n = n;
  k.pos = pos;
  return k;
}

void test_passes(std::span<l0::Context* const> ctx) {
  Copy c(ctx);
  const uint32_t b = c.spec.load(c.block, {}), s = c.spec.load(c.step, {});
  CHECK_EQ(b, 0u);
  CHECK_EQ(s, 1u);
  // four blocks of four rows: two row blocks of 8, the 16-row list
  auto p = c.spec.passes(b, asks_of(4, 3));
  CHECK_EQ(p.size(), size_t(1));
  CHECK_EQ(p[0].rows, 16u);
  CHECK_EQ(p[0].requests, 4u);
  CHECK_EQ(p[0].depth, 3u);
  // five requests: more than the 16-row list holds
  p = c.spec.passes(b, asks_of(5, 3));
  CHECK_EQ(p.size(), size_t(1));
  CHECK_EQ(p[0].rows, 32u);
  // nine requests: no list holds them, two passes
  p = c.spec.passes(b, asks_of(9, 3));
  CHECK_EQ(p.size(), size_t(2));
  CHECK_EQ(p[0].requests + p[1].requests, 9u);
  // a step drafter: a pass a stage over the requests that still draft, each priced as the one draft it is
  std::vector<Ask> a = asks_of(2, 3);
  a[1].depth = 1;
  p = c.spec.passes(s, a);
  CHECK_EQ(p.size(), size_t(3));
  CHECK_EQ(p[0].requests, 2u);
  CHECK_EQ(p[1].requests, 1u);
  uint32_t steps = 0;   // what the price book counts
  for (const auto& x : p) steps += x.depth;
  CHECK_EQ(steps, 3u);
  // a list over several requests that takes shorter blocks than a request's own: two deep blocks are two passes
  const mqb::speculation::DraftTable deep{c.n(), 8, 16, {{16, 0, 16, 1, 16}, {16, 0, 16, 4, 8}, {32, 0, 16, 8, 8}}};
  CHECK(mqb::speculation::draft_table_error(deep) == nullptr);
  const mqb::speculation::DraftAsk two_deep[2] = {{0, 16, 0}, {1, 16, 0}}, two_flat[2] = {{0, 4, 0}, {1, 4, 0}};
  const auto deep_passes = mqb::speculation::draft_passes(deep, two_deep);
  CHECK_EQ(deep_passes.size(), size_t(2));
  CHECK_EQ(deep_passes[0].list, 0u);
  CHECK_EQ(deep_passes[1].list, 0u);
  const auto flat_passes = mqb::speculation::draft_passes(deep, two_flat);
  CHECK_EQ(flat_passes.size(), size_t(1));
  CHECK_EQ(flat_passes[0].list, 1u);
  // a depth the kind does not have
  bool threw = false;
  try {
    c.spec.passes(b, asks_of(1, 8));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

// The first `n` nodes of an offer.
std::span<const uint8_t> first(uint32_t n) {
  static constexpr uint8_t kNodes[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  return std::span(kNodes).first(n);
}

void test_block(std::span<l0::Context* const> ctx) {
  Copy c(ctx);
  const uint32_t b = c.spec.load(c.block, {});
  const uint32_t stages = c.n() > 1 ? 2 : 1;
  CHECK_EQ(c.cards.crossed, c.n() > 1 ? 1u : 0u);
  CHECK_EQ(c.cards.retaps, 1u);
  const std::vector<Ask> asks = asks_of(9, 3);
  c.spec.draft(b, asks);
  // two passes that ride together: a submission a stage, every card a list a pass, their candidates chained
  CHECK_EQ(c.cards.runs.size(), size_t(stages));
  for (uint32_t st = 0; st < stages; ++st) {
    const TestCards::Run& r = c.cards.runs[st];
    CHECK_EQ(r.requests.size(), size_t(9));
    CHECK_EQ(r.parts, 2u);
    CHECK_EQ(r.rows, st == 0 && c.n() > 1 ? 27u : 0u);
    for (uint32_t card = 0; card < c.n(); ++card) {
      CHECK_EQ(r.lists[card].size(), size_t(2));
      CHECK(c.name(card, r.lists[card][0]).ends_with("stage" + std::to_string(st)));
      CHECK(c.name(card, r.lists[card][0]).starts_with("pass0"));
      CHECK(c.name(card, r.lists[card][1]).starts_with("pass1"));
    }
  }
  if (c.n() > 1) {   // the join's result stands on every card
    const BlockDrafter& d = *c.block.last;
    for (uint32_t card = 1; card < c.n(); ++card) CHECK(d.parts[card]->ids[0] == d.parts[0]->ids[0]);
    CHECK_EQ(d.parts[0]->ids[0][0], c.n() - 1);   // the last card's share has the largest values
  }
  CHECK_EQ(c.block.last->joins, 2 * stages);
  for (const Ask& k : asks) {
    const DraftTree o = c.spec.offer(b, k.request);
    CHECK_EQ(o.ids.size(), size_t(3));
    const std::vector<uint32_t> ids(o.ids.begin(), o.ids.end());
    const std::vector<double> odds(o.odds.begin(), o.odds.end());
    for (uint32_t j = 0; j < 3; ++j) {
      CHECK_EQ(o.ids[j], k.anchor + j + 1);
      CHECK(o.odds[j] > 0.0 && o.odds[j] < 1.0);
      if (j) CHECK(o.odds[j] < o.odds[j - 1]);
      CHECK_EQ(o.parent[j], j ? uint8_t(j - 1) : mqb::draft_tree::kRoot);
    }
    // with branches: best node first, a node behind its parent, and its trunk is the chain with the chain's odds
    const DraftTree t = c.spec.offer(b, k.request, 6);
    CHECK(t.size() >= 6);
    for (uint32_t n = 0; n < t.size(); ++n) {
      CHECK(t.parent[n] == mqb::draft_tree::kRoot || t.parent[n] < n);
      if (n) CHECK(t.odds[n] <= t.odds[n - 1]);
    }
    std::vector<uint8_t> trunk;
    mqb::draft_tree::trunk(t, trunk);
    CHECK_EQ(trunk.size(), ids.size());
    for (uint32_t j = 0; j < 3; ++j) {
      CHECK_EQ(t.ids[trunk[j]], ids[j]);
      CHECK_EQ(t.odds[trunk[j]], odds[j]);
    }
    // fewer nodes are the first of more
    const std::vector<uint32_t> first(t.ids.begin(), t.ids.begin() + 2);
    const DraftTree few = c.spec.offer(b, k.request, 2);
    CHECK(few.size() < t.size() && std::equal(first.begin(), first.end(), few.ids.begin()));
    CHECK(std::ranges::equal(c.spec.offer(b, k.request).ids, ids));   // and without branches again
  }
  for (auto& t : c.taps_own) {
    CHECK_EQ(t->heard.size(), size_t(9));
    CHECK_EQ(t->heard[0].second.size(), size_t(3));
  }
  // what the model kept: a request's expected odds follow it
  const double before = c.spec.expect(b, 0)[2];
  CHECK_NEAR(c.spec.expect(b, 0)[0], Rate::kStart, 1e-12);
  for (int i = 0; i < 20; ++i) c.spec.checked(b, 0, first(3), first(3));
  CHECK(c.spec.expect(b, 0)[2] > before);
  for (int i = 0; i < 40; ++i) c.spec.checked(b, 0, first(3), {});
  CHECK(c.spec.expect(b, 0)[0] < Rate::kStart);
  CHECK_NEAR(c.spec.expect(b, 1)[0], Rate::kStart, 1e-12);   // another request's are its own
  std::vector<uint8_t> path;   // of a tree the walk's first two drafts
  mqb::draft_tree::trunk(c.spec.offer(b, 1, 6), path);
  path.resize(2);
  c.spec.checked(b, 1, first(6), path);
  CHECK(c.spec.expect(b, 1)[0] > Rate::kStart);
}

void test_step(std::span<l0::Context* const> ctx) {
  Copy c(ctx);
  const uint32_t s = c.spec.load(c.step, {});
  CHECK_EQ(c.cards.crossed, 0u);
  std::vector<Ask> asks = asks_of(2, 3);
  asks[0].stop_below = 0.5;    // its third draft's odds are below: two drafts
  asks[1].depth = 1;
  CHECK(!c.spec.draft_behind(s, asks));   // each stage needs the join before the next
  c.spec.draft(s, asks);
  CHECK_EQ(c.cards.runs.size(), size_t(3));
  CHECK(c.step.last->rows_seen == (std::vector<uint32_t>{2, 1, 1}));
  for (const TestCards::Run& r : c.cards.runs)
    for (uint32_t card = 0; card < c.n(); ++card) CHECK_EQ(r.lists[card].size(), size_t(1));
  CHECK(c.name(0, c.cards.runs[2].lists[0][0]).starts_with("step2"));
  const DraftTree o = c.spec.offer(s, 0);
  CHECK_EQ(o.ids.size(), size_t(2));
  CHECK_EQ(o.ids[0], asks[0].anchor + 1);
  CHECK_EQ(o.ids[1], asks[0].anchor + 2);
  CHECK(o.odds[1] < o.odds[0] && o.odds[1] >= 0.5);
  CHECK(std::ranges::equal(c.spec.offer(s, 0, 6).ids, o.ids));   // a kind without pairs has no branches
  CHECK_EQ(c.spec.offer(s, 1).ids.size(), size_t(1));
  // nine requests are two passes a stage, and they do not ride together: each runs to its end before the next is
  // filled, because they share the place of their tables
  StepDrafter& sd = *c.step.last;
  sd.rows_seen.clear();
  sd.ran = [&] { return c.cards.runs.size(); };
  const size_t ran = c.cards.runs.size();
  c.spec.draft(s, asks_of(9, 1));
  CHECK(sd.rows_seen == (std::vector<uint32_t>{8, 1}));
  CHECK(sd.ran_at_fill == (std::vector<size_t>{ran, ran + 1}));
  CHECK_EQ(c.cards.runs.size(), ran + 2);
  CHECK_EQ(c.spec.offer(s, 8).ids.size(), size_t(1));
  // its follow is recorded into the model's Keep list
  c.spec.record_keep(0, {}, c.cards.now(0));
  CHECK_EQ(c.step.last->parts[0]->kept_into, 1u);
}

void test_follows(std::span<l0::Context* const> ctx) {
  Copy c(ctx);
  const uint32_t b = c.spec.load(c.block, {});
  c.spec.load(c.step, {});
  BlockDrafter& d = *c.block.last;
  // behind a step: every source that follows every row
  std::vector<l0::CmdList*> lists;
  c.spec.behind(0, {}, 8, lists);
  CHECK_EQ(lists.size(), size_t(1));
  CHECK_EQ(c.name(0, lists[0]), std::string("behind"));
  // kept rows put off: once in the front of every card's next submission
  const KeptRows keeps[2] = {kept_rows(3, 0, 2, 50), kept_rows(5, 4, 0, 70)};   // the second kept nothing
  c.spec.kept(keeps, true);
  CHECK(c.cards.runs.empty());
  for (uint32_t card = 0; card < c.n(); ++card) {
    std::vector<Request> also;
    lists.clear();
    c.spec.front(card, lists, also);
    CHECK_EQ(lists.size(), size_t(1));
    CHECK_EQ(c.name(card, lists[0]), std::string("follow"));
    CHECK(also == std::vector<Request>{3});
  }
  CHECK_EQ(d.follows.size(), size_t(1));
  CHECK_EQ(d.follows[0].second.size(), size_t(1));
  CHECK_EQ(d.follows[0].second[0].pos, 50u);
  CHECK_EQ(d.turns[0], 0u);
  std::vector<Request> also;
  lists.clear();
  c.spec.front(0, lists, also);
  CHECK(lists.empty() && also.empty());
  // a commit shortened before anything else ran: the second keep takes the first one's place
  c.spec.kept({keeps, 1}, true);
  const KeptRows fewer[1] = {kept_rows(3, 0, 1, 50)};
  c.spec.kept(fewer, true);
  for (uint32_t card = 0; card < c.n(); ++card) {
    lists.clear();
    c.spec.front(card, lists, also);
    CHECK_EQ(lists.size(), size_t(1));
  }
  CHECK_EQ(d.follows.back().second.size(), size_t(1));
  CHECK_EQ(d.follows.back().second[0].n, 1u);
  // not put off: a submission of its own
  c.spec.kept({keeps, 1}, false);
  CHECK_EQ(c.cards.runs.size(), size_t(1));
  CHECK_EQ(c.cards.runs[0].lists[c.n() - 1].size(), size_t(1));
  CHECK(c.cards.runs[0].requests == std::vector<Request>{3});
  // put off, then a draft: the follow rides in front of the draft's first lists
  c.spec.kept({keeps, 1}, true);
  c.spec.draft(b, asks_of(1, 2));
  CHECK_EQ(c.cards.runs[1].lists[0].size(), size_t(2));
  CHECK_EQ(c.name(0, c.cards.runs[1].lists[0][0]), std::string("follow"));
  CHECK(c.cards.runs[1].requests == (std::vector<Request>{0, 3}));
  // put off, then settled; a reset request's rows are not followed
  const size_t runs = c.cards.runs.size();
  c.spec.kept({keeps, 1}, true);
  c.spec.settle();
  CHECK_EQ(c.cards.runs.size(), runs + 1);
  c.spec.kept({keeps, 1}, true);
  c.spec.reset(3);
  c.spec.settle();
  CHECK_EQ(c.cards.runs.size(), runs + 1);
  for (uint32_t card = 0; card < c.n(); ++card) {
    CHECK(d.parts[card]->resets == std::vector<Request>{3});
    CHECK(c.step.last->parts[card]->resets == std::vector<Request>{3});
  }
  // nor those of a request a stored chat is put into, whose memory the restore writes
  c.spec.kept({keeps, 1}, true);
  c.spec.restoring(3);
  c.spec.settle();
  CHECK_EQ(c.cards.runs.size(), runs + 1);
  for (uint32_t card = 0; card < c.n(); ++card) CHECK(d.parts[card]->resets == std::vector<Request>{3});
}

void test_held(std::span<l0::Context* const> ctx) {
  Copy c(ctx);
  const uint32_t b = c.spec.load(c.block, {});
  BlockDrafter& d = *c.block.last;
  const uint32_t stages = c.n() > 1 ? 2 : 1;
  std::vector<Ask> asks = asks_of(2, 3);
  const KeptRows most[2] = {kept_rows(0, 0, 4, 10), kept_rows(1, 4, 4, 20)};
  const KeptRows kept[1] = {kept_rows(1, 4, 2, 20)};
  const auto ask_and_step = [&] {
    CHECK(c.spec.draft_behind(b, asks));
    c.spec.step(most);
    c.cards.step_submitted();
  };

  // more passes than may wait: refused, nothing done
  CHECK(!c.spec.draft_behind(b, asks_of(9, 3)));
  c.spec.step(most);
  CHECK(!c.cards.have);

  // held, let go, ended
  ask_and_step();
  CHECK(c.cards.held());
  for (uint32_t card = 0; card < c.n(); ++card) {   // behind the gate: the step's follow, then the draft
    CHECK_EQ(c.cards.held_run.lists[card].size(), size_t(2));
    CHECK_EQ(c.name(card, c.cards.held_run.lists[card][0]), std::string("follow.gate"));
    CHECK(c.name(card, c.cards.held_run.lists[card][1]).ends_with("stage0"));
  }
  c.spec.kept(most, true);   // a commit of every row, then shortened before the draft is let go
  c.spec.kept(kept, true);
  const KeptRows none_of_0[1] = {kept_rows(0, 0, 0, 10)};
  c.spec.kept(none_of_0, true);
  std::vector<l0::CmdList*> lists;
  std::vector<Request> also;
  c.spec.front(0, lists, also);
  CHECK(lists.empty());   // the kept rows are the held draft's, not the next submission's
  CHECK_EQ(d.fills, 0u);
  asks[0].anchor = 7000;
  asks[1].anchor = 8000;
  asks[1].pos = 22;
  c.spec.go(asks);
  CHECK_EQ(c.cards.opens, 1u);
  CHECK_EQ(d.fills, 1u);
  CHECK_EQ(d.follows.size(), size_t(1));
  CHECK_EQ(d.follows[0].first.size(), size_t(2));
  CHECK_EQ(d.follows[0].second.size(), size_t(1));
  CHECK_EQ(d.turns[0], 1u);   // behind the gate: apart from a follow in a front
  CHECK_EQ(d.filled[1].anchor, 8000u);
  CHECK_EQ(d.filled[1].pos, 22u);
  CHECK(c.cards.runs.empty());
  const DraftTree o = c.spec.offer(b, 1);   // its end is waited for, its later stages run
  CHECK_EQ(c.cards.ends, 1u);
  CHECK_EQ(c.cards.runs.size(), size_t(stages - 1));
  CHECK_EQ(o.ids.size(), size_t(3));
  CHECK_EQ(o.ids[0], 8001u);

  // dropped: tables of nothing, the gate opened, waited for; the kept rows follow in the next front
  ask_and_step();
  c.spec.kept(kept, true);
  const uint32_t nones = d.nones;
  c.spec.drop();
  CHECK_EQ(d.nones, nones + 1);
  CHECK_EQ(c.cards.opens, 2u);
  CHECK_EQ(c.cards.ends, 2u);
  CHECK_EQ(d.follows.back().second.size(), size_t(0));
  lists.clear();
  c.spec.front(0, lists, also);
  CHECK_EQ(lists.size(), size_t(1));
  for (uint32_t card = 1; card < c.n(); ++card) c.spec.front(card, lists, also);
  CHECK_EQ(c.spec.offer(b, 1).ids[0], 8001u);   // the offer before it stands

  // a kept branch: where the model's lists for it ride behind the gate only, the waiting draft runs with nothing in it
  // and is made when it is let go; where they wait at the gate too it goes on from the branch
  for (const bool orders : {false, true}) {
    c.cards.orders = orders;
    KeptRows branch[1] = {kept_rows(1, 4, 2, 20)};
    branch[0].moved = true;
    ask_and_step();
    const uint32_t gone = d.nones;
    const size_t before = c.cards.runs.size();
    c.spec.kept(branch, true);
    CHECK_EQ(c.cards.held(), orders);
    CHECK_EQ(d.nones, gone + !orders);
    c.spec.go(asks);
    CHECK_EQ(c.spec.offer(b, 1).ids[0], 8001u);
    CHECK_EQ(c.cards.runs.size(), before + (orders ? stages - 1 : stages));
    if (orders) CHECK(d.follows.back().second.size() == 1 && d.follows.back().second[0].moved);
  }
  c.cards.orders = false;

  // the step did not take it: drafted when it is let go
  c.cards.take = false;
  ask_and_step();
  CHECK(!c.cards.held());
  c.spec.kept(kept, true);
  const size_t runs = c.cards.runs.size();
  asks[0].anchor = 9000;
  c.spec.go(asks);
  CHECK_EQ(c.cards.runs.size(), runs + stages);
  CHECK_EQ(c.name(0, c.cards.runs[runs].lists[0][0]), std::string("follow"));   // the kept rows ride in its front
  CHECK_EQ(c.spec.offer(b, 0).ids[0], 9001u);
  c.cards.take = true;

  // a table that cannot be written: the lists run with nothing in them, the error is the caller's
  ask_and_step();
  d.fail_fill = true;
  bool threw = false;
  try {
    c.spec.go(asks);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(!c.cards.held());
  CHECK_EQ(c.cards.opens, 5u);
  c.spec.draft(b, asks);   // and the next draft is a draft
  CHECK_EQ(c.spec.offer(b, 0).ids[0], 9001u);

  // another call before it is let go gives it up, and go() drafts then; without a draft asked for it is refused
  ask_and_step();
  c.spec.settle();
  CHECK(!c.cards.held());
  CHECK_EQ(c.cards.opens, 6u);
  const size_t before = c.cards.runs.size();
  c.spec.go(asks);
  CHECK(c.cards.runs.size() > before);
  CHECK_EQ(c.spec.offer(b, 0).ids[0], 9001u);
  threw = false;
  try {
    c.spec.go(asks);
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHECK(threw);
}

void test_load(std::span<l0::Context* const> ctx) {
  Copy c(ctx);
  CHECK_EQ(c.spec.key(), uint64_t(0));
  CHECK_EQ(c.spec.staged(0, 100, 0, 0).rows, 0u);
  CHECK(!c.spec.reads_taps());
  const uint32_t s = c.spec.load(c.step, {});
  CHECK(!c.spec.reads_taps());
  CHECK_EQ(c.spec.staged(0, 100, 0, 0).rows, 0u);   // a step drafter reads no staged rows
  const uint64_t key_step = c.spec.key();
  CHECK(key_step != 0);
  const uint32_t b = c.spec.load(c.block, {});
  CHECK_EQ(c.spec.sources(), 2u);
  CHECK(c.spec.reads_taps());
  CHECK(c.spec.key() != key_step);
  CHECK_EQ(c.spec.state_bytes(), size_t(16 + 128));
  CHECK_EQ(c.spec.bytes(c.n() - 1), size_t(10 + 1000 + c.n() - 1));
  CHECK_EQ(c.spec.facts(b).name, std::string_view("blocky"));
  // what a kind reads of the model is known before a share is made
  CHECK(c.block.wants({}).layers == (std::vector<uint32_t>{1, 3}) && c.step.wants({}).layers.empty());
  CHECK(wants_taps(c.block.number()) && wants_head(c.step.number()) && !wants_taps(c.step.number()));
  // a chat's pieces: the sources' one behind the other
  std::vector<mqb::mnemosyne::CopyPiece> pieces;
  c.spec.state_pieces(2, 0, 500, 4096, false, false, pieces);
  CHECK_EQ(pieces.size(), size_t(2));
  CHECK_EQ(pieces[0].at, size_t(4096 + 2));
  CHECK_EQ(pieces[1].at, size_t(4096 + 16 + 2));
  // the rows a prompt call stages: the window before the point the drafter goes on from, on to the call's end
  CHECK_EQ(c.spec.staged(0, 100, 0, 0).from, 36u);
  CHECK_EQ(c.spec.staged(0, 100, 0, 0).rows, 64u);
  CHECK_EQ(c.spec.staged(0, 100, 80, 0).from, 16u);
  CHECK_EQ(c.spec.staged(0, 100, 80, 0).rows, 84u);
  CHECK_EQ(c.spec.staged(200, 50, 0, 0).from, 200u);
  // the staged rows go to the block kind alone; rows that end at a snapshot point wait for the saves of what they
  // write over first
  PromptTaps staged;
  staged.request = 2;
  staged.n = 64;
  c.spec.record_prompt(0, staged, c.cards.now(0), nullptr, 0);
  CHECK(c.cards.waited.empty());
  staged.snap = true;
  c.spec.record_prompt(0, staged, c.cards.now(0), nullptr, 0);
  CHECK_EQ(c.cards.waited.size(), size_t(1));
  CHECK_EQ(c.block.last->parts[0]->prompts.size(), size_t(2));
  // unload: its number is free, the model's tapping lists are recorded again, the key is the other's alone
  const uint32_t retaps = c.cards.retaps;
  c.spec.unload(b);
  CHECK(!c.spec.loaded(b) && c.spec.loaded(s));
  CHECK_EQ(c.cards.retaps, retaps + 1);
  CHECK_EQ(c.spec.key(), key_step);
  bool threw = false;
  try {
    c.spec.draft(b, asks_of(1, 1));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  CHECK_EQ(c.spec.load(c.block, {}), b);
  // a kind that does not fit says why
  c.block.fit = false;
  threw = false;
  try {
    c.spec.load(c.block, {});
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("its taps are others") != std::string::npos;
  }
  CHECK(threw);
  CHECK_EQ(c.spec.sources(), 2u);
}

}  // namespace

// A drafting layer's draw over a vocabulary: the id and its share of the softmax as a plain walk over every id gives
// them, whole or in the shares of two and four cards, for sharp rows and flat ones.
void test_drawn_shares() {
  constexpr uint32_t V = 200000;
  std::mt19937_64 g(5);
  std::normal_distribution<float> normal(0.0f, 2.5f);
  std::vector<float> row(V);
  for (uint32_t r = 0; r < 12; ++r) {
    for (float& v : row) v = normal(g);
    if (r % 2)
      for (uint32_t t = 0; t < 3; ++t) row[g() % V] = 18.0f + float(t);
    const float T = r % 3 == 0 ? 1.0f : r % 3 == 1 ? 0.6f : 1.4f;
    const uint64_t seed = 900 + r;
    const uint32_t pos = 77 * r;
    const float most = *std::ranges::max_element(row);
    std::vector<double> x(V);
    for (uint32_t i = 0; i < V; ++i) {
      const double u = common::murmur3_uniform(seed, pos + mqb::speculation::kNoiseSalt, i);
      x[i] = double(row[i] - most) / T - std::log(-std::log1p(-u));
    }
    const uint32_t id = uint32_t(std::ranges::max_element(x) - x.begin());
    double sum = 0.0;
    for (const double v : x) sum += std::exp(v - x[id]);
    for (const uint32_t cards : {1u, 2u, 4u}) {
      std::vector<mqb::speculation::RowShare> shares;
      for (uint32_t c = 0; c < cards; ++c)
        shares.push_back({V / cards * c, std::span<const float>(row).subspan(V / cards * c, V / cards)});
      const mqb::speculation::Drawn d = mqb::speculation::draw_shares(shares, T, seed, pos);
      CHECK_EQ(d.id, id);
      CHECK(std::abs(d.p * sum - 1.0) < 0.01);
    }
  }
}

int main() {
  test_drawn_shares();
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::silent(true);
  l0::Context first(0);
  std::vector<std::unique_ptr<l0::Context>> views;
  std::vector<l0::Context*> all{&first};
  for (uint32_t r = 1; r < 4; ++r) {
    views.push_back(std::make_unique<l0::Context>(first, r));
    all.push_back(views.back().get());
  }
  for (const uint32_t n : {1u, 2u, 4u}) {
    const std::span<l0::Context* const> ctx(all.data(), n);
    test_passes(ctx);
    test_block(ctx);
    test_step(ctx);
    test_follows(ctx);
    test_held(ctx);
    test_load(ctx);
    std::printf("speculation_engine_test: %u card%s ok\n", n, n == 1 ? "" : "s");
  }
  return 0;
}
