// Qwen4-35B-A3B's and Qwen3.8-Flash-Next's family (model/qwen4) through the card engine, the conductor and XMXCaesar,
// as a server drives them, on the Level Zero driver that is not there: no card opens and nothing computes, so this
// holds what the host does - every list is recorded with every argument bound, every prompt cut records and ends, the
// cards' crossings meet, a saved request's pieces cover its image, which is one for all cards.
//   qwen4_family_test <a checkpoint of the family>     (SKIP 77 without it)
//   - prompts of one request and of several in one chunk, with snapshot points, both prompt passes, both K/V forms
//   - every card's n-gram gather hashes with the whole vocabulary's constants, a prompt's and a step's
//   - every step list of the table over its requests, every number of kept rows, the rows' best ids
//   - every list of draft trees, with kept paths that move rows and with chains
//   - the MTP head's lists over one request and several, up to all at once, and the rows a block drafter reads
//   - a step's rows are the head's too, and none of a request that has a place in the step but no rows
//   - the int8 prompt pass multiplies the residuals in the same form with little card memory left and with much, with the
//     MTP head and without
//   - a second copy in the process reads the first one's host tables, also when
//     the first is gone or the second has another context
//   - a request saved at a snapshot point from its image and where it lives, and loaded into another
//   - a load whose card reads a page of the n-gram table wrong is refused
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <tuple>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/qwen4/checkpoint.h"
#include "model/flash_next/ngram/hash.h"
#include "model/flash_next/ngram/table.h"
#include "mqb/blocks/control.h"
#include "mqb/loader/snapshot.h"
#include "model/chunk_width.h"
#include "model/qwen4/card.h"
#include "model/qwen4/copy.h"
#include "qwen4_null.h"
#include "model/registry.h"
#include "mqb/engine/conductor.h"
#include "mqb/engine/copy.h"
#include "mqb/engine/copy_seats.h"
#include "mqb/engine/sides/prompt_copy.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/xmx_caesar.h"
#include "mqb/speculation/speculation_engine.h"
#include "mqb/mnemosyne/kv_form.h"

namespace {
using model::ListRole;
using model::ListRow;
using mqb::engine::Conductor;

struct Case {
  const char* name;
  uint32_t cards, requests, drafter, draft_most;
  model::KvForm kv;
  model::PromptPass pass;
  bool on_cards;   // memory for every expert; else they lie in host memory
  bool trees = false;   // the drafts may branch
};

std::vector<uint32_t> text(uint32_t n, uint32_t seed) {
  std::vector<uint32_t> ids(n);
  for (uint32_t i = 0; i < n; ++i) ids[i] = (seed * 7919 + i * 104729) % 200000 + 10;
  return ids;
}

// The conductor's prompt side with a block drafter's window: the staged rows it is handed are counted, a card each.
class Tapping final : public mqb::prefill::Copy {
 public:
  Tapping(mqb::engine::PromptCopy& c, uint32_t window) : c_(c), window_(window) {}
  uint32_t cards() const override { return c_.cards(); }
  mqb::prefill::PromptUnits& units(uint32_t card) override { return c_.units(card); }
  mqb::fiber::UbersMeerFiber::Exchange& exchange() override { return c_.exchange(); }
  mqb::fiber::UbersMeerFiber::Lists& lists() override { return c_.lists(); }
  uint32_t pos(uint32_t r) const override { return c_.pos(r); }
  uint32_t max_len() const override { return c_.max_len(); }
  mqb::prefill::Embedding embedding() const override { return c_.embedding(); }
  const mqb::media_tower::Placed* media(uint32_t request) const override { return c_.media(request); }
  void reserve(uint32_t r, uint32_t to) override { c_.reserve(r, to); }
  void flush(uint32_t r) override { c_.flush(r); }
  uint32_t window() const override { return window_; }
  void reset_taps(uint32_t) override {}
  void record_taps(uint32_t card, uint32_t, uint32_t, uint32_t n, uint32_t,
                   const mqb::prefill::PromptUnits::Staged& staged) override {
    if (card == 0) {
      CHECK(staged.rows != nullptr && staged.scratch != nullptr);
      rows += n;
    }
  }
  uint32_t joined_head(uint32_t r) override { return c_.joined_head(r); }
  void image_free(uint32_t card, void* base, size_t bytes) override { c_.image_free(card, base, bytes); }
  void storing(uint32_t r, bool image) override { c_.storing(r, image); }
  void stored_wait(uint32_t r) override { c_.stored_wait(r); }
  void lose(uint32_t r) override { c_.lose(r); }
  uint64_t timeout_ns() const override { return c_.timeout_ns(); }
  [[noreturn]] void fail(const std::string& what) override { c_.fail(what); }
  uint64_t rows = 0;

 private:
  mqb::engine::PromptCopy& c_;
  uint32_t window_;
};

void run(const model::CheckpointFacts& facts, std::span<l0::Context* const> all, const Case& t) {
  ze_null::clear();
  const std::span<l0::Context* const> ctx = all.first(t.cards);
  const model::ModelFamily* const family = model::family_of(facts);
  CHECK(family != nullptr);
  if (!family->info().settings->splits.find(t.cards)) {
    std::printf("qwen4_family_test: %s: not a copy of this model\n", t.name);
    return;
  }
  static constexpr std::array<uint32_t, 3> kLayers{0, 1, 2};
  const bool taps = mqb::speculation::wants_taps(t.drafter);
  model::CopyAsk ask;
  ask.max_len = 16384;
  ask.requests = t.requests;
  ask.pool_pages = t.requests * mqb::mnemosyne::kv_pages(ask.max_len);
  ask.kv = t.kv;
  ask.pass = t.pass;
  ask.drafter = t.drafter;
  ask.draft_most = t.draft_most;
  if (taps) ask.taps = {kLayers, 2048};
  ask.draft_trees = t.trees;
  ask.deterministic = false;
  ask = model::settled(family->info(), ask, t.cards);

  // a launch asks for its hook when its list is recorded, so both stand before the lists of the start
  // where the second stage of the best ids writes them is built into it: one request's list of more than 8 rows into the
  // wide words, every request's rows of a shared list into its own first ones
  std::set<std::string> wide, narrow;
  std::set<std::string>* seen = nullptr;
  std::mutex seen_mutex;   // the cards' lists are recorded side by side
  const std::string stage = t.cards > 1 ? "cards_step_argmax_stage2" : "head_argmax_stage2";
  ze_null::kernel(stage, [&](const ze_null::Launch& l) {
    const std::lock_guard lock(seen_mutex);
    if (seen) seen->insert(l.binary);
    return true;
  });
  // the drafting layer's words by address, their request, and the rows its cache's writer had of each in the last step
  std::map<const void*, uint32_t> head_words;
  std::map<uint32_t, uint32_t> head_rows;
  const char* const writer = t.kv == model::KvForm::Int8 ? "attention_step_prep_kv8" : "attention_step_prep";
  ze_null::kernel(writer, [&](const ze_null::Launch& l) {
    const std::lock_guard lock(seen_mutex);
    for (const auto& [arg, p] : l.ptrs)
      if (const auto at = head_words.find(p); at != head_words.end()) {
        mqb::blocks::Control c;
        ze_null::read(p, &c, sizeof(c));
        head_rows[at->second] = c.n_active;
      }
    return true;
  });
  uint32_t moves = 0;   // the launches that move a kept path's rows
  ze_null::kernel("drafter_tree_move_rows", [&](const ze_null::Launch&) {
    const std::lock_guard lock(seen_mutex);
    ++moves;
    return true;
  });
  // The launches that write the prompt attention's rows, in their order: the first row's address in head 0's slot, the rows
  // it owns, the rows it writes (the dense form whole blocks of 8, the sparse one its own), the rows of a head's slot, its
  // turn on its list.
  struct Attends {
    uint32_t card;
    const uint8_t* out;
    uint32_t rows, writes, slot;
    uint64_t turn;
  };
  constexpr uint32_t kOutRow = 256 * sizeof(float), kBlock = 8;
  std::vector<Attends> attends;
  for (const auto& [entry, out] : {std::pair("attention_prompt", 3u), std::pair("attention_prompt_kv8", 5u)})
    ze_null::kernel(entry, [&, out](const ze_null::Launch& l) {
      const std::lock_guard lock(seen_mutex);
      const uint32_t rows = l.value<uint32_t>(out + 2);
      attends.push_back({l.card, l.ptr(out), rows, (rows + kBlock - 1) / kBlock * kBlock, l.value<uint32_t>(out + 3),
                         l.turn});
      return true;
    });
  ze_null::kernel("sparse_attention_prompt", [&](const ze_null::Launch& l) {
    const std::lock_guard lock(seen_mutex);
    attends.push_back({l.card, l.ptr(4) + size_t(l.value<uint32_t>(5)) * kOutRow, l.groups[0], l.groups[0],
                       l.value<uint32_t>(6), l.turn});
    return true;
  });
  std::vector<size_t> spare(t.cards);
  for (uint32_t r = 0; r < t.cards; ++r) {
    const model::FamilyCard::Memory least = family->plan(facts, ask, r, t.cards);
    CHECK(least.weights > 0 && least.host > 0);
    if (t.on_cards) spare[r] = least.host + (size_t(2) << 30);
  }
  if (t.on_cards) {   // the prompt scratch as wide as a start with this memory plans it
    const model::Cut& of = *family->info().settings->prompt.cut.find(t.cards);
    const bool int8 = t.pass == model::PromptPass::L0Int8;
    ask.chunk_rows = model::planned_width(
        ask.chunk_rows, int8 && of.wide_l0_int8 ? of.wide_l0_int8->wider : of.wider, ask.max_len,
        [&](uint32_t rows) {
          model::CopyAsk at = ask;
          at.chunk_rows = rows;
          return family->at_width(facts, at, spare);
        },
        [](uint32_t, uint32_t) { return true; });
  }
  mqb::engine::CopySeats seats(ctx);
  std::vector<model::CardSeat> seat = seats.add(family->crossings(ask, t.cards));
  for (uint32_t r = 0; r < t.cards; ++r) seat[r].spare_bytes = spare[r];
  const std::vector<std::unique_ptr<model::FamilyCard>> shares = family->cards(ctx, facts, ask, seat);
  std::vector<model::FamilyCard*> share;
  std::vector<std::unique_ptr<mqb::engine::card::Card>> engines;
  for (uint32_t r = 0; r < t.cards; ++r) {
    share.push_back(shares[r].get());
    engines.push_back(std::make_unique<mqb::engine::card::Card>(*ctx[r], *shares[r], seat[r], ask));
    engines.back()->record_start();
  }
  Conductor cards(ctx, std::move(engines), seats, {ask.requests, ask.pool_pages, mqb::mnemosyne::kv_pages(ask.max_len)});
  cards.set_bounds_ms(60000);
  for (uint32_t r = 0; r < t.requests; ++r) cards.reset(r);

  // the prompt, cut as the model's settings say
  const model::Settings& settings = *family->info().settings;
  const bool int8 = t.pass == model::PromptPass::L0Int8;
  const mqb::prefill::Pass pass = int8 ? mqb::prefill::Pass::L0Int8 : mqb::prefill::Pass::L0;
  const mqb::prefill::Cut cut = mqb::prefill::cut_of(settings, t.cards, pass, false);
  mqb::engine::PromptCopy::Shape shape;
  shape.lanes = cut.lanes;
  shape.joined = cut.joined;
  shape.waits = model::Wait::Word;
  shape.max_len = ask.max_len;
  shape.embedding.vocab = family->info().vocab;
  mqb::engine::PromptCopy prompt(cards, ctx, share, nullptr, shape);
  Tapping tapped(prompt, taps ? ask.taps.window : 0);
  mqb::prefill::XMXCaesar xmx(tapped, cut, [&](uint32_t rows, uint32_t chunks) {
    return mqb::fiber::UbersMeerFiber::of(settings, t.cards, rows, int8, chunks);
  }, pass);
  std::vector<std::vector<uint8_t>> kept;
  const auto save = [&](uint32_t request) {
    kept.emplace_back(cards.state_bytes());
    cards.save_state(request, kept.back().data());
  };
  const auto read = [&](std::vector<mqb::prefill::Run> runs) {
    mqb::prefill::Call call;
    call.runs = runs;
    call.stored = [&](uint32_t request, uint32_t at) {
      std::vector<mqb::mnemosyne::CopyPiece> pieces;
      for (uint32_t r = 0; r < t.cards; ++r) shares[r]->state_pieces(request, at, false, true, pieces);
      CHECK(!pieces.empty());
      // one image for all cards: what a card wrote of the state is found where another card reads it
      const uint8_t* image = nullptr;
      for (const mqb::mnemosyne::CopyPiece& p : pieces) {
        if (p.zero) continue;
        if (!image) image = p.dev - p.at;
        CHECK(p.dev - p.at == image);
      }
    };
    const mqb::prefill::Read out = prompt.read(xmx, call);
    CHECK(!out.lost);
    for (size_t k = 0; k < runs.size(); ++k) {
      CHECK_EQ(out.rows[k], uint32_t(runs[k].ids.size()));
      if (runs[k].last) cards.set_pending(runs[k].request, xmx.head(runs[k].request));
    }
  };
  const std::vector<uint32_t> longer = text(9001, 1), a = text(700, 2), b = text(1300, 3), c = text(65, 4);
  const std::array<uint32_t, 2> points{2048, 8960};
  read({{.request = 0, .ids = longer, .last = true, .snaps = points}});
  // a walk holds chunks whose rows the cards split beside one that every card computes whole (the narrow scratch beside
  // the experts in host memory cuts the prompt into more chunks than a walk has)
  if (t.cards > 1 && t.on_cards) {
    uint32_t split = 0, whole = 0;
    for (const mqb::prefill::Chunk& x : xmx.last_plan().chunks) ++(x.split.split() ? split : whole);
    CHECK(split > 0 && whole > 0 && xmx.last_plan().walks.size() == 1);
  }
  if (taps) CHECK(tapped.rows >= 2048);
  save(0);
  // Several prompts in one call, their first chunk full but for a few rows behind a short prompt: no launch of the
  // attention writes behind its head's slot, nor over a row of another prompt that is there already, and one whose rows
  // another wrote over before begins once that one is done.
  if (t.requests >= 8) {
    const std::array<uint32_t, 7> n{29, 314, 27, 23, 25, 4986, 28};
    std::vector<std::vector<uint32_t>> ids;
    std::vector<mqb::prefill::Run> runs;
    for (uint32_t k = 0; k < n.size(); ++k) ids.push_back(text(n[k], 10 + k));
    for (uint32_t k = 0; k < n.size(); ++k) runs.push_back({.request = k + 1, .ids = ids[k], .last = true, .to_read = n[k]});
    attends.clear();
    read(runs);
    uint32_t behind = 0, over = 0;   // the launches whose last block reaches behind their chunk's rows, and into another's
    for (uint32_t r = 0; r < t.cards; ++r) {
      std::vector<Attends> of;
      for (const Attends& x : attends)
        if (x.card == r) of.push_back(x);
      CHECK(!of.empty());
      const uint8_t* const first = std::ranges::min(of, {}, &Attends::out).out;
      struct Written {
        uint32_t from, to, end;   // its rows [from, to), what it wrote [from, end)
        uint64_t turn;
      };
      std::vector<Written> written;   // the layer's so far
      for (const Attends& x : of) {
        const uint32_t from = uint32_t((x.out - first) / kOutRow);
        const Written now{from, from + x.rows, from + x.writes, x.turn};
        // rows that have their values already: the next layer's, or the next chunk's
        if (std::ranges::any_of(written, [&](const Written& w) { return w.from < now.to && now.from < w.to; })) written.clear();
        CHECK(now.end <= x.slot);
        behind += now.end > x.slot - kBlock;
        for (const Written& w : written) {
          CHECK(w.to <= now.from || w.from >= now.end);
          if (w.end <= now.from || w.from >= now.to) continue;
          ++over;
          CHECK(now.turn > w.turn);
        }
        written.push_back(now);
      }
    }
    if (t.cards > 1) CHECK(behind > 0);
    CHECK(over > 0);
    for (uint32_t r = 1; r < t.requests; ++r) cards.reset(r);
  }
  if (t.requests > 2) {
    const std::array<uint32_t, 1> at{640};
    read({{.request = 1, .ids = a, .last = true, .snaps = at}, {.request = 2, .ids = b, .last = true}});
  }
  for (uint32_t r = t.requests > 2 ? 3 : 1; r < t.requests; ++r) read({{.request = r, .ids = c, .last = true}});

  // every step list of the table, over its fewest requests and its most
  const std::span<const ListRow> table = cards.card(0).table();
  // several requests share a step where every expert is on the cards
  if (t.on_cards && t.requests > 1)
    CHECK(std::ranges::any_of(table, [](const ListRow& x) { return x.role == ListRole::Step && x.most > 1; }));
  if (mqb::speculation::wants_head(t.drafter)) {
    auto& last = static_cast<model::qwen4::Card&>(*shares[t.cards - 1]);
    for (uint32_t r = 0; r < t.requests; ++r) head_words[last.request(r).head_control->card] = r;
  }
  uint32_t steps = 0;
  const auto step = [&](uint32_t list, uint32_t n, uint32_t keep, bool best) {
    const ListRow& row = table[list];
    seen = row.most <= 1 && row.rows > 8 ? &wide : &narrow;
    std::vector<std::vector<uint32_t>> ids(n);
    std::vector<mqb::engine::Run> runs;
    std::vector<mqb::engine::Keep> keeps;
    for (uint32_t k = 0; k < n; ++k) {
      const uint32_t rows = std::min(uint32_t(row.deal[k]), t.draft_most + 1);
      ids[k] = text(rows, 10 + k);
      ids[k][0] = cards.pending(k);
      runs.push_back({k, ids[k], {}});
      keeps.push_back({k, std::min(keep, rows), 11 + k, {}});
    }
    head_rows.clear();
    cards.step(list, runs, best);
    for (const auto& [request, rows] : head_rows) CHECK_EQ(rows, request < n ? uint32_t(row.deal[request]) : 0u);
    if (!head_words.empty())
      for (uint32_t k = 0; k < n; ++k) CHECK(head_rows.contains(k));
    if (best) CHECK(cards.best().width > 0);
    cards.keep(keeps);
    ++steps;
    seen = nullptr;
  };
  for (uint32_t i = 0; i < table.size(); ++i) {
    if (table[i].role != ListRole::Step) continue;
    if (table[i].upto) {   // the first position with the MTP head
      cards.reset(t.requests - 1);
      cards.set_pending(t.requests - 1, 5);
      const std::array<uint32_t, 1> id{5};
      const mqb::engine::Run one{t.requests - 1, id, {}};
      cards.step(i, {&one, 1});
      const mqb::engine::Keep k{t.requests - 1, 1, 6, {}};
      cards.keep({&k, 1});
      continue;
    }
    const uint32_t least = std::max(1u, table[i].least), most = std::max(1u, table[i].most);
    for (uint32_t keep = 1; keep <= std::min(table[i].rows, t.draft_most + 1); ++keep) step(i, least, keep, false);
    step(i, most, 1, true);
  }
  CHECK(std::ranges::none_of(wide, [&](const std::string& b) { return narrow.contains(b); }));

  // One request's own lists with all their rows, behind each other: whatever number of rows each keeps, the next one's n-gram
  // rows are the ones of the ids that stand. Kept whole and then shortened too, as a commit cut before anything ran.
  model::qwen4::Copy& copy = static_cast<model::qwen4::Card&>(*shares[0]).copy();
  if (!copy.rows.empty()) {
    const model::Qwen4ExpDesc& d = copy.loaded.desc;
    const std::vector<uint64_t> sizes = model::qwen4::q4_ple_primes(d.ple_base, d.ple_heads, 0),
                                offsets = model::qwen4::q4_ple_offsets(sizes);
    const std::array<uint64_t, 3> mult = model::qwen4::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
    std::vector<uint32_t> said;   // the ids that stand, from this part's first step on
    uint32_t deepest = 0, turn = 0;
    for (uint32_t i = 0; i < table.size(); ++i) {
      if (table[i].role != ListRole::Step || table[i].most > 1 || table[i].upto) continue;
      const uint32_t n = table[i].rows;
      deepest = std::max(deepest, n);
      for (const bool again : {false, true})
        for (uint32_t keep = 1; keep <= n; ++keep) {
          std::vector<uint32_t> ids = text(n, 100 + ++turn);
          ids[0] = cards.pending(0);
          const mqb::engine::Run one{0, ids, {}};
          cards.step(i, {&one, 1});
          std::vector<uint32_t> all = said;
          all.insert(all.end(), ids.begin(), ids.end());
          for (size_t m = said.size() < 2 ? 2 : 0; m < n; ++m) {
            const size_t at = said.size() + m;
            const auto want = model::qwen4::q4_ple_ids(all[at], all[at - 1], all[at - 2], mult, sizes, offsets);
            CHECK(std::equal(want.begin(), want.end(), copy.rows[0].stage->staged_ids(uint32_t(m))));
          }
          const mqb::engine::Keep whole{0, n, 31, {}}, part{0, keep, 32 + turn, {}};
          if (again) cards.keep({&whole, 1});
          cards.keep({&part, 1});
          said.insert(said.end(), ids.begin(), ids.begin() + keep);
        }
    }
    std::printf("qwen4_family_test: %s: the n-gram rows of %u lists of up to %u rows behind each other OK\n", t.name, turn, deepest);
  }

  // every list of draft trees: trees of any shape, a kept path that leaves the first chain, and a chain
  uint32_t trees = 0;
  if (t.trees && !std::ranges::contains(table, ListRole::Tree, &ListRow::role))
    std::printf("qwen4_family_test: %s: this build has no kernels for draft trees, its lists take chains\n", t.name);
  else if (t.trees) {
    CHECK(std::ranges::any_of(table, [](const ListRow& x) { return x.role == ListRole::Tree && x.most == 0; }));
    if (t.requests > 1 && t.on_cards)
      CHECK(std::ranges::any_of(table, [](const ListRow& x) { return x.role == ListRole::Tree && x.most > 1; }));
    std::mt19937 random(3);
    uint32_t before = 0;
    bool moved = false;   // the keep before the step at hand moves rows: its lists have run once that step has
    for (uint32_t i = 0; i < table.size(); ++i) {
      if (table[i].role != ListRole::Tree) continue;
      for (const uint32_t n : {std::max(1u, table[i].least), std::max(1u, table[i].most)})
        for (uint32_t turn = 0; turn < 4; ++turn, ++trees) {
          std::vector<std::vector<uint32_t>> ids(n);
          std::vector<std::vector<uint8_t>> parent(n), path(n);
          std::vector<mqb::engine::Run> runs;
          std::vector<mqb::engine::Keep> keeps;
          bool moves_now = false;
          for (uint32_t k = 0; k < n; ++k) {
            const uint32_t width = table[i].deal[k], rows = turn == 0 ? width : 1 + random() % width;
            ids[k] = text(rows, 20 + k + turn);
            ids[k][0] = cards.pending(k);
            parent[k].assign(rows, 0);   // turn 0: every draft behind the pending id, the last one kept
            for (uint32_t r = 1; turn && r < rows; ++r) parent[k][r] = uint8_t(turn == 1 ? r - 1 : random() % r);
            for (uint32_t r = rows - 1; r; r = parent[k][r]) path[k].insert(path[k].begin(), uint8_t(r));
            path[k].insert(path[k].begin(), 0);
            for (uint32_t d = 0; d < path[k].size(); ++d) moves_now = moves_now || path[k][d] != d;
            runs.push_back({k, ids[k], parent[k]});
            keeps.push_back({k, uint32_t(path[k].size()), 21 + k, path[k]});
          }
          cards.step(i, runs, turn == 3);
          CHECK((moves != before) == moved);
          before = moves;
          moved = moves_now;
          cards.keep(keeps);
        }
    }
    CHECK(trees > 0);
  }

  // the drafting layer's lists: every number of requests, each step of a chain
  uint32_t drafts = 0;
  if (mqb::speculation::wants_head(t.drafter)) {
    std::vector<mqb::speculation::StepHead*> heads;
    for (uint32_t r = 0; r < t.cards; ++r) heads.push_back(shares[r]->taps().step_head());
    CHECK(heads[0] != nullptr);
    std::vector<uint32_t> who(t.requests);
    std::iota(who.begin(), who.end(), 0u);
    // the rows of logits whose odds a list computes, which are the rows a sampled draft is drawn from
    std::mutex mu;
    std::multiset<const void*> computed;
    ze_null::kernel("drafter_mtp_confidence_stage1", [&](const ze_null::Launch& l) {
      const std::scoped_lock lock(mu);
      computed.insert(l.ptr(0));
      return true;
    });
    // what each request's row of a step is made from: its id, its position and where its keys lie
    struct Inputs {
      std::vector<uint32_t> ids;
      std::vector<std::tuple<uint32_t, const void*, const void*>> places;
      bool operator==(const Inputs&) const = default;
    } inputs;
    const auto words = [](const ze_null::Launch& l) {
      mqb::blocks::Control c;
      ze_null::read(l.ptr(0), &c, sizeof(c));
      return c;
    };
    ze_null::kernel("drafter_mtp_fuse_norm", [&, words](const ze_null::Launch& l) {
      const std::scoped_lock lock(mu);
      const mqb::blocks::Control c = words(l);
      const uint32_t* const ids = l.groups[1] > 8 ? c.wide_cur : c.cur_token;   // where a build of so many rows reads them
      for (uint32_t m = 0; m < std::min(c.n_active, l.groups[1]); ++m) inputs.ids.push_back(ids[m]);
      return true;
    });
    ze_null::kernel("sparse_attention_select_prep", [&, words](const ze_null::Launch& l) {
      const std::scoped_lock lock(mu);
      inputs.places.emplace_back(words(l).pos, l.ptr(5), l.ptr(6));
      return true;
    });
    std::vector<uint64_t> reads;   // the turns of the launches that read the requests' caches
    ze_null::kernel("sparse_attention_step", [&](const ze_null::Launch& l) {
      const std::scoped_lock lock(mu);
      reads.push_back(l.turn);
      return true;
    });
    const auto draft = [&](std::span<const uint32_t> of, uint32_t s, uint32_t most) {
      const uint32_t n = uint32_t(of.size());
      const mqb::speculation::StepList list{most, s, of};
      std::vector<l0::CmdList> lists;
      for (uint32_t r = 0; r < t.cards; ++r) {
        std::vector<mqb::speculation::StepHead::Row> rows;
        for (const uint32_t k : of) rows.push_back({k, cards.pos(k) + s, 12 + 5 * k + s});
        heads[r]->set(list, rows);
        CHECK(heads[r]->grouped());
        l0::CmdList& l = lists.emplace_back(l0::CmdList::regular_grouped(*ctx[r]));
        for (const model::ListWords& w : heads[r]->words(list)) l.copy(w.card, w.host, w.bytes);
        heads[r]->record(list, l);
        for (const model::ListWords& w : heads[r]->words(list)) l.copy(w.host, w.card, w.bytes);
        l.close();
      }
      cards.call(list.requests,
                 [&](uint32_t r, std::vector<ze_command_list_handle_t>& out) { out.push_back(lists[r].handle()); },
                 "a draft", [&](uint32_t r) { return heads[r]->found(list); });
      for (uint32_t r = 0; r < t.cards; ++r) CHECK(heads[r]->stat(list) != nullptr);
      std::multiset<const void*> read;
      for (uint32_t r = 0; r < t.cards; ++r)
        for (uint32_t k = 0; k < n; ++k) read.insert(heads[r]->logits(list, k));
      CHECK(read == std::exchange(computed, {}));
      CHECK(reads.size() == n && std::ranges::count(reads, reads[0]) == n);   // side by side, a request each
      reads.clear();
      ++drafts;
      return std::exchange(inputs, {});
    };
    for (uint32_t s = 0; s < std::min(heads[0]->depth(), t.draft_most); ++s) {
      std::vector<Inputs> alone;
      for (uint32_t k = 0; k < t.requests; ++k) alone.push_back(draft(std::span(who).subspan(k, 1), s, 1));
      // a list of several requests makes every row from what the request's own list does; each with as many requests as it
      // has rows and with the fewest that no shorter list takes
      uint32_t shorter = 0;
      for (const uint32_t rows : heads[0]->rows()) {
        for (const uint32_t n : std::set<uint32_t>{shorter + 1, std::min(rows, t.requests)}) {
          Inputs each;
          for (uint32_t k = 0; k < n; ++k) {
            CHECK(alone[k].ids.size() == 1 && alone[k].places.size() == 1);
            each.ids.append_range(alone[k].ids);
            each.places.append_range(alone[k].places);
          }
          CHECK(draft(std::span(who).first(n), s, rows) == each);
        }
        shorter = rows;
      }
      if (t.on_cards) CHECK(shorter >= t.requests);   // one pass drafts for all of them
    }
    for (const char* const entry : {"drafter_mtp_confidence_stage1", "drafter_mtp_fuse_norm", "sparse_attention_select_prep",
                                    "sparse_attention_step"})
      ze_null::kernel(entry, [](const ze_null::Launch&) { return true; });
  }

  // a request's state and rows out, and into another request
  const uint32_t to = t.requests - 1, at = cards.pos(0);
  save(0);
  std::vector<uint8_t> rows(cards.kv_bytes(at));
  cards.save_kv(0, 0, at, rows.data());
  cards.copier().save_wait();
  cards.reset(to);
  CHECK(cards.take_pages(to, at));
  cards.load_kv(to, 0, at, rows.data());
  cards.load_state(to, kept.back().data(), at);
  cards.set_pending(to, 7);
  for (uint32_t i = 0; i < table.size(); ++i)
    if (table[i].role == ListRole::Step && table[i].most == 0 && !table[i].upto) {
      const std::array<uint32_t, 1> id{7};
      const mqb::engine::Run one{to, id, {}};
      cards.step(i, {&one, 1});
      const mqb::engine::Keep k{to, 1, 8, {}};
      cards.keep({&k, 1});
      break;
    }
  ze_null::kernel(writer, [](const ze_null::Launch&) { return true; });
  std::printf("qwen4_family_test: %s: %zu lists, %u steps, %u with trees, %u drafts, %zu chunks last OK\n", t.name, table.size(),
              steps, trees, drafts, xmx.last_plan().chunks.size());
}

// Two copies of one card each, as a server with a copy a card holds them.
// The launches of a prompt's residual products by card and entry, on a copy with `room` bytes a card beyond its plan, and
// the card memory its shares hold as weights.
using Products = std::map<std::pair<uint32_t, std::string>, uint32_t>;
std::pair<Products, size_t> residuals(const model::CheckpointFacts& facts, std::span<l0::Context* const> ctx, model::PromptPass pass,
                                      uint32_t drafter, size_t room) {
  const model::ModelFamily& family = *model::family_of(facts);
  model::CopyAsk ask;
  ask.max_len = 16384;
  ask.pool_pages = mqb::mnemosyne::kv_pages(ask.max_len);
  ask.pass = pass;
  ask.drafter = drafter;
  ask.draft_most = drafter ? 3 : 0;
  ask = model::settled(family.info(), ask, uint32_t(ctx.size()));
  std::vector<size_t> spare(ctx.size());
  for (uint32_t r = 0; r < ctx.size(); ++r) spare[r] = family.plan(facts, ask, r, uint32_t(ctx.size())).host + room;
  Products seen;
  std::mutex mu;
  const std::array entries{"residual_hyper_up_act", "residual_hyper_up_act_i8", "residual_hyper_up_fin"};
  for (const char* const entry : entries)
    ze_null::kernel(entry, [&](const ze_null::Launch& l) {
      const std::lock_guard lock(mu);
      ++seen[{l.card, l.entry}];
      return true;
    });
  size_t weights = 0;
  {
    mqb::engine::Copy copy(ctx, family, facts, ask, mqb::engine::Copy::prompt_of(*family.info().settings, uint32_t(ctx.size()), ask), {},
                           spare);
    for (uint32_t r = 0; r < ctx.size(); ++r) weights += copy.share(r).memory().weights;
    for (const uint32_t rows : {45u, 300u, 2500u}) {   // each way a chunk of so many rows multiplies
      const std::vector<uint32_t> ids = text(rows, rows);
      copy.conductor().reset(0);
      const mqb::prefill::Run run{.request = 0, .ids = ids, .last = true};
      CHECK(!copy.read({.runs = {&run, 1}}).lost);
    }
  }
  for (const char* const entry : entries) ze_null::kernel(entry, [](const ze_null::Launch&) { return true; });
  return {seen, weights};
}
void one_form(const model::CheckpointFacts& facts, std::span<l0::Context* const> all) {
  for (const uint32_t cards : {1u, 2u}) {
    if (!model::family_of(facts)->info().settings->splits.find(cards)) continue;
    const auto ctx = all.first(cards);
    const auto [little, least] = residuals(facts, ctx, model::PromptPass::L0Int8, 0, 0);
    const auto [much, most] = residuals(facts, ctx, model::PromptPass::L0Int8, 0, size_t(12) << 30);
    CHECK(most > least);   // the slabs stay on the cards where there is room
    CHECK(little == much);
    for (uint32_t r = 0; r < cards; ++r)
      CHECK(little.contains({r, "residual_hyper_up_act_i8"}) && !little.contains({r, "residual_hyper_up_act"}) && !little.contains({r, "residual_hyper_up_fin"}));
    for (const size_t room : {size_t(0), size_t(12) << 30})
      CHECK(residuals(facts, ctx, model::PromptPass::L0Int8, mqb::speculation::kMtp, room).first == little);
  }
  std::printf("qwen4_family_test: form: OK\n");
}

void copies(const model::CheckpointFacts& facts, std::span<l0::Context* const> all) {
  const model::ModelFamily* const family = model::family_of(facts);
  if (!family->info().settings->splits.find(1)) return;
  model::CopyAsk ask;
  ask.max_len = 16384;
  ask.pool_pages = mqb::mnemosyne::kv_pages(ask.max_len);
  ask = model::settled(family->info(), ask, 1);
  const auto on = [&](uint32_t card) {
    const auto ctx = all.subspan(card, 1);
    mqb::engine::CopySeats seats(ctx);
    const std::vector<model::CardSeat> seat = seats.add(family->crossings(ask, 1));
    return model::qwen4::Copy::on(ctx, facts, ask, seat);
  };
  auto first = on(0);
  const auto second = on(1);
  const void* const table = first->loaded.parts[0].embed.ptr();
  CHECK(second->loaded.parts[0].embed.ptr() == table);
  CHECK(second->loaded.ple_reader == first->loaded.ple_reader);
  first.reset();
  const auto third = on(0);
  CHECK(third->loaded.parts[0].embed.ptr() == table);
  // fewer pages, and with them other room for the experts
  ask.max_len = 8192;
  ask.pool_pages = mqb::mnemosyne::kv_pages(ask.max_len);
  CHECK(on(1)->loaded.parts[0].embed.ptr() == table);
  std::printf("qwen4_family_test: copies: OK\n");
}

// What the load on every card says when it is refused; empty: it was not.
std::string refusal(const model::CheckpointFacts& facts, std::span<l0::Context* const> all) {
  const model::ModelFamily* const family = model::family_of(facts);
  model::CopyAsk ask;
  ask.max_len = 8192;
  ask.pool_pages = mqb::mnemosyne::kv_pages(ask.max_len);
  ask = model::settled(family->info(), ask, uint32_t(all.size()));
  mqb::engine::CopySeats seats(all);
  const std::vector<model::CardSeat> seat = seats.add(family->crossings(ask, uint32_t(all.size())));
  try {
    (void)family->cards(all, facts, ask, seat);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

// A card that reads a page of the n-gram table as another word than the loader wrote refuses the load.
void wrong_page(const model::CheckpointFacts& facts, std::span<l0::Context* const> all) {
  qwen4_null::wrong_word = true;
  const std::string why = refusal(facts, all);
  qwen4_null::wrong_word = false;
  CHECK(why.find("of the n-gram table's") != std::string::npos && why.find("a different word") != std::string::npos);
  std::printf("qwen4_family_test: a wrong page: OK\n");
}

// The same for an expert: with their check on, where card memory holds no weights, the experts read as other words.
void wrong_expert(const model::CheckpointFacts& facts, std::span<l0::Context* const> all) {
  unsetenv("B70_Q4_EXPERT_CHECK");
  const std::string why = refusal(facts, all);
  setenv("B70_Q4_EXPERT_CHECK", "off", 1);
  CHECK(why.find("'s expert ") != std::string::npos && why.find("a different word") != std::string::npos);
  std::printf("qwen4_family_test: a wrong expert: OK\n");
}
}  // namespace

int main(int argc, char** argv) {
  std::string dir;
  try {
    dir = mqb::loader::resolve_snapshot(argc < 2 ? "" : argv[1]);
  } catch (const std::runtime_error& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  if (!std::filesystem::exists(dir + "/config.json")) {
    std::printf("SKIP: no checkpoint at %s\n", argv[1]);
    return 77;
  }
  const std::string only = argc > 2 ? argv[2] : "";
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(2);
  qwen4_null::load_checks();
  const model::Qwen4ExpDesc whole = model::qwen4::checkpoint_desc(dir);
  const model::CheckpointFacts facts{.dir = dir, .name = "", .architecture = "", .model_type = whole.model_type};
  static const std::array<uint64_t, 3> multipliers = model::qwen4::q4_ple_multipliers(whole.vocab, whole.ngram, 0, whole.ple_seed);
  static std::array<uint32_t, 2> gathers{};   // by card
  ze_null::kernel("embedding_ngram_step_gather", [](const ze_null::Launch& l) {
    std::array<uint64_t, 3> read{};
    ze_null::read(l.ptr(3), read.data(), sizeof(read));
    CHECK(read == multipliers);
    ++gathers.at(l.card);
    return true;
  });
  l0::Context first(0), second(first, 1);
  const std::array<l0::Context*, 2> all{&first, &second};
  using enum model::PromptPass;
  using enum model::KvForm;
  const std::array cases{
      Case{"one", 1, 1, 0, 0, Bf16, L0, false},
      Case{"one-mtp", 1, 4, mqb::speculation::kMtp, 3, Bf16, L0, true},
      Case{"one-block", 1, 8, mqb::speculation::kDFlash2, 7, Int8, L0Int8, true},
      Case{"two-mtp", 2, 4, mqb::speculation::kMtp, 3, Int8, L0Int8, true},
      Case{"one-mtp-all", 1, 8, mqb::speculation::kMtp, 3, Int8, L0, true},
      Case{"two-mtp-all", 2, 16, mqb::speculation::kMtp, 3, Bf16, L0, true},
      Case{"two-block", 2, 16, mqb::speculation::kDFlash2, 7, Bf16, L0, true},
      Case{"two-host", 2, 2, mqb::speculation::kMtp, 3, Bf16, L0, false},
      Case{"one-tree", 1, 8, mqb::speculation::kDFlash2, 7, Bf16, L0, true, true},
      Case{"two-tree", 2, 16, mqb::speculation::kDFlash2, 7, Int8, L0Int8, true, true},
  };
  if (only.empty() || only == "form") one_form(facts, all);
  for (const Case& c : cases)
    if (only.empty() || only == c.name) {
      gathers = {};
      run(facts, all, c);
      if (model::family_of(facts)->info().settings->splits.find(c.cards))
        for (uint32_t r = 0; r < c.cards; ++r) CHECK(gathers[r] > 0);
    }
  if (only.empty() || only == "copies") copies(facts, all);
  if (whole.has_ple() && (only.empty() || only == "page")) wrong_page(facts, all);
  if (!whole.dense() && (only.empty() || only == "expert")) wrong_expert(facts, all);
  return 0;
}
