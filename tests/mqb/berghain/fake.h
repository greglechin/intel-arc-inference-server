#pragma once
// A made-up model for Berghain's tests: cards, two drafters, a prompt pass and a clock that each call moves on by its
// true time. The model's text is known (Fake::text), so a test sees every id that is wrong.
//   Lists: chains of 1, 2, 4 .. 64 rows with any deal, trees of 16 and 32 rows, and one of 16 rows for one request in
//   order: 6 + 0.45 x rows ms (a tree 0.25 more), half as much again at depth 32,768.
//   Drafters: "block" (7 drafts whatever is asked, trees, passes of 4 and 8 requests in 2.0 and 3.5 ms) and "step" (3
//   drafts, 0.8 ms each a pass). Drafts 0..j of request r are all right with probability q[r]^(j+1).
//   Prompt calls: 20 + 0.09 x rows ms.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "check.h"
#include "mqb/berghain/parts.h"

namespace fake {

using mqb::berghain::DraftAsk;
using mqb::berghain::Request;
using mqb::berghain::Timed;

inline constexpr uint32_t kVocab = 4096, kDeep = 32768;

inline uint32_t hash(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t h = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full ^ c * 0x165667B19E3779F9ull;
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ull;
  h ^= h >> 32;
  return uint32_t(h);
}

// The host's own time inside the made-up parts, so that a test can tell it from Berghain's.
struct Inside {
  static inline double ms = 0;
  static inline uint32_t deep = 0;
  std::chrono::steady_clock::time_point from;
  Inside() { if (deep++ == 0) from = std::chrono::steady_clock::now(); }
  ~Inside() {
    if (--deep == 0) ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
  }
};

struct Clock final : mqb::berghain::Clock {
  double now = 0;
  double ms() override { return now; }
};

inline std::vector<Timed> over_depth(uint32_t rows, uint32_t requests, double ms) {
  return {{rows, requests, 0, ms}, {rows, requests, kDeep, 1.5 * ms}};
}

struct Fake;

struct Cards final : mqb::berghain::Cards {
  struct Of {
    uint32_t pos = 0, pending = 0, limit = UINT32_MAX;
    bool in_order = true, lost = false, right = true;   // right: every id it holds is the text's
    bool given = false;   // it keeps ids the model did not write, and may end before its rows do
  };
  Fake& f;
  mqb::berghain::CardFacts facts_;
  std::vector<Of> of;
  double factor = 1;              // a list's true time over its shipped one
  double first = 1;               // ... of its first call over the later ones
  int fail = -1;                  // the request whose state the next verify takes
  std::vector<uint32_t> asked;    // the lists run, by number
  explicit Cards(Fake& fake, uint32_t requests) : f(fake), of(requests) {
    for (const uint32_t rows : {1, 2, 4, 8, 16, 32, 64})
      facts_.lists.push_back({.rows = rows, .ms = over_depth(rows, 1, 6 + 0.45 * rows)});
    for (const uint32_t rows : {16, 32})
      facts_.lists.push_back({.rows = rows, .trees = true, .ms = over_depth(rows, 1, 6.25 + 0.45 * rows)});
    facts_.lists.push_back({.rows = 16, .least = 1, .most = 1, .one_request = true, .ms = over_depth(16, 1, 11)});
    facts_.rest_ms = 0.4;
    facts_.requests = requests;
    facts_.vocab = kVocab;
    asked.resize(facts_.lists.size());
  }
  const mqb::berghain::CardFacts& facts() const override { return facts_; }
  uint32_t pos(Request r) const override { return of[r].pos; }
  uint32_t pending(Request r) const override { return of[r].pending; }
  uint32_t room(Request r) const override { return of[r].limit - of[r].pos; }
  bool in_order(Request r) const override { return of[r].in_order; }
  bool lost(Request r) const override { return of[r].lost; }
  std::span<const uint32_t> verify(uint32_t list, std::span<const mqb::berghain::Run> runs,
                                   std::span<const Request> rows_of) override;
  mqb::berghain::Row row(uint32_t index) override;
  void read_row(uint32_t index, std::span<float> logits) override;
  void commit(std::span<const mqb::berghain::Keep> keeps) override;
  uint32_t head(Request r) override;
  void read_head(Request r, std::span<float> logits) override {
    CHECK_EQ(logits.size(), size_t(kVocab));
    std::ranges::fill(logits, 0.f);
    logits[of[r].pending] = 2.f;
  }
  void set_pending(Request r, uint32_t id) override { of[r].pending = id; }

 private:
  struct Ran {
    Request request;
    uint32_t row0;
    std::vector<uint32_t> ids;
    std::vector<uint8_t> parent;
  };
  std::vector<Ran> ran_;
  std::vector<uint32_t> out_, row_ids_;
  std::vector<float> row_logits_;
};

struct Drafters final : mqb::berghain::Drafters {
  Fake& f;
  std::vector<mqb::berghain::SourceFacts> facts_;
  std::vector<double> q;               // by request: the odds of its next draft where those before it are right
  std::vector<double> stated;          // by request: what the odds stated are of the true ones
  std::vector<uint32_t> checked_, kept_;   // by request, over all calls
  double factor = 1;
  uint32_t drafts = 0, behind = 0, went = 0, dropped = 0, trees = 0;   // calls; trees: checked() of nodes with branches
  std::mt19937_64 rng{7};
  Drafters(Fake& fake, uint32_t requests)
      : f(fake), q(requests, 0.7), stated(requests, 1.0), checked_(requests), kept_(requests) {
    mqb::berghain::SourceFacts block{.name = "block", .most = 7, .whole_block = true, .samples = true,
                                .held_passes = 1};
    for (const Timed& t : over_depth(32, 4, 2.0)) block.pass_ms.push_back(t);
    for (const Timed& t : over_depth(64, 8, 3.5)) block.pass_ms.push_back(t);
    facts_.push_back(block);
    facts_.push_back({.name = "step", .most = 3, .stepwise = true, .samples = true, .pass_ms = over_depth(16, 16, 0.8)});
  }
  std::span<const mqb::berghain::SourceFacts> sources() const override { return facts_; }
  std::span<const double> expect(uint32_t source, Request r) override;
  std::span<const mqb::berghain::PassRows> passes(uint32_t source, std::span<const DraftAsk> asks) override;
  void draft(uint32_t source, std::span<const DraftAsk> asks) override;
  bool draft_behind(uint32_t source, std::span<const DraftAsk> asks) override;
  void go(std::span<const DraftAsk> asks) override;
  void drop() override;
  mqb::draft_tree::DraftTree offer(uint32_t source, Request r, uint32_t nodes) override;
  void checked(uint32_t source, Request r, std::span<const uint8_t> verified, std::span<const uint8_t> stood) override;

 private:
  double pass_time(uint32_t source, std::span<const DraftAsk> asks);
  void make(uint32_t source, std::span<const DraftAsk> asks);
  struct Made {
    mqb::draft_tree::TreeNodes chain, tree;   // tree: with each draft's second choice; empty: the source has no branches
    bool branched = false;               // the last offer was the tree
    uint32_t pos = 0;                    // the pending id's when it was drafted
  };
  std::map<Request, Made> made_;
  std::vector<double> expect_;
  std::vector<mqb::berghain::PassRows> passes_;
  std::vector<DraftAsk> held_;
  uint32_t held_source_ = 0;
  bool is_held_ = false;
};

struct Prompts final : mqb::berghain::Prompts {
  Fake& f;
  mqb::berghain::PromptFacts facts_;
  double factor = 1;
  std::vector<uint32_t> calls;   // the rows of each call that ran
  int refuses = -1;              // the request no call reads; whether the refusal names it, and whose fault it says
  bool names = true;
  mqb::berghain::Refused::By by = mqb::berghain::Refused::By::Request;
  explicit Prompts(Fake& fake) : f(fake) {
    for (const uint32_t rows : {256, 1024, 4096}) facts_.call_ms.push_back({rows, 1, 0, 20 + 0.09 * rows});
    facts_.most_rows = 4096;
    facts_.least_rows = 256;
    facts_.grid = 64;
    facts_.requests = 16;
  }
  const mqb::berghain::PromptFacts& facts() const override { return facts_; }
  std::span<const uint32_t> read(std::span<const mqb::berghain::PromptRun> runs, const std::function<bool()>& stop) override;

 private:
  std::vector<uint32_t> rows_;
  std::map<Request, uint32_t> to_read_;
};

// The share of its plain speed no request falls below, in every test that is not about another one.
inline constexpr double kShare = 0.65;

struct Fake {
  Clock clock;
  Cards cards;
  Drafters drafters;
  Prompts prompts;
  uint32_t period = 0;   // the text repeats after so many ids (0: never)
  explicit Fake(uint32_t requests) : cards(*this, requests), drafters(*this, requests), prompts(*this) {}
  // The id at position p of request r's text, its prompt among it.
  uint32_t text(Request r, uint32_t p) const { return hash(r, period ? p % period : p, 1) % kVocab; }
  std::vector<uint32_t> text(Request r, uint32_t from, uint32_t n) const {
    std::vector<uint32_t> ids(n);
    for (uint32_t i = 0; i < n; ++i) ids[i] = text(r, from + i);
    return ids;
  }
  // Request r writes from here on: its prompt of `pos` ids has been read.
  void place(Request r, uint32_t pos) {
    cards.of[r] = {.pos = pos, .pending = text(r, pos), .limit = cards.of[r].limit};
  }
};

// ---- the cards -----------------------------------------------------------------------------------------------------

inline std::span<const uint32_t> Cards::verify(uint32_t list, std::span<const mqb::berghain::Run> runs,
                                               std::span<const Request>) {
  const Inside inside;
  const mqb::berghain::ListFacts& l = facts_.lists.at(list);
  CHECK(runs.size() >= l.least && runs.size() <= l.most);
  CHECK(l.deal.empty() || runs.size() <= l.deal.size());
  CHECK(!l.one_request || of[runs[0].request].in_order);
  ++asked[list];
  uint32_t rows = 0, depth = 0;
  ran_.clear();
  out_.clear();
  for (size_t i = 0; i < runs.size(); ++i) {
    const mqb::berghain::Run& run = runs[i];
    const Of& o = of[run.request];
    CHECK(!o.lost);
    CHECK(!run.ids.empty());
    CHECK_EQ(run.ids[0], o.pending);
    CHECK(l.deal.empty() || run.ids.size() <= l.deal[i]);
    CHECK((l.padded ? l.deal[i] : run.ids.size()) <= room(run.request));
    CHECK_EQ(run.parent.size(), l.trees ? run.ids.size() : size_t(0));
    CHECK(i == 0 || runs[i - 1].request < run.request);
    ran_.push_back({run.request, rows, {run.ids.begin(), run.ids.end()}, {run.parent.begin(), run.parent.end()}});
    rows += uint32_t(run.ids.size());
    depth += o.pos / uint32_t(runs.size());
    // the row at depth d of its run reads the ids on its path: the text goes on behind them only where all are right
    std::vector<uint32_t> at(run.ids.size(), 0);
    std::vector<uint8_t> right(run.ids.size(), o.right && o.pending == f.text(run.request, o.pos));
    for (size_t r = 0; r < run.ids.size(); ++r) {
      if (r > 0) {
        const size_t p = run.parent.empty() ? r - 1 : run.parent[r];
        CHECK(p < r);
        at[r] = at[p] + 1;
        right[r] = right[p] && run.ids[r] == f.text(run.request, o.pos + at[r]);
      }
      const uint32_t next = o.pos + at[r] + 1;
      out_.push_back(right[r] ? f.text(run.request, next) : hash(run.ids[r], next, 2) % kVocab);
    }
  }
  CHECK(!l.whole || rows == l.rows);
  CHECK(rows <= l.rows);
  f.clock.now += (asked[list] == 1 ? first : 1) * factor * l.ms[0].ms * (1 + 0.5 * depth / kDeep);
  if (fail >= 0) {
    of[size_t(std::exchange(fail, -1))].lost = true;
    throw std::runtime_error("fake: a verify failed");
  }
  return out_;
}

inline mqb::berghain::Row Cards::row(uint32_t index) {
  const uint32_t id = out_.at(index);
  row_ids_ = {id, (id + 1) % kVocab};
  row_logits_ = {2.f, 1.f};
  return {row_ids_, row_logits_};
}

inline void Cards::read_row(uint32_t index, std::span<float> logits) {
  CHECK_EQ(logits.size(), size_t(kVocab));
  std::ranges::fill(logits, 0.f);
  logits[out_.at(index)] = 2.f;
}

inline void Cards::commit(std::span<const mqb::berghain::Keep> keeps) {
  const Inside inside;
  for (const mqb::berghain::Keep& k : keeps) {
    const auto run = std::ranges::find(ran_, k.request, &Ran::request);
    CHECK(run != ran_.end());
    CHECK(k.rows < run->ids.size());
    Of& o = of[k.request];
    uint32_t row = 0;
    for (uint32_t d = 0; d < k.rows; ++d) {
      const uint32_t next = run->parent.empty() ? d + 1 : k.path[d];
      if (!run->parent.empty()) CHECK_EQ(uint32_t(run->parent[next]), row);
      if (!o.given) CHECK_EQ(run->ids[next], out_[run->row0 + row]);   // a draft is kept where the model wrote it
      row = next;
      o.right = o.right && run->ids[row] == f.text(k.request, o.pos + d + 1);
    }
    if (!o.given) CHECK_EQ(k.next, out_[run->row0 + row]);
    o.pos += k.rows + 1;
    o.pending = k.next;
  }
}

inline uint32_t Cards::head(Request r) {
  return of[r].pending = f.text(r, of[r].pos);
}

// ---- the drafters --------------------------------------------------------------------------------------------------

inline std::span<const double> Drafters::expect(uint32_t source, Request r) {
  const Inside inside;
  expect_.clear();
  double odds = stated[r];
  for (uint32_t j = 0; j < facts_[source].most; ++j) expect_.push_back(odds *= q[r]);
  return expect_;
}

inline std::span<const mqb::berghain::PassRows> Drafters::passes(uint32_t source, std::span<const DraftAsk> asks) {
  const Inside inside;
  passes_.clear();
  uint32_t left = uint32_t(asks.size()), deepest = 0;
  for (const DraftAsk& a : asks) deepest = std::max(deepest, a.depth);
  if (source == 1) passes_.push_back({16, left, deepest});
  else
    for (; left > 0; left -= std::min(left, 8u)) passes_.push_back({left > 4 ? 64u : 32u, std::min(left, 8u), deepest});
  return passes_;
}

inline double Drafters::pass_time(uint32_t source, std::span<const DraftAsk> asks) {
  double ms = 0, depth = 0;
  for (const DraftAsk& a : asks) depth += double(a.pos) / double(asks.size());
  for (const mqb::berghain::PassRows& p : passes(source, asks)) ms += source == 1 ? 0.8 * p.depth : p.rows == 64 ? 3.5 : 2.0;
  return factor * ms * (1 + 0.5 * depth / kDeep);
}

inline void Drafters::make(uint32_t source, std::span<const DraftAsk> asks) {
  const Inside inside;
  std::uniform_real_distribution<double> u(0, 1);
  made_.clear();
  for (const DraftAsk& a : asks) {
    const Cards::Of& o = f.cards.of[a.request];
    CHECK_EQ(a.pos, o.pos);
    CHECK_EQ(a.anchor, o.pending);
    CHECK(a.depth >= 1 && a.depth <= facts_[source].most && a.depth < f.cards.room(a.request));
    Made m;
    m.pos = a.pos;
    const double odds = q[a.request];
    double chain = stated[a.request];
    bool right = true;
    struct Node {
      uint32_t id;
      int parent;   // in nodes; -1: the pending id
      double odds;
    };
    std::vector<Node> nodes;
    int last = -1;
    for (uint32_t j = 0; j < a.depth; ++j) {
      const uint32_t truth = f.text(a.request, a.pos + j + 1), other = (truth + 1) % kVocab, third = (truth + 2) % kVocab;
      const bool hit = right && u(rng) < odds;
      if (facts_[source].stepwise && j > 0 && chain * odds < a.stop_below) break;
      // where the chain misses, its second choice is right half of the time
      const bool second = right && !hit && u(rng) < 0.5;
      m.chain.follow(hit ? truth : other, j == 0 ? chain * odds : odds);
      nodes.push_back({m.chain.ids.back(), last, chain * odds});
      nodes.push_back({second ? truth : third, last, chain * std::min(odds, (1 - odds) * 0.5)});
      last = int(nodes.size()) - 2;
      right = hit;
      chain *= odds;
    }
    if (source == 0) {   // the likeliest first, each behind its parent
      std::vector<uint32_t> order(nodes.size()), place(nodes.size());
      for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
      std::ranges::stable_sort(order, [&](uint32_t x, uint32_t y) { return nodes[x].odds > nodes[y].odds; });
      for (uint32_t i = 0; i < order.size(); ++i) place[order[i]] = i;
      for (const uint32_t i : order) {
        const bool root = nodes[i].parent < 0;
        m.tree.add(nodes[i].id, root ? mqb::draft_tree::kRoot : uint8_t(place[size_t(nodes[i].parent)]),
                   root ? nodes[i].odds : nodes[i].odds / nodes[size_t(nodes[i].parent)].odds);
        CHECK(nodes[i].parent < 0 || place[size_t(nodes[i].parent)] < place[i]);
      }
    }
    made_[a.request] = std::move(m);
  }
}

inline void Drafters::draft(uint32_t source, std::span<const DraftAsk> asks) {
  const Inside inside;
  CHECK(!is_held_);
  ++drafts;
  make(source, asks);
  f.clock.now += pass_time(source, asks);
}

inline bool Drafters::draft_behind(uint32_t source, std::span<const DraftAsk> asks) {
  const Inside inside;
  CHECK(!is_held_);
  if (passes(source, asks).size() > facts_[source].held_passes) return false;
  held_.assign(asks.begin(), asks.end());
  held_source_ = source;
  ++behind;
  return is_held_ = true;
}

inline void Drafters::go(std::span<const DraftAsk> asks) {
  const Inside inside;
  CHECK(std::exchange(is_held_, false));
  CHECK_EQ(asks.size(), held_.size());
  for (size_t i = 0; i < asks.size(); ++i) CHECK(asks[i].request == held_[i].request && asks[i].depth == held_[i].depth);
  ++went;
  make(held_source_, asks);
  f.clock.now += std::max(0.0, pass_time(held_source_, asks) - f.cards.facts_.rest_ms);   // it ran while the host rested
}

inline void Drafters::drop() {
  const Inside inside;
  CHECK(std::exchange(is_held_, false));
  ++dropped;
}

inline mqb::draft_tree::DraftTree Drafters::offer(uint32_t, Request r, uint32_t nodes) {
  const Inside inside;
  Made& m = made_.at(r);
  m.branched = nodes != 0 && m.tree.size() != 0;
  return (m.branched ? m.tree : m.chain).tree();
}

inline void Drafters::checked(uint32_t, Request r, std::span<const uint8_t> verified, std::span<const uint8_t> stood) {
  const Inside inside;
  const Made& m = made_.at(r);
  const mqb::draft_tree::TreeNodes& t = m.branched ? m.tree : m.chain;
  bool line = true;
  for (size_t i = 0; i < verified.size(); ++i) {   // each behind its parent, every node once
    const uint8_t n = verified[i], parent = t.parent.at(n);
    CHECK(parent == mqb::draft_tree::kRoot || std::ranges::contains(verified.first(i), parent));
    CHECK(i == 0 || verified[i - 1] < n);
    line = line && parent == (i == 0 ? mqb::draft_tree::kRoot : verified[i - 1]);
  }
  uint8_t at = mqb::draft_tree::kRoot;
  uint32_t p = m.pos;
  for (const uint8_t n : stood) {
    CHECK(std::ranges::contains(verified, n) && t.parent[n] == at);
    CHECK_EQ(t.ids[n], f.text(r, ++p));
    at = n;
  }
  trees += !line;
  checked_[r] += uint32_t(verified.size());
  kept_[r] += uint32_t(stood.size());
}

// ---- the prompt pass -----------------------------------------------------------------------------------------------

inline std::span<const uint32_t> Prompts::read(std::span<const mqb::berghain::PromptRun> runs, const std::function<bool()>& stop) {
  const Inside inside;
  const bool stopped = stop && stop();   // every run ends at its first point, or at its end where it has none
  CHECK(!runs.empty() && runs.size() <= facts_.requests);
  if (std::ranges::any_of(runs, [&](const mqb::berghain::PromptRun& r) { return int(r.request) == refuses; })) {
    if (names) throw mqb::berghain::Refused(by, mqb::berghain::Request(refuses), "fake: no");
    throw std::runtime_error("fake: no");
  }
  uint32_t all = 0;
  rows_.clear();
  for (const mqb::berghain::PromptRun& run : runs) {
    Cards::Of& o = f.cards.of[run.request];
    uint32_t n = uint32_t(run.ids.size()), to = o.pos + n;
    CHECK(n > 0);
    for (uint32_t i = 0; i < n; ++i) CHECK_EQ(run.ids[i], f.text(run.request, o.pos + i));
    CHECK_EQ(run.last, to == run.reach);
    const auto [first, fresh] = to_read_.try_emplace(run.request, run.to_read);   // the same over a prompt's calls
    CHECK(run.to_read >= n && first->second == run.to_read);
    if (run.last && !stopped) to_read_.erase(first);
    CHECK(run.last || to % facts_.grid == 0 || (!run.snaps.empty() && run.snaps.back() == to));
    for (const uint32_t s : run.snaps) CHECK(s > o.pos && s <= to);
    if (run.cut_end != 0) CHECK(run.cut_from <= o.pos && to <= run.cut_end);
    if (!run.last) CHECK(!run.ahead.empty() && run.ahead[0] == f.text(run.request, to));
    if (stopped && !run.snaps.empty()) {
      to = run.snaps[0];
      n = to - o.pos;
    }
    o.pos = to;
    all += n;
    rows_.push_back(n);
  }
  CHECK(facts_.reads_on || all <= std::max(facts_.most_rows, facts_.least_rows));
  calls.push_back(all);
  f.clock.now += factor * (20 + 0.09 * all);
  return rows_;
}

}  // namespace fake
