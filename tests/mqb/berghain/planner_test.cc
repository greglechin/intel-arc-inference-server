// mqb::berghain::Planner, host only: equal odds share the rows evenly, likelier drafts come first, no plan's deal is one its
// list refuses, trees only where they are worth their time, the ask fills the passes its cut needs and takes no further one
// for it, of a step drafter it names no draft that its list has no row for, and a round's ask and cut for 16 requests are timed (printed). At the share of
// the plain speed in every model's settings the plans are those of 0.65.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>

#include "model/settings.h"
#include "mqb/berghain/planner.h"
#include "serve.h"

namespace {

using mqb::berghain::Book;
using mqb::berghain::Planner;

std::vector<double> chain(double q, uint32_t n) {
  std::vector<double> odds;
  double o = 1;
  for (uint32_t j = 0; j < n; ++j) odds.push_back(o *= q);
  return odds;
}

struct Rig {
  fake::Fake f;
  Book book;
  Planner planner;
  explicit Rig(uint32_t requests, double share = fake::kShare)
      : f(requests), book(f.cards.facts_, f.drafters.facts_, f.prompts.facts_), planner(book, share) {}
};

std::vector<Planner::Candidate> candidates(const std::vector<std::vector<double>>& odds, uint32_t room = 1000) {
  std::vector<Planner::Candidate> c;
  for (uint32_t i = 0; i < odds.size(); ++i) c.push_back({.request = i, .room = room, .drafts = mqb::draft_tree::chain({}, odds[i])});
  return c;
}

void test_shares() {
  Rig r(8);
  const Book::Shape s{.requests = 8};
  r.planner.begin(s);
  const std::vector<std::vector<double>> same(8, chain(0.9, 7));
  const Planner::Plan p = r.planner.cut(candidates(same), s, 0);
  CHECK(p.n[0] >= 1);
  for (const uint32_t n : p.n) CHECK_EQ(n, p.n[0]);
  std::vector<std::vector<double>> two(8, chain(0.3, 7));
  two[5] = chain(0.9, 7);
  Rig t(8, /*share=*/0);
  t.planner.begin(s);
  const Planner::Plan q = t.planner.cut(candidates(two), s, 0);
  for (uint32_t i = 0; i < 8; ++i) CHECK(i == 5 || q.n[i] < q.n[5]);
  CHECK(q.n[5] >= 4);
  std::printf("shares: 8 requests of 0.9 verify %u drafts each; one of 0.9 among 0.3 verifies %u, another %u\n", p.n[0],
              q.n[5], q.n[0]);
}

void test_deals() {
  Rig r(3);
  auto cards = r.f.cards.facts_;
  cards.lists = {{.rows = 4, .deal = {1, 1, 1, 1}, .ms = {{4, 1, 0, 8}}},
                 {.rows = 16, .deal = {8, 4, 4}, .ms = {{16, 1, 0, 9}}},
                 {.rows = 16, .deal = {4, 8, 4}, .ms = {{16, 1, 0, 9}}},
                 {.rows = 16, .deal = {4, 4, 8}, .ms = {{16, 1, 0, 9}}}};
  Book book(cards, {}, r.f.prompts.facts_);
  Planner planner(book, /*share=*/0);
  const Book::Shape s{.requests = 3};
  planner.begin(s);
  const std::vector<std::vector<double>> odds{chain(0.8, 7), chain(0.9, 7), chain(0.8, 7)};
  const Planner::Plan p = planner.cut(candidates(odds), s, 0);
  CHECK_EQ(p.list, 2);   // the likeliest request has the share of 8
  CHECK((p.n == std::vector<uint32_t>{3, 7, 3}));
  // a request at its end takes no more than it may write
  const std::vector<std::vector<double>> same(3, chain(0.9, 7));
  auto c = candidates(same);
  c[0].room = 2;
  const Planner::Plan e = planner.cut(c, s, 0);
  CHECK(e.n[0] == 1 && std::max(e.n[1], e.n[2]) == 7 && std::min(e.n[1], e.n[2]) == 3);
  std::printf("deals: 8, 4 and 4 rows are filled with 7, 3 and 3 drafts, the likeliest request with the most\n");
}

void test_trees() {
  Rig r(1);
  const Book::Shape s{.requests = 1};
  r.planner.begin(s);
  const std::vector<double> line = chain(0.5, 7);
  auto c = candidates({line});
  CHECK(!r.planner.cut(c, s, 0).trees);   // no branch, so no list of trees
  // one unlikely second choice beside the chain: a list of chains takes the trunk without it
  std::vector<uint8_t> parent{0xFF, 0, 1, 2, 3, 4, 5, 0xFF};
  std::vector<double> odds = line;
  odds.push_back(0.001);
  c[0].drafts = {.parent = parent, .odds = odds};
  const Planner::Plan level = r.planner.cut(c, s, 0);
  CHECK(!level.trees && level.n[0] <= 7);
  // branches worth their rows: seven ids deep, eight beside them
  odds = {0.6, 0.35, 0.33, 0.3, 0.2, 0.19, 0.17, 0.15, 0.14, 0.13, 0.12, 0.11, 0.1, 0.09, 0.08};
  parent = {0xFF, 0xFF, 0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 8, 11};
  c[0].drafts = {.parent = parent, .odds = odds};
  const Planner::Plan p = r.planner.cut(c, s, 0);
  CHECK(p.trees && r.book.facts(p.list).trees && p.n[0] > 7);
  std::printf("trees: %u nodes taken for %.2f ids where the chain promises %.2f\n", p.n[0], p.ids, 2.0 - line.back());
}

// Drafts with branches as a drafter scores them: row j's sixteen candidates behind any id, no matter which.
struct Branches final : mqb::draft_tree::Scores {
  uint32_t request;
  double best;   // the first candidate's share of a row
  Branches(uint32_t r, double q) : request(r), best(q) {}
  uint32_t id(uint32_t j, uint32_t c) const override { return 100 * (j + 1) + c; }
  void odds(uint32_t j, uint32_t sender, double* out) override {
    double sum = 0;
    for (uint32_t c = 0; c < 16; ++c) sum += out[c] = 1 + fake::hash(request * 1000 + sender, j, c) % 97;
    for (uint32_t c = 0; c < 16; ++c) out[c] = out[c] / sum * (1 - best) + (c == 0 ? best : 0);
  }
};

// A tree that makes its nodes as the cut asks for them gives the plan of the whole one, and few of its nodes are made.
void test_growing() {
  uint32_t trees = 0, made = 0, taken = 0;
  for (uint32_t round = 0; round < 200; ++round) {
    const uint32_t requests = std::array<uint32_t, 5>{1, 2, 4, 8, 16}[round % 5];
    Rig r(requests);
    std::vector<mqb::draft_tree::Growing> whole, some;
    std::vector<Planner::Candidate> a, b;
    for (uint32_t i = 0; i < requests; ++i) {
      const double q = 0.2 + fake::hash(round, i, 3) % 70 * 0.01;
      const uint32_t depth = 1 + fake::hash(round, i, 4) % 7;
      const auto tree = [&] {
        return mqb::draft_tree::Growing(7, 31, depth, 16, std::make_unique<Branches>(100 * round + i, q));
      };
      whole.push_back(tree());
      some.push_back(tree());
    }
    for (uint32_t i = 0; i < requests; ++i) {
      const uint32_t room = i % 5 == 3 ? 3 : 1000;
      a.push_back({.request = i, .room = room, .drafts = whole[i].whole().tree()});
      b.push_back({.request = i, .room = room, .drafts = some[i].line().tree(), .grows = &some[i]});
    }
    const Book::Shape s{.requests = requests};
    r.planner.begin(s);
    const Planner::Plan p = r.planner.cut(a, s, 2), q = r.planner.cut(b, s, 2);
    CHECK(p.list == q.list && p.trees == q.trees && p.n == q.n && p.each == q.each);
    CHECK(p.ids == q.ids && p.ms == q.ms && p.worth == q.worth);
    trees += p.trees;
    for (uint32_t i = 0; i < requests; ++i) {
      made += some[i].grown().size();
      taken += p.n[i];
    }
  }
  CHECK(trees > 0);
  std::printf("trees that grow: 200 plans equal, %u of them of trees; %u nodes made for %u verified\n", trees, made, taken);
}

void test_ask() {
  Rig r(8);
  std::vector<Planner::Asker> a;
  for (uint32_t i = 0; i < 8; ++i) a.push_back({.request = i, .room = 1000});
  r.f.drafters.q.assign(8, 0.9);
  const Book::Shape s{.requests = 8};
  r.planner.begin(s);
  const Planner::Ask ask = r.planner.ask(a, s, r.f.drafters);
  CHECK(ask.source >= 0);
  CHECK_EQ(ask.asks.size(), size_t(8));
  for (const auto& d : ask.asks) CHECK_EQ(d.depth, ask.asks[0].depth);
  r.f.drafters.q.assign(8, 0.05);
  CHECK_EQ(r.planner.ask(a, s, r.f.drafters).source, -1);   // nothing worth a pass
  // a request that copies its own text is not asked for
  r.f.drafters.q.assign(8, 0.9);
  const std::vector<double> copy = chain(0.95, 20);
  a[3].copy = copy;
  for (const auto& d : r.planner.ask(a, s, r.f.drafters).asks) CHECK(d.request != 3);
  std::printf("ask: source %d, %u drafts each\n", ask.source, ask.asks[0].depth);
}

// Block drafts in passes of up to 32 rows: a request's rows, its pending id and its drafts, lie in one block of 8.
struct Packed final : mqb::berghain::Drafters {
  std::vector<mqb::berghain::SourceFacts> facts;
  std::vector<std::vector<double>> odds;   // by request
  std::vector<mqb::berghain::PassRows> rows;
  Packed(std::vector<double> q, std::vector<fake::Timed> ms) {
    facts.push_back({.name = "packed", .most = 7, .pass_ms = std::move(ms), .held_passes = 4});
    for (const double p : q) odds.push_back(chain(p, 7));
  }
  std::span<const mqb::berghain::SourceFacts> sources() const override { return facts; }
  std::span<const double> expect(uint32_t, mqb::berghain::Request r) override { return odds[r]; }
  std::span<const mqb::berghain::PassRows> passes(uint32_t, std::span<const mqb::berghain::DraftAsk> asks) override {
    std::vector<uint32_t> free;   // rows, by block
    for (const auto& a : asks) {
      auto b = std::ranges::find_if(free, [&](uint32_t n) { return n > a.depth; });
      if (b == free.end()) b = free.insert(b, 8);
      *b -= a.depth + 1;
    }
    rows.clear();
    for (uint32_t left = uint32_t(free.size()); left > 0; left -= std::min(left, 4u))
      rows.push_back({std::min(left, 4u) <= 2 ? 16u : 32u, uint32_t(asks.size()), 7});
    return rows;
  }
  void draft(uint32_t, std::span<const mqb::berghain::DraftAsk>) override {}
  bool draft_behind(uint32_t, std::span<const mqb::berghain::DraftAsk>) override { return false; }
  void go(std::span<const mqb::berghain::DraftAsk>) override {}
  void drop() override {}
  mqb::draft_tree::DraftTree offer(uint32_t, mqb::berghain::Request, uint32_t) override { return {}; }
  void checked(uint32_t, mqb::berghain::Request, std::span<const uint8_t>, std::span<const uint8_t>) override {}
};

// The rows a pass has left are used, and no pass is taken for them: requests of like odds, with 8 and with 16 of them too,
// are all drafted for in one pass of the rows their list verifies.
void test_ask_passes() {
  for (const uint32_t requests : {2u, 4u, 8u, 16u}) {
    Rig r(requests);
    std::vector<double> q;
    for (uint32_t i = 0; i < requests; ++i) q.push_back(0.9 - 0.001 * i);
    Packed d(q, {{16, 1, 0, 2.0}, {32, 1, 0, 2.5}});
    auto cards = r.f.cards.facts_;
    std::erase_if(cards.lists, [](const auto& l) { return l.rows > 32; });   // as wide as one pass
    Book book(cards, d.facts, r.f.prompts.facts_);
    Planner planner(book, fake::kShare);
    std::vector<Planner::Asker> a;
    for (uint32_t i = 0; i < requests; ++i) a.push_back({.request = i, .room = i == 1 ? 3u : 1000u});
    const Book::Shape s{.requests = requests};
    planner.begin(s);
    const Planner::Ask ask = planner.ask(a, s, d);
    CHECK_EQ(ask.source, 0);
    CHECK_EQ(ask.passes.size(), size_t(1));
    std::vector<mqb::berghain::DraftAsk> asks = ask.asks;
    CHECK_EQ(asks.size(), size_t(requests));
    CHECK(std::ranges::is_sorted(asks, {}, &mqb::berghain::DraftAsk::request));
    uint32_t rows = 0;
    for (const auto& k : asks) {
      CHECK(k.depth >= 1 && k.depth <= (k.request == 1 ? 2u : 7u));
      rows += k.depth + 1;
    }
    const uint32_t list = ask.passes[0].rows;
    CHECK_NEAR(ask.ms, list == 16 ? 2.0 : 2.5, 1e-9);
    // no draft more fits beside them
    for (size_t i = 0; i < asks.size(); ++i) {
      if (asks[i].depth == (asks[i].request == 1 ? 2u : 7u)) continue;
      ++asks[i].depth;
      const auto wider = d.passes(0, asks);
      CHECK(wider.size() > 1 || wider[0].rows > list);
      --asks[i].depth;
    }
    std::printf("ask: %u requests, %zu drafted for in one pass, %u of its %u rows\n", requests, asks.size(), rows, list);
  }
}

// A step drafter pays a step a draft: where the cut's list has two rows for each request it is asked for one draft, and for
// one more than the cut where the list's rows are any request's.
void test_ask_steps() {
  Rig r(8);
  r.f.drafters.facts_[0].pass_ms.clear();   // the step drafter alone
  r.f.drafters.q.assign(8, 0.9);
  std::vector<Planner::Asker> a;
  for (uint32_t i = 0; i < 8; ++i) a.push_back({.request = i, .room = 1000});
  const Book::Shape s{.requests = 8};
  const auto ask = [&](bool places) {
    auto cards = r.f.cards.facts_;
    cards.lists.clear();
    for (const auto& [rows, ms] : {std::pair(8u, 8.0), std::pair(16u, 10.0), std::pair(32u, 30.0)})
      cards.lists.push_back({.rows = rows, .least = 1, .most = 8,
                             .deal = places ? std::vector<uint32_t>(8, rows / 8) : std::vector<uint32_t>(),
                             .ms = {{rows, 1, 0, ms}}});
    Book book(cards, r.f.drafters.facts_, r.f.prompts.facts_);
    Planner planner(book, fake::kShare);
    planner.begin(s);
    return planner.ask(a, s, r.f.drafters);
  };
  const Planner::Ask dealt = ask(true), free = ask(false);
  CHECK(dealt.source == 1 && dealt.asks.size() == 8 && free.source == 1);
  for (const auto& d : dealt.asks) CHECK_EQ(d.depth, 1u);
  CHECK_NEAR(dealt.ms, 0.8, 1e-9);
  CHECK(std::ranges::all_of(free.asks, [](const auto& d) { return d.depth == 2; }));
  std::printf("ask: a step drafter, 8 places of 2 rows: %u draft each in %.1f ms; 16 rows for any: %u\n", dealt.asks[0].depth,
              dealt.ms, free.asks[0].depth);
}

void bench() {
  Rig r(16);
  std::vector<Planner::Asker> a;
  std::vector<std::vector<double>> odds;
  for (uint32_t i = 0; i < 16; ++i) {
    r.f.drafters.q[i] = 0.5 + 0.03 * i;
    a.push_back({.request = i, .room = 1000});
    odds.push_back(chain(0.5 + 0.03 * i, 7));
  }
  auto c = candidates(odds);
  std::vector<uint8_t> parent{0xFF, 0, 1, 2, 3, 4, 5};   // ... and a second choice beside the first draft
  parent.push_back(0xFF);
  for (uint32_t i = 0; i < 16; ++i) {
    odds[i].push_back(odds[i].back() / 2);
    c[i].drafts = {.parent = parent, .odds = odds[i]};
  }
  const Book::Shape s{.requests = 16};
  const auto from = std::chrono::steady_clock::now();
  constexpr int kTimes = 200;
  double sum = 0;
  for (int t = 0; t < kTimes; ++t) {
    r.planner.begin(s);
    sum += r.planner.ask(a, s, r.f.drafters).ms + r.planner.cut(c, s, 7).ids;
  }
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count() / kTimes;
  CHECK(sum > 0);
  std::printf("bench: the ask and the cut of a round of 16 requests: %.3f ms\n", ms);
}

// What 8 requests of unlike odds have written after 256 rounds, and the lists those took: at the share of every model's
// settings what they are at 0.65, and at the whole plain speed not.
void test_settings_share() {
  const auto wrote = [](double share) {
    fake::Side s({0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 0.9, 0.95}, true, {.copies = false, .plain_share = share});
    s.rounds(256);
    std::vector<size_t> n;
    for (const fake::Job& j : s.s->jobs) n.push_back(j.out.size());
    n.insert(n.end(), s.f.cards.asked.begin(), s.f.cards.asked.end());
    return n;
  };
  const std::vector<size_t> at = wrote(0.65);
  CHECK(at != wrote(1));
  uint32_t values = 0;
  for (const model::Settings* s : model::kAllSettings)
    for (const uint32_t cards : model::kSplits)
      if (const model::PlainShare* const p = s->choices.plain_share.find(cards)) {
        CHECK(wrote(p->share) == at);
        ++values;
      }
  std::printf("the settings' share: the plans of 0.65 for %u values\n", values);
}

}  // namespace

int main() {
  test_shares();
  test_deals();
  test_trees();
  test_growing();
  test_ask();
  test_ask_passes();
  test_ask_steps();
  test_settings_share();
  bench();
  std::printf("berghain planner_test: ok\n");
}
