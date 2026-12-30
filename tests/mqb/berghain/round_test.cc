// mqb::berghain::Round over a made-up model, host only: 1, 2, 8 and 16 requests write 2,000 ids each and every id is the
// text's; the ids a second of all of them, the longest pause and the slowest request, against plain rounds; a request
// alone, joined and alone again; prompts beside answers within the pause; requests that sample; the draft behind the
// verify; a failed step that takes one request; and the bounds of every request's ledger after each round (serve.h).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <optional>
#include <vector>

#include "serve.h"

namespace {

using fake::Fake;
using fake::Serve;
using fake::Side;

double pause(const Serve& s) {
  double ms = 0;
  for (const fake::Job& j : s.jobs) ms = std::max(ms, s.round.ledger().of[j.request].pause_ms);
  return ms;
}

void test_speed() {
  std::printf("requests  odds          ids/s   plain   x      pause ms  slowest of its plain share\n");
  uint32_t trees = 0;
  const auto serve = [&](const std::vector<double>& q, double least, bool equal) {
    Side s(q), plain(q, false);
    s.s->run([&] { return s.s->least() >= 2000; });
    plain.until(s.f.clock.now);
    const double x = s.speed() / plain.speed(), share = double(s.s->least()) / plain.s->least();
    std::printf("%2zu        %.2f to %.2f  %6.1f  %6.1f  %.3f  %5.1f     %.3f\n", q.size(), q.front(), q.back(), s.speed(),
                plain.speed(), x, pause(*s.s), share);
    CHECK(x >= least);
    CHECK(share >= (equal ? 1.0 : 0.98));
    CHECK(pause(*s.s) <= 60);   // the longest list and pass
    trees += s.f.drafters.trees;
  };
  for (const uint32_t m : {1u, 2u, 8u, 16u}) {
    std::vector<double> q(m);
    for (uint32_t i = 0; i < m; ++i) q[i] = m == 1 ? 0.7 : 0.2 + 0.75 * i / (m - 1);
    serve(q, 0.99, false);
  }
  serve({0.2}, 0.99, false);
  serve({0.95}, 1.0, true);
  serve(std::vector<double>(8, 0.7), 1.05, true);
  serve(std::vector<double>(8, 0.9), 1.3, true);
  serve(std::vector<double>(16, 0.9), 1.2, true);   // the widest list has four rows for each
  std::printf("%u of the requests' runs were trees\n", trees);
  CHECK(trees > 0);
}

// Lists with fixed shares whose rows are all computed: every deal fits (the made-up cards check it), and near the end
// of its room a request takes the lists its pages still hold.
void test_shares() {
  Fake f(3);
  f.drafters.q = {0.9, 0.6, 0.9};
  f.cards.facts_.lists = {{.rows = 4, .deal = {1, 1, 1, 1}, .ms = fake::over_depth(4, 1, 8)},
                          {.rows = 16, .deal = {8, 8}, .padded = true, .ms = fake::over_depth(16, 1, 11)},
                          {.rows = 16, .deal = {8, 4, 4}, .padded = true, .ms = fake::over_depth(16, 1, 11)},
                          {.rows = 16, .deal = {4, 4, 8}, .padded = true, .ms = fake::over_depth(16, 1, 11)}};
  Serve s(f, {.copies = false, .plain_share = fake::kShare});
  for (uint32_t r = 0; r < 3; ++r) {
    f.cards.of[r].limit = 1000;
    s.jobs.push_back({.request = r, .ids = 990 - 100 * r});
  }
  s.run([] { return false; });
  for (const fake::Job& j : s.jobs) CHECK(j.ended);
  std::printf("fixed shares: %u plain steps, %u of [8, 8], %u of [8, 4, 4], %u of [4, 4, 8]\n", f.cards.asked[0],
              f.cards.asked[1], f.cards.asked[2], f.cards.asked[3]);
  CHECK(f.cards.asked[1] > 0 && f.cards.asked[2] > 0);
}

// Lists that take exactly their rows, one for every number of them, a wider one cheaper than the one before it: no
// round brings a list fewer (the made-up cards check it), and the drafts are kept as ever. Without the floor: a round of 9
// rows takes 1.4 plain ones, and the second request's drafts give it no more than that.
void test_whole() {
  Fake f(2);
  f.drafters.q = {0.9, 0.3};
  f.cards.facts_.lists.clear();
  for (uint32_t rows = 1; rows <= 16; ++rows)
    f.cards.facts_.lists.push_back({.rows = rows, .least = rows > 8 ? 2u : 1u, .run = 8, .whole = true,
                                    .ms = fake::over_depth(rows, 1, rows == 9 ? 8 : 6 + 0.45 * rows)});
  f.cards.asked.assign(16, 0);
  Serve s(f, {.copies = false, .plain_share = 0});
  for (uint32_t r = 0; r < 2; ++r) s.jobs.push_back({.request = r, .ids = 700 - 300 * r});
  s.run([] { return false; });
  for (const fake::Job& j : s.jobs) CHECK(j.ended);
  uint32_t wide = 0;
  for (uint32_t i = 2; i < 16; ++i) wide += f.cards.asked[i];
  std::printf("whole lists: %u rounds of 1 or 2 rows, %u wider, %u of 9 rows\n", f.cards.asked[0] + f.cards.asked[1], wide,
              f.cards.asked[8]);
  CHECK(f.cards.asked[8] > 60);   // while both write
}

// Requests that share no list: a table of own lists alone, and one with shares of four rows for two requests, near the
// end of whose room no share fits. Every round still writes for each of them (the ledger's "rounds"), a prompt is read
// beside them, and their drafts are kept.
void test_parted() {
  for (const bool shares : {false, true}) {
    Fake f(4);
    f.drafters.q = {0.9, 0.6, 0.9, 0.7};
    auto& lists = f.cards.facts_.lists;
    lists.clear();
    for (const uint32_t rows : {1, 4, 8}) lists.push_back({.rows = rows, .most = 1, .ms = fake::over_depth(rows, 1, 6 + 0.45 * rows)});
    if (shares) lists.push_back({.rows = 8, .least = 2, .most = 2, .deal = {4, 4}, .padded = true, .ms = fake::over_depth(8, 1, 10)});
    f.cards.asked.assign(lists.size(), 0);
    Serve s(f);
    for (uint32_t r = 0; r < 4; ++r) {
      f.cards.of[r].limit = 402 + 2000 * (r == 3);
      s.jobs.push_back({.request = r, .prompt = r == 3 ? 1500u : 0u, .ids = 400});
    }
    s.run([] { return false; });
    for (const fake::Job& j : s.jobs) CHECK(j.ended && j.out.size() >= 400);
    uint32_t all = 0;
    for (const uint32_t n : f.cards.asked) all += n;
    std::printf("no list for all: %u rounds, %u verifies of 1, 4 and 8 rows, %u of [4, 4]\n", s.rounds,
                f.cards.asked[0] + f.cards.asked[1] + f.cards.asked[2], shares ? f.cards.asked[3] : 0);
    CHECK(all < 1600);   // drafts were kept
    CHECK(!shares || f.cards.asked[3] > 0);
  }
}

// The floor in a step of several lists: the drafts of a request that writes well are paid by the step, and the one beside
// it, whose drafts are never right, still writes what plain rounds of both would give it.
void test_parted_floor() {
  const auto of = [](Side& s) {
    auto& lists = s.f.cards.facts_.lists;
    lists.clear();
    for (const uint32_t rows : {1, 4, 8}) lists.push_back({.rows = rows, .most = 1, .ms = fake::over_depth(rows, 1, 6 + 0.45 * rows)});
    s.f.cards.asked.assign(lists.size(), 0);
    s.s = std::make_unique<Serve>(s.f, mqb::berghain::Round::Rules{.copies = false, .plain_share = 1});
    for (uint32_t r = 0; r < 2; ++r) s.s->jobs.push_back({.request = r});
  };
  for (const double q : {0.02, 0.9}) {
    Side s({0.95, q}), plain({0.95, q}, false);
    of(s), of(plain);
    s.s->run([&] { return s.s->least() >= 2000; });
    plain.until(s.f.clock.now);
    const double share = double(s.s->jobs[1].out.size()) / double(plain.s->jobs[1].out.size());
    std::printf("each its own list: odds 0.95 and %.2f, %.2f x and %.3f x their plain rounds' ids\n", q,
                double(s.s->jobs[0].out.size()) / double(plain.s->jobs[0].out.size()), share);
    CHECK(share >= 0.98);
    if (q > 0.5) CHECK(share > 1.2);
  }
}

// Where a row's bits depend on its list, a plan never follows the clock: the same rounds on cards of another speed.
void test_bound() {
  uint64_t total[2];
  uint32_t lists[2][10];
  for (const int slow : {0, 1}) {
    Side s({0.3, 0.8, 0.9, 0.6});
    s.f.cards.facts_.rows_free = false;
    s.s = std::make_unique<Serve>(s.f, mqb::berghain::Round::Rules{.plain_share = fake::kShare});
    for (uint32_t r = 0; r < 4; ++r) s.s->jobs.push_back({.request = r});
    if (slow) s.f.cards.factor = 1.9, s.f.drafters.factor = 0.4;
    s.rounds(500);
    total[slow] = s.s->total();
    std::ranges::copy(s.f.cards.asked, lists[slow]);
  }
  CHECK_EQ(total[0], total[1]);
  CHECK(std::ranges::equal(lists[0], lists[1]));
  std::printf("plans from shipped times alone: 500 rounds the same on cards 1.9 times slower\n");
}

void test_stopped() {
  Fake f(1);
  f.prompts.facts_.reads_on = true;
  mqb::berghain::Round round(f.cards, f.drafters, f.prompts, f.clock, {.plain_share = fake::kShare});
  const std::vector<uint32_t> prompt = f.text(0, 0, 10000), points{2048, 4096, 6144, 8192, 9984};
  f.place(0, 0);
  round.begin(0, prompt);
  const mqb::berghain::Reading whole[] = {{.request = 0, .ids = prompt, .points = points}};
  const auto first = round.step({}, whole, [] { return true; });
  CHECK(first[0].read == 2048 && first[0].ids.empty());
  const mqb::berghain::Reading rest[] = {{.request = 0, .ids = std::span(prompt).subspan(2048), .points = points}};
  const auto second = round.step({}, rest, [] { return false; });
  CHECK(second[0].read == 7952 && second[0].ids.size() == 1 && second[0].ids[0] == f.text(0, 10000));
  std::printf("a call that reads a prompt to its end, stopped at a point and gone on with\n");
}

void test_joined() {
  Fake f(2);
  f.drafters.q = {0.9, 0.8};
  f.cards.facts_.lists[9].ms = fake::over_depth(16, 1, 7);   // one request's own list is the fastest for it
  Serve s(f);
  s.jobs.push_back({.request = 0, .prompt = 1000, .ids = 2000});
  s.jobs.push_back({.request = 1, .prompt = 3000, .ids = 300, .arrives = 2000});
  s.run([&] { return s.jobs[1].first_ms >= 0; });
  const uint32_t lone = f.cards.asked[9];
  s.run([&] { return s.jobs[1].ended; });
  const uint32_t shared = f.cards.asked[9];
  s.run([] { return false; });
  CHECK(s.jobs[0].ended && s.jobs[0].out == f.text(0, 1000, uint32_t(s.jobs[0].out.size())));
  CHECK(lone > 0 && f.cards.asked[9] > shared);
  std::printf("alone, joined, alone again: %u, %u and %u steps in the list for one request\n", lone, shared - lone,
              f.cards.asked[9] - shared);
  CHECK_EQ(shared, lone);
}

void test_prompt_beside() {
  Fake f(9);
  f.drafters.q.assign(9, 0.8);
  Serve s(f);
  for (uint32_t r = 0; r < 8; ++r) s.jobs.push_back({.request = r});
  s.run([&] { return f.clock.now > 3000; });
  s.jobs.push_back({.request = 8, .prompt = 30000, .ids = 50, .arrives = f.clock.now});
  s.run([&] { return s.jobs[8].ended; });
  CHECK(pause(s) <= mqb::berghain::Reader::kCallMs + fake::kRoundMs);
  std::printf("a prompt of 30,000 ids beside 8 answers: read in %.1f s in %zu calls, longest pause %.1f ms\n",
              (s.jobs[8].first_ms - s.jobs[8].arrives) / 1000, f.prompts.calls.size(), pause(s));
}

struct Sampler final : mqb::berghain::Sampler {
  uint32_t asked = 0, whole = 0;
  std::optional<uint32_t> draw(const mqb::berghain::Row& best) override {
    if (++asked % 3 == 0) return std::nullopt;
    return best.ids[0];
  }
  uint32_t draw_whole(std::span<const float> logits) override {
    ++whole;
    return uint32_t(std::ranges::max_element(logits) - logits.begin());
  }
};

// Prompt calls that take longer than their price: the answers' rounds beside them draft as they do alone.
void test_slow_calls() {
  Fake f(9);
  f.cards.facts_.rows_free = false;
  f.prompts.factor = 1.3;
  f.drafters.q.assign(9, 0.8);
  Serve s(f);
  s.pause = 1.4 * mqb::berghain::Reader::kCallMs + fake::kRoundMs;
  for (uint32_t r = 0; r < 8; ++r) s.jobs.push_back({.request = r});
  s.run([&] { return f.clock.now > 3000; });
  s.jobs.push_back({.request = 8, .prompt = 30000, .ids = 50, .arrives = f.clock.now});
  const auto drafts = [&] { return std::accumulate(f.drafters.checked_.begin(), f.drafters.checked_.end(), 0u); };
  const double before = double(drafts()) / s.rounds;
  const uint32_t rounds = s.rounds, had = drafts();
  s.run([&] { return s.jobs[8].first_ms >= 0; });
  const double beside = double(drafts() - had) / (s.rounds - rounds);
  std::printf("drafts verified a round: %.1f alone, %.1f beside calls that take 1.3 times their price\n", before, beside);
  CHECK(beside > 0.8 * before);
}

void test_sampled() {
  Fake f(4);
  f.drafters.q.assign(4, 0.9);
  f.drafters.facts_[1].samples = false;
  Sampler one, two;
  Serve s(f);
  s.jobs.push_back({.request = 0, .prompt = 500, .ids = 500, .sampler = &one});
  s.jobs.push_back({.request = 1, .prompt = 500, .ids = 500});
  s.jobs.push_back({.request = 2, .prompt = 500, .ids = 500, .sampler = &two});
  s.run([] { return false; });
  for (const fake::Job& j : s.jobs) CHECK(j.ended);
  CHECK_EQ(one.asked + 1, uint32_t(s.jobs[0].out.size()));   // a row an id, the first one's whole
  CHECK(one.whole > 0 && two.whole > 0);
  std::printf("sampled beside greedy: %u rows drawn, %u from the whole row\n", one.asked + two.asked, one.whole + two.whole);
}

void test_behind() {
  Side with({0.9, 0.9}), without({0.9, 0.9});
  with.f.drafters.facts_[0].behind_least = 1;
  with.f.drafters.facts_[0].behind_most = 4;
  with.f.drafters.facts_.pop_back();
  with.s = std::make_unique<Serve>(with.f, mqb::berghain::Round::Rules{.copies = false, .plain_share = fake::kShare});
  with.s->jobs = {{.request = 0, .ids = 1000}, {.request = 1, .ids = 2000}};
  with.s->run([] { return false; });
  const fake::Drafters& d = with.f.drafters;
  std::printf("behind the verify: %u drafts waited there, %u ran, %u given up, %u drafted before it\n", d.behind, d.went,
              d.dropped, d.drafts);
  CHECK(d.went > 100 && d.dropped >= 2);   // the request that left, and the last one
  CHECK_EQ(d.behind, d.went + d.dropped);
}

// Two requests whose shared list gives each four rows, at the end of their pages: the next round's draft is asked for
// behind a verify that may leave a request less room than its share. It is not asked for then; the rounds go on.
void test_behind_ends() {
  Fake f(2);
  f.drafters.q = {0.9, 0.9};
  f.drafters.facts_.pop_back();
  f.drafters.facts_[0].behind_least = f.drafters.facts_[0].behind_most = 2;
  f.cards.facts_.lists.clear();
  for (uint32_t rows = 1; rows <= 4; ++rows)
    f.cards.facts_.lists.push_back({.rows = rows, .most = 1, .ms = fake::over_depth(rows, 1, 6 + 0.45 * rows)});
  f.cards.facts_.lists.push_back({.rows = 8, .least = 2, .most = 2, .deal = {4, 4}, .padded = true,
                                  .ms = fake::over_depth(8, 2, 9.6)});
  Serve s(f, {.copies = false, .plain_share = fake::kShare});
  for (uint32_t r = 0; r < 2; ++r) {
    f.cards.of[r].limit = 1000 + 7 * r;
    s.jobs.push_back({.request = r, .ids = 1000 + 7 * r});
  }
  s.run([] { return false; });
  for (const fake::Job& j : s.jobs) CHECK_EQ(j.out.size(), size_t(j.ids));
  std::printf("behind the verify, to the end of the pages: %u drafts waited there, %u ran\n", f.drafters.behind,
              f.drafters.went);
  CHECK(f.drafters.went > 100);
}

// A list's first call takes ten times its later ones: every round runs the lists it runs where the first call takes no
// longer, so no request leaves its drafts for it.
void test_first_calls() {
  Side even({0.6}), slow({0.6});
  slow.f.cards.first = 10;
  even.rounds(300);
  slow.rounds(300);
  std::printf("first calls: %u drafts where a list's first call takes ten times as long, %u where it does not\n",
              slow.f.drafters.drafts, even.f.drafters.drafts);
  CHECK(slow.f.clock.now > even.f.clock.now);
  CHECK_EQ(slow.f.drafters.drafts, even.f.drafters.drafts);
  CHECK(slow.f.cards.asked == even.f.cards.asked);
}

// What Round::step takes of the host at 16 requests, with a draft behind every verify; without the made-up parts' time.
void bench() {
  Side s(std::vector<double>(16, 0.9));
  s.f.drafters.facts_.pop_back();
  s.f.drafters.facts_[0].held_passes = 2;
  s.f.drafters.facts_[0].behind_least = s.f.drafters.facts_[0].behind_most = 16;
  mqb::berghain::Round round(s.f.cards, s.f.drafters, s.f.prompts, s.f.clock, {.plain_share = fake::kShare});
  std::vector<mqb::berghain::Writing> writing;
  for (uint32_t r = 0; r < 16; ++r) {
    s.f.place(r, 0);
    round.begin(r, {});
    writing.push_back({.request = r});
  }
  for (int i = 0; i < 50; ++i) round.step(writing, {});
  constexpr int kTimes = 500;
  fake::Inside::ms = 0;
  const auto from = std::chrono::steady_clock::now();
  for (int i = 0; i < kTimes; ++i) round.step(writing, {});
  const double all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
  CHECK(s.f.drafters.went > 400);
  std::printf("bench: a step of 16 requests with a draft behind the verify: %.3f ms of the host\n",
              (all - fake::Inside::ms) / kTimes);

  // 16 requests in four lists of four, a prompt read beside them
  Side p(std::vector<double>(17, 0.9));
  auto& lists = p.f.cards.facts_.lists;
  lists.clear();
  for (const uint32_t rows : {1, 4, 8}) lists.push_back({.rows = rows, .most = 1, .ms = fake::over_depth(rows, 1, 6 + 0.45 * rows)});
  lists.push_back({.rows = 16, .least = 2, .most = 4, .deal = {4, 4, 4, 4}, .padded = true, .ms = fake::over_depth(16, 1, 13)});
  p.f.cards.asked.assign(lists.size(), 0);
  mqb::berghain::Round parted(p.f.cards, p.f.drafters, p.f.prompts, p.f.clock, {.plain_share = fake::kShare});
  for (uint32_t r = 0; r < 17; ++r) p.f.place(r, 0);
  const std::vector<uint32_t> text = p.f.text(16, 0, 400'000);
  parted.begin(16, text);
  for (uint32_t r = 0; r < 16; ++r) parted.begin(r, {});
  const auto beside = [&] {
    const mqb::berghain::Reading reading{.request = 16, .ids = std::span(text).subspan(p.f.cards.of[16].pos)};
    parted.step(writing, {&reading, 1});
  };
  for (int i = 0; i < 50; ++i) beside();
  fake::Inside::ms = 0;
  const auto then = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) beside();
  const double parts = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - then).count();
  std::printf("bench: a step of 16 requests in %.1f lists, a prompt beside them: %.3f ms of the host\n",
              std::accumulate(p.f.cards.asked.begin(), p.f.cards.asked.end(), 0.0) / 150, (parts - fake::Inside::ms) / 100);
}

void test_failed() {
  Side s(std::vector<double>(8, 0.8));
  s.rounds(50);
  s.f.cards.fail = 3;
  s.rounds(1);
  CHECK(!s.s->round.failure().empty());
  for (const fake::Job& j : s.s->jobs) CHECK_EQ(j.lost, j.request == 3);
  s.rounds(50);
  for (const fake::Job& j : s.s->jobs) CHECK_EQ(j.lost, j.request == 3);
  CHECK(s.s->jobs[0].out.size() > 100);
  std::printf("a failed step took request 3 alone\n");
}

// A prompt call refused for one of its three prompts, by name, by an error that names none, and for want of pages: that
// prompt says why, the two others are read in the same step, and the answers write on.
void test_refused() {
  using By = mqb::berghain::Refused::By;
  for (const bool named : {true, false})
    for (const By by : {By::Request, By::Pool}) {
      Fake f(5);
      f.drafters.q.assign(5, 0.8);
      f.prompts.refuses = 3;
      f.prompts.names = named;
      f.prompts.by = by;
      mqb::berghain::Round round(f.cards, f.drafters, f.prompts, f.clock, {.plain_share = fake::kShare});
      std::vector<std::vector<uint32_t>> text;
      std::vector<mqb::berghain::Writing> writing;
      std::vector<mqb::berghain::Reading> reading;
      for (mqb::berghain::Request r = 0; r < 5; ++r) {
        text.push_back(f.text(r, 0, 300));
        f.place(r, 0);
        round.begin(r, r < 2 ? std::span<const uint32_t>{} : text[r]);
        if (r < 2) writing.push_back({.request = r});
        else reading.push_back({.request = r, .ids = text[r]});
      }
      const auto out = round.step(writing, reading);
      for (const auto& o : out) {
        CHECK(!o.lost);
        CHECK_EQ(o.refused.has_value(), o.request == 3);
        CHECK_EQ(o.ids.empty(), o.request == 3);
        if (o.request != 3) continue;
        CHECK(o.refused->by == (named ? by : By::Cards) && o.refused->why == "fake: no");
        CHECK(o.read == 0 && f.cards.of[3].pos == 0);
      }
      CHECK_EQ(f.prompts.calls.size(), size_t(named ? 1 : 2));   // the two others together, or each alone
    }
  std::printf("a prompt call refused for one prompt reads the others\n");
}

// Ids a request writes whatever the model says: rows like drafts, none compared, no id of its own before the last of
// them is in; the request beside it writes on.
void test_given() {
  Fake f(2);
  f.drafters.q = {0.9, 0.9};
  Serve s(f);
  for (const mqb::berghain::Request r : {0u, 1u}) {
    s.round.begin(r, f.text(r, 0, 100));
    f.place(r, 100);
  }
  f.cards.of[0].given = true;
  std::vector<uint32_t> given(150);
  for (uint32_t i = 0; i < given.size(); ++i) given[i] = (f.text(0, 101 + i) + 7) % fake::kVocab;
  uint32_t taken = 0, rounds = 0, wrote = 0, last = 0;
  s.round.pend(0, given[taken++]);
  while (taken < given.size() || last == 0) {
    const std::vector<mqb::berghain::Writing> w{{.request = 0, .fed = std::span(given).subspan(taken)}, {.request = 1}};
    const auto out = s.round.step(w, {});
    ++rounds;
    taken += out[0].fed;
    CHECK(taken <= given.size());
    CHECK(out[0].fed > 0 || taken == given.size());
    if (!out[0].ids.empty()) {
      CHECK_EQ(taken, uint32_t(given.size()));
      CHECK_EQ(out[0].ids.size(), size_t(1));
      last = out[0].ids[0];
      CHECK_EQ(f.cards.of[0].pos, 100u + 150);
      CHECK_EQ(last, fake::hash(given.back(), 100 + 150, 2) % fake::kVocab);
      break;
    }
    CHECK_EQ(f.cards.of[0].pending, given[taken - 1]);
    CHECK_EQ(f.cards.of[0].pos, 100 + taken - 1);
    CHECK(!out[1].ids.empty());
    for (const uint32_t id : out[1].ids) CHECK_EQ(id, f.text(1, 101 + wrote++));
  }
  std::printf("150 given ids went in in %u rounds beside another answer\n", rounds);
  CHECK(rounds < 40);
  // alone, two of them left behind the pending id
  const std::vector<mqb::berghain::Writing> two{{.request = 0, .fed = std::span(given).first(2)}};
  const auto out = s.round.step(two, {});
  CHECK(out[0].fed == 2 ? out[0].ids.size() == 1 : out[0].ids.empty());
}

// A text that takes fewer ids than a step wrote ends at the last one it takes: that one is pending, nothing behind it is
// kept.
struct Ends final : mqb::berghain::Text {
  uint32_t most = 0, asked = 0, cut = 0;
  uint32_t takes(std::span<const uint32_t> ids, uint32_t drafted) override {
    CHECK(ids.size() <= drafted + 1);
    ++asked;
    cut += ids.size() > most;
    return std::min(most, uint32_t(ids.size()));
  }
};
void test_ends() {
  Fake f(1);
  f.drafters.q = {0.95};
  Serve s(f);
  Ends text;
  s.round.begin(0, f.text(0, 0, 10));
  f.place(0, 10);
  f.cards.of[0].given = true;
  uint32_t at = 10;
  for (uint32_t i = 0; i < 60; ++i) {
    text.most = 1 + i % 3;
    const std::vector<mqb::berghain::Writing> w{{.request = 0, .text = &text}};
    const auto out = s.round.step(w, {});
    CHECK(out[0].ids.size() <= text.most);
    at += uint32_t(out[0].ids.size());
    CHECK_EQ(f.cards.of[0].pos, at);
    CHECK_EQ(f.cards.of[0].pending, out[0].ids.back());
    CHECK_EQ(f.cards.of[0].pending, f.text(0, at));
  }
  CHECK_EQ(text.asked, 60u);
  CHECK(text.cut > 20);
  std::printf("a text took fewer ids than its step wrote %u times\n", text.cut);
}

}  // namespace

int main() {
  test_speed();
  test_shares();
  test_whole();
  test_parted();
  test_parted_floor();
  test_bound();
  test_stopped();
  test_joined();
  test_prompt_beside();
  test_slow_calls();
  test_sampled();
  test_behind();
  test_behind_ends();
  test_first_calls();
  test_failed();
  test_refused();
  test_given();
  test_ends();
  bench();
  std::printf("berghain round_test: ok\n");
}
