// The rules mqb::berghain::Planner holds beside a plan's worth, through whole rounds, host only: drafts that are never right
// leave the server at its plain speed, and the text behind one of those is drafted from its start; a request whose odds are stated as 0 still has a draft verified within the
// window and drafts on; nobody waits longer than the window; and with weak requests among strong ones nobody falls
// below the share of its plain speed the floor names, its price printed for four shares.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "serve.h"

namespace {

using mqb::berghain::Planner;
using fake::Side;

void test_never_right() {
  for (const uint32_t m : {1u, 8u, 16u}) {
    Side drafts(std::vector<double>(m, 0.8)), plain(std::vector<double>(m, 0.8), false);
    std::ranges::fill(drafts.f.drafters.q, 1e-9);      // never right ...
    std::ranges::fill(drafts.f.drafters.stated, 7e8);  // ... and stated as 0.7 for the first
    drafts.rounds(16);
    const double from = drafts.f.clock.now;
    const uint64_t had = drafts.s->total();
    drafts.rounds(640);
    plain.rounds(640);
    const double speed = double(drafts.s->total() - had) / (drafts.f.clock.now - from) * 1000;
    std::printf("never right, %2u requests: %.1f ids a second against %.1f in plain rounds\n", m, speed, plain.speed());
    CHECK(speed >= 0.98 * plain.speed());
  }
}

// A text whose drafts were never right has sent the server to plain rounds; the next request's are nearly all right.
void test_next_text() {
  Side s({0.95}), plain({0.95}, false);
  s.f.drafters.q[0] = 1e-9;
  s.f.drafters.stated[0] = 7e8;
  s.rounds(200);
  s.s->jobs[0].ended = true;
  s.f.drafters.q[0] = 0.95;
  s.f.drafters.stated[0] = 1;
  s.s->jobs.push_back({.request = 0, .arrives = s.f.clock.now});
  const double from = s.f.clock.now;
  s.rounds(32);
  plain.rounds(32);
  const double speed = double(s.s->jobs[1].out.size()) / (s.f.clock.now - from) * 1000;
  std::printf("behind a text whose drafts were never right: %.1f ids a second in the next one's first 32 rounds, %.1f in "
              "plain ones\n", speed, plain.speed());
  CHECK(speed >= 2 * plain.speed());
}

void test_understated() {
  Side s({0.9});
  s.f.drafters.stated[0] = 0;
  s.rounds(Planner::kWindow);
  CHECK(s.f.drafters.checked_[0] > 0);
  s.rounds(400);
  std::printf("odds stated as 0, truly 0.9: %u drafts verified in 464 rounds, %u kept\n", s.f.drafters.checked_[0],
              s.f.drafters.kept_[0]);
  CHECK(s.f.drafters.checked_[0] > 50);   // a kept one is followed by the next until one misses
}

void test_all_right() {
  Side s(std::vector<double>(16, 1.0));
  uint32_t most = 0;
  for (uint32_t i = 0; i < 400; ++i) {
    s.rounds(1);
    for (uint32_t r = 0; r < 16; ++r) most = std::max(most, s.s->round.planner().waited(r));
  }
  std::printf("every draft right, 16 requests: at most %u rounds without a verified draft\n", most);
  CHECK(most < Planner::kWindow);
}

// What each answer wrote in 512 rounds against what it writes in plain rounds of the same time, for four shares of the plain
// speed that no request may fall below: the slowest holds the share, where the odds promise more than is kept too, and
// a lower share never writes fewer ids in all.
void test_floor() {
  const std::vector<double> mixed{0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 0.9, 0.95};
  struct Case {
    std::vector<double> q;
    double stated, least;   // the odds over the true ones; the speed over the plain one at a share of 1
  };
  for (const Case& c : {Case{mixed, 1.0, 0.99}, Case{mixed, 1.6, 0.99}, Case{std::vector<double>(8, 0.7), 1.0, 1.04},
                        Case{std::vector<double>(8, 0.9), 1.0, 1.3}}) {
    double before = 0;
    for (const double share : {1.0, 0.8, 0.65, 0.0}) {
      Side s(c.q, true, {.copies = false, .plain_share = share}), plain(c.q, false);
      for (size_t r = 0; r < c.q.size(); ++r) s.f.drafters.stated[r] = std::min(c.stated, 1 / c.q[r]);
      s.rounds(512);
      plain.until(s.f.clock.now);
      uint32_t slowest = 0;
      for (uint32_t r = 0; r < 8; ++r)
        if (s.s->jobs[r].out.size() < s.s->jobs[slowest].out.size()) slowest = r;
      const double held = double(s.s->jobs[slowest].out.size()) / plain.s->least(), speed = s.speed() / plain.speed();
      std::printf("odds %.2f to %.2f, stated %.1f times, a share of %.2f: %.1f ids a second, plain %.1f (%.3f x); the "
                  "slowest (%.2f) writes %.3f of its plain speed\n", c.q.front(), c.q.back(), c.stated, share, s.speed(),
                  plain.speed(), speed, c.q[slowest], held);
      CHECK(held >= share - 0.03);
      if (share == 1.0) CHECK(speed >= c.least);
      CHECK(speed >= before - 0.02);
      before = speed;
    }
  }
}

}  // namespace

int main() {
  test_never_right();
  test_next_text();
  test_understated();
  test_all_right();
  test_floor();
  std::printf("berghain safeguard_test: ok\n");
}
