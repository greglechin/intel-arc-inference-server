// mqb::berghain::Copy, host only: a text that repeats is drafted to the widest list's rows; odds fall after a copy that was
// wrong; a source the drafter reads itself is left to it; and a round takes the likelier rows of a copy and of a
// drafter's offer.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "mqb/berghain/copy.h"
#include "serve.h"

namespace {

using mqb::berghain::Copy;
using mqb::draft_tree::DraftTree;

void test_offer() {
  fake::Fake f(1);
  f.period = 300;
  Copy c(1);
  c.begin(0, f.text(0, 0, 400));
  const DraftTree o = c.offer(0, 63, 0);
  CHECK_EQ(o.ids.size(), size_t(63));
  for (uint32_t j = 0; j < 63; ++j) CHECK_EQ(o.ids[j], f.text(0, 400 + j));
  CHECK(std::ranges::is_sorted(o.odds, std::greater{}));
  const double before = o.odds[0];
  c.wrote(0, f.text(0, 400, 8));
  CHECK(c.offer(0, 63, 0).odds[0] > before);
  const std::vector<uint32_t> other{1, 2, 3};
  c.wrote(0, other);
  c.wrote(0, f.text(0, 100, 20));   // back in the text it knows
  const DraftTree after = c.offer(0, 63, 0);
  CHECK(!after.ids.empty() && after.odds[0] < before);
  std::printf("a copy's odds: %.3f, after a wrong one %.3f\n", before, after.odds[0]);
  CHECK(c.offer(0, 63, 4096).ids.empty());   // the whole text lies in the drafter's window

  Copy fresh(1);
  fresh.begin(0, f.text(0, 0, 200));
  CHECK(fresh.offer(0, 63, 0).ids.empty());
}

void test_round() {
  // request 0 repeats its text, request 1 has only the drafter
  fake::Fake f(2);
  f.period = 500;
  f.drafters.q = {0.5, 0.9};
  fake::Serve s(f);
  s.jobs.push_back({.request = 0, .prompt = 1200, .ids = 600});
  s.jobs.push_back({.request = 1, .prompt = 100, .ids = 390});
  s.run([] { return false; });
  CHECK(s.jobs[0].ended && s.jobs[1].ended);
  CHECK(f.drafters.checked_[1] > 100);
  std::printf("two requests in %u rounds: 600 ids of a copy beside 390 of a drafter, %u drafts of it verified for the "
              "copying one, %u for the other\n", s.rounds, f.drafters.checked_[0], f.drafters.checked_[1]);
  CHECK(f.drafters.checked_[0] < 30);
  CHECK(s.rounds < 250);
  // alone in order on the cards the copy takes the widest list
  fake::Fake g(1);
  g.period = 500;
  fake::Serve lone(g);
  lone.jobs.push_back({.request = 0, .prompt = 1200, .ids = 600});
  lone.run([] { return false; });
  CHECK(g.cards.asked[6] > 0);   // the list of 64 rows
  CHECK(lone.rounds < 40);
  std::printf("one request copies 600 ids in %u rounds, %u of them of 64 rows\n", lone.rounds, g.cards.asked[6]);
}

// An id that takes the last one's place: the drafts follow the text as it stands.
void test_instead() {
  mqb::berghain::Copy c(1);
  std::vector<uint32_t> prompt;
  for (uint32_t i = 0; i < 40; ++i) prompt.push_back(100 + i);
  c.begin(0, prompt);
  const std::vector<uint32_t> again(prompt.begin(), prompt.begin() + 20);
  c.wrote(0, std::span(again).first(19));
  const uint32_t drawn = 7;
  c.wrote(0, {&drawn, 1});
  CHECK(c.offer(0, 8, 0).ids.empty());
  c.instead(0, again[19]);
  const DraftTree o = c.offer(0, 8, 0);
  CHECK_EQ(o.ids.size(), size_t(8));
  for (uint32_t i = 0; i < 8; ++i) CHECK_EQ(o.ids[i], prompt[20 + i]);
}

}  // namespace

int main() {
  test_instead();
  test_offer();
  test_round();
  std::printf("berghain copy_test: ok\n");
}
