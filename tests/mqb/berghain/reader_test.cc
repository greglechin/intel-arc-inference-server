// mqb::berghain::Reader, host only: a call beside answers fits its time, or reads as few rows as six tenths of the widest
// call's rate allow, and lies on the grid; the oldest prompt has every second call; a short end is read whole; a prompt's
// cuts are the same whatever a call takes; prompts with nothing beside them end together, and as a burst they start one
// after the other and are done as early.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "serve.h"

namespace {

using mqb::berghain::Reader;
using mqb::berghain::Reading;
using mqb::berghain::Writing;

struct Rig {
  fake::Fake f{16};
  mqb::berghain::Book book{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader reader{book};
};

void test_budget() {
  Rig r;
  const std::vector<uint32_t> ids(20000, 1), points{2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432};
  const std::vector<Writing> w{{.request = 5}};
  std::vector<Reading> p{{.request = 0, .ids = ids, .points = points}, {.request = 1, .ids = ids, .points = points}};
  std::vector<uint32_t> pos{0, 0};
  uint32_t of[2] = {0, 0}, calls = 0;
  std::vector<uint32_t> ends;
  while (!p[0].ids.empty()) {
    const Reader::Call c = r.reader.plan(p, pos, w);
    CHECK(c.owed);
    CHECK(c.runs.size() == 1 || c.runs[0].last);   // the rest of a call where a prompt ends is the next one's
    CHECK(r.book.prompt(c.rows, c.deepest) <= Reader::kCallMs);
    for (size_t k = 0; k < c.runs.size(); ++k) {
      const uint32_t i = c.prompt[k], n = uint32_t(c.runs[k].ids.size()), to = pos[i] + n;
      CHECK(to % 64 == 0 || c.runs[k].last);
      CHECK(n >= 256 || k > 0 || c.runs[k].last || std::ranges::contains(points, to));
      // inside one cut and named, or whole cuts
      const uint32_t from = pos[i] / 2048 * 2048, end = std::min(from + 2048, 20000u);
      if (c.runs[k].cut_end != 0) CHECK(c.runs[k].cut_from == from && c.runs[k].cut_end == end && to <= end);
      else CHECK(pos[i] == from && (to % 2048 == 0 || to == 20000));
      CHECK_EQ(c.runs[k].snaps.empty(), to % 2048 != 0);
      of[i] += k == 0;
      pos[i] = to;
      p[i].ids = p[i].ids.subspan(n);
    }
    ++calls;
  }
  CHECK(of[0] - of[1] <= 1);
  std::printf("budget: 20,000 ids beside an answer in %u calls, every second one the other prompt's\n", calls);

  const std::vector<uint32_t> tail(100, 1);
  const Reading end[] = {{.request = 0, .ids = tail}};
  const uint32_t at[] = {640};
  const Reader::Call c = r.reader.plan(end, at, w);
  CHECK(c.runs.size() == 1 && c.runs[0].last && c.rows == 100);
}

// Calls that take 150 ms before their first row: one beside answers is longer than its time, as short as it can be to
// read six tenths of what the widest call reads a ms.
void test_least_rate() {
  fake::Fake f{4};
  for (mqb::berghain::Timed& t : f.prompts.facts_.call_ms) t.ms += 130;
  const mqb::berghain::Book book{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader reader{book};
  const std::vector<uint32_t> ids(20000, 1);
  const std::vector<Writing> w{{.request = 1}};
  const Reading p[] = {{.request = 0, .ids = ids}};
  const uint32_t pos[] = {0};
  const Reader::Call c = reader.plan(p, pos, w);
  const auto rate = [&](uint32_t rows) { return rows / book.prompt(rows, rows); };
  CHECK(rate(c.rows) >= 0.6 * rate(4096) && rate(c.rows - 64) < 0.6 * rate(4096));
  // what would be left is too little for a call of its own: it goes with these rows
  const std::vector<uint32_t> end(c.rows + 100, 1), more(2 * c.rows, 1);
  const Reading q[] = {{.request = 0, .ids = end}}, two[] = {{.request = 0, .ids = more}};
  CHECK_EQ(reader.plan(q, pos, w).rows, c.rows + 100);
  CHECK_EQ(reader.plan(two, pos, w).rows, c.rows);
  std::printf("150 ms before a call's first row: %u rows in %.0f ms beside answers\n", c.rows, book.prompt(c.rows, c.rows));
}

// A prompt pass that names no fewest rows: a call's rest smaller than a step of the grid takes no run of none.
void test_no_least() {
  fake::Fake f{4};
  f.prompts.facts_.least_rows = 0;
  f.prompts.facts_.most_rows = 100;
  f.prompts.facts_.grid = 64;
  const mqb::berghain::Book book{f.cards.facts_, f.drafters.facts_, f.prompts.facts_};
  Reader reader{book};
  const std::vector<uint32_t> ids(90, 1);
  const std::vector<Reading> p{{.request = 0, .ids = ids, .burst = 1}, {.request = 1, .ids = ids, .burst = 1}};
  for (const uint32_t at : {0u, 70u}) {
    const uint32_t pos[] = {0, at};
    const Reader::Call c = reader.plan(p, pos, {});
    CHECK_EQ(c.runs.size(), size_t(1));
    CHECK_EQ(c.runs[0].ids.size(), size_t(90));
  }
}

struct Times {
  double first, median, last, end, pause = 0;
};
Times chats(uint32_t burst, bool older) {
  fake::Fake f(17);
  f.drafters.facts_.clear();
  fake::Serve s(f, {.copies = false, .plain_share = fake::kShare});
  if (older) s.jobs.push_back({.request = 16, .ids = 6000});
  std::vector<uint32_t> points;
  for (uint32_t p = 2048; p < 17000; p += 2048) points.push_back(p);
  for (uint32_t r = 0; r < 16; ++r)
    s.jobs.push_back({.request = r, .prompt = 17000, .ids = 500, .arrives = older ? 1000.0 : 0.0, .burst = burst,
                      .points = points});
  s.run([] { return false; });
  std::vector<double> first;
  Times t{};
  for (const fake::Job& j : s.jobs) {
    if (j.request == 16) continue;
    CHECK(j.ended);
    first.push_back(j.first_ms / 1000);
    t.end = std::max(t.end, j.end_ms / 1000);
  }
  std::ranges::sort(first);
  t.first = first.front();
  t.median = first[8];
  t.last = first.back();
  if (older) t.pause = s.round.ledger().of[16].pause_ms;
  return t;
}

void test_burst() {
  const Times together = chats(0, false), burst = chats(1, false), older = chats(1, true);
  const auto print = [](const char* what, const Times& t) {
    std::printf("%s: first ids %.1f / %.1f / %.1f s, all done %.1f s\n", what, t.first, t.median, t.last, t.end);
  };
  print("16 prompts of 17,000 ids together", together);
  print("... as a burst", burst);
  print("... as a burst beside an older answer", older);
  CHECK(together.last - together.first < 0.05 * together.last);
  CHECK(burst.first < 0.15 * together.first && burst.median < 0.7 * together.median);
  CHECK(burst.end <= 1.05 * together.end);
  std::printf("the older answer paused %.1f ms at most\n", older.pause);
  CHECK(older.pause <= Reader::kCallMs + fake::kRoundMs);
}

}  // namespace

int main() {
  test_budget();
  test_least_rate();
  test_no_least();
  test_burst();
  std::printf("berghain reader_test: ok\n");
}
