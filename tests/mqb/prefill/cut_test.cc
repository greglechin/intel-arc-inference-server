// The one rule that cuts a prompt call (mqb/prefill/cut.h). Host arithmetic, no card, no model file.
//   - what every plan holds, over many calls, values and numbers of cards: each row of each run once and in order, a
//     chunk's parts side by side, no chunk past the scratch or its requests, a walk's chunks, a part's end at every
//     snapshot point, one head a prompt, the taps' staging in one piece
//   - each value of the cut and of the scratch changes the plan it is there for
//   - with the values of a model's settings file the plan is the one that model's engine cuts: one request and several,
//     by length
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "model/muse15/sizes.h"
#include "model/qwen4/sizes.h"
#include "model/settings.h"
#include "mqb/prefill/cut.h"

namespace {
using Fiber = mqb::fiber::UbersMeerFiber;
using mqb::prefill::RunAt;
// a part as the engines' cutters name it: chunk, run, first position, rows
using Rows = std::array<uint32_t, 4>;

constexpr uint32_t kAny = UINT32_MAX;

mqb::prefill::Plan plan_of(const std::vector<RunAt>& runs, const mqb::prefill::Cut& cut, const mqb::prefill::Room& room, uint32_t cards = 2,
                  uint32_t call_rows = 0, uint32_t window = 0) {
  const mqb::prefill::PlanAsk ask{runs, mqb::prefill::Pass::L0, cards, room, call_rows, window, 1u << 20};
  const std::string why = mqb::prefill::refused(ask, cut);
  if (!why.empty()) {
    std::fprintf(stderr, "refused: %s\n", why.c_str());
    std::exit(1);
  }
  return mqb::prefill::plan(ask, cut, [cards](uint32_t rows, uint32_t) {
    return Fiber(cards, Fiber::Rule{.min_rows = 1025, .step = 64}, rows);
  });
}

// What holds for every plan.
void holds(const mqb::prefill::Plan& p, const std::vector<RunAt>& runs, const mqb::prefill::Cut& cut, const mqb::prefill::Room& room,
           uint32_t cards, uint32_t window) {
  std::vector<uint32_t> at(runs.size()), ends(runs.size(), 0);
  for (size_t k = 0; k < runs.size(); ++k) at[k] = runs[k].pos;
  uint32_t chunk = 0, staged = 0;
  for (uint32_t w = 0; w < p.walks.size(); ++w) {
    CHECK_EQ(p.walks[w].chunk0, chunk);
    CHECK(p.walks[w].chunks > 0);
    if (!cut.joined) CHECK(p.walks[w].chunks <= cut.lanes);
    std::vector<uint32_t> behind(runs.size(), 0);   // the rows of the call from a run's first imaged point of the walk on
    for (uint32_t i = 0; i < p.walks[w].chunks; ++i, ++chunk) {
      const mqb::prefill::Chunk& c = p.chunks.at(chunk);
      CHECK_EQ(c.walk, w);
      CHECK_EQ(c.index, i);
      CHECK_EQ(c.of, p.walks[w].chunks);
      CHECK(c.rows > 0 && c.rows <= room.rows);
      CHECK_EQ(c.split.rows(), c.rows);
      CHECK_EQ(c.split.cards(), cards);
      CHECK_EQ(c.split.split(), cards > 1 && c.rows >= 1025);
      uint32_t row = 0, requests = 0;
      bool heads = false, lands = false;
      for (size_t j = 0; j < c.parts.size(); ++j) {
        const mqb::prefill::Part& t = c.parts[j];
        const RunAt& r = runs.at(t.run);
        CHECK_EQ(t.request, r.request);
        CHECK_EQ(t.row0, row);
        CHECK_EQ(t.pos, at[t.run]);
        CHECK(t.rows > 0);
        CHECK_EQ(t.first, t.pos == r.pos);
        CHECK_EQ(t.last, r.last && t.pos + t.rows == r.pos + r.n);
        CHECK_EQ(t.snap, std::ranges::find(r.snaps, t.pos + t.rows) != r.snaps.end());
        CHECK(!t.image || (t.snap && room.image));
        if (t.image) behind[t.run] = std::max(behind[t.run], r.pos + r.n - t.pos - t.rows);
        for (uint32_t s : r.snaps) CHECK(s <= t.pos || s >= t.pos + t.rows);   // no point inside a part
        requests += j == 0 || c.parts[j - 1].run != t.run;
        // a drafter's rows: inside the window before the point the part's request is next read at
        const auto point = std::ranges::find_if(r.snaps, [&](uint32_t s) { return s >= t.pos + t.rows; });
        const uint32_t next = point != r.snaps.end() ? *point : std::max(r.reach, r.pos + r.n);
        for (uint32_t row : {0u, t.rows / 2, t.rows - 1})
          CHECK_EQ(row >= t.tap0, window != 0 && t.pos + row + window >= next);
        if (t.tap0 < t.rows) {
          CHECK_EQ(t.stage, staged);
          CHECK(p.tap_from[t.run] <= t.pos + t.tap0);
          staged += t.rows - t.tap0;
        }
        ends[t.run] += t.last;
        heads = heads || t.last, lands = lands || t.snap;
        row += t.rows, at[t.run] += t.rows;
      }
      CHECK_EQ(row, c.rows);
      // a run that goes on in the next chunk is cut on a multiple from its first row here, whatever points lie inside
      for (size_t k = 0; k < runs.size(); ++k) {
        uint32_t rows = 0;
        const mqb::prefill::Part* end = nullptr;
        for (const mqb::prefill::Part& t : c.parts)
          if (t.run == k) rows += t.rows, end = &t;
        if (end && !end->snap && at[k] < runs[k].pos + runs[k].n && cut.multiple > 1 && rows >= cut.multiple)
          CHECK_EQ(rows % cut.multiple, 0u);
        const uint32_t of = runs[k].cut_end != 0 ? runs[k].cut_end - runs[k].cut_from : runs[k].n;
        if (end && !end->snap && at[k] < runs[k].pos + runs[k].n) CHECK(of > cut.whole);   // else it goes whole
      }
      CHECK(requests <= room.requests);
      CHECK_EQ(c.heads, heads);
      if (lands) CHECK(c.lands);
    }
    if (!cut.joined) CHECK(std::accumulate(behind.begin(), behind.end(), uint64_t(0)) <= cut.image_back);
  }
  CHECK_EQ(chunk, p.chunks.size());
  CHECK_EQ(staged, p.staged);
  for (size_t k = 0; k < runs.size(); ++k) {
    CHECK_EQ(at[k], runs[k].pos + runs[k].n);
    CHECK_EQ(ends[k], uint32_t(runs[k].last));
  }
}

struct Draws {   // the same numbers every run
  uint64_t s = 88172645463325252ull;
  uint32_t below(uint32_t n) {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return uint32_t(s % n);
  }
};

void every_plan() {
  Draws d;
  for (uint32_t round = 0; round < 20000; ++round) {
    const uint32_t cards = 1u << d.below(3);
    mqb::prefill::Cut cut;
    cut.lanes = 1 + d.below(4);
    cut.joined = d.below(2);
    cut.rows = {{0, 512u << d.below(3)}};
    if (d.below(2)) cut.rows.push_back({8192, 4096});
    cut.even = d.below(2) ? 64u << d.below(3) : 0;
    cut.even_from = d.below(2) ? 1024 : 0;
    cut.multiple = d.below(2) ? 64 : 1;
    cut.whole = d.below(2) ? 384 : 0;
    cut.slack = d.below(2) ? 256 : 0;
    cut.runs = 8;
    mqb::prefill::Room room{.rows = 4096, .requests = 1 + d.below(8), .image = d.below(2) != 0};
    cut.image_back = std::array{72u, 4096u, kAny}[d.below(3)];
    room.image_tail = std::array{0u, 72u, kAny}[d.below(3)];
    room.images = cut.lanes * (1 + d.below(3));
    const uint32_t K = 1 + d.below(cut.runs), window = d.below(2) ? 4096 : 0;
    std::vector<std::vector<uint32_t>> snaps(K);
    std::vector<RunAt> runs(K);
    for (uint32_t k = 0; k < K; ++k) {
      runs[k] = {.request = 15 - k, .pos = d.below(3) * d.below(9000), .n = 1 + d.below(d.below(2) ? 200 : 9000)};
      runs[k].last = d.below(2);
      runs[k].reach = d.below(2) ? runs[k].pos + runs[k].n + d.below(20000) : 0;
      for (uint32_t at = runs[k].pos + 1 + d.below(3000); at < runs[k].pos + runs[k].n; at += 1 + d.below(3000))
        snaps[k].push_back(at);
    }
    for (uint32_t k = 0; k < K; ++k) runs[k].snaps = snaps[k];
    holds(plan_of(runs, cut, room, cards, d.below(3) == 0 ? 1024 : 0, window), runs, cut, room, cards, window);
  }
}

std::vector<uint32_t> chunk_rows(const mqb::prefill::Plan& p) {
  std::vector<uint32_t> out;
  for (const mqb::prefill::Chunk& c : p.chunks) out.push_back(c.rows);
  return out;
}
using List = std::vector<uint32_t>;

// Each value alone against the same call without it.
void every_value() {
  mqb::prefill::Cut base;
  base.rows = {{0, 2048}}, base.lanes = 2, base.multiple = 64, base.runs = 8;
  const mqb::prefill::Room room{.rows = 4096, .requests = 8, .image = true};
  const std::vector<RunAt> one{{.request = 0, .n = 6200, .last = true}};
  const auto rows = [&](const mqb::prefill::Cut& c, const std::vector<RunAt>& runs, const mqb::prefill::Room& r, uint32_t call = 0) {
    return chunk_rows(plan_of(runs, c, r, 2, call));
  };
  CHECK(rows(base, one, room) == (List{2048, 2048, 2048, 56}));
  CHECK_EQ(plan_of(one, base, room).walks.size(), 2u);
  const auto with = [&](auto&& set) {
    mqb::prefill::Cut c = base;
    set(c);
    return c;
  };
  // the chunks' rows by the rows a prompt has to read: these, up to the end the caller knows of, or what it says
  const mqb::prefill::Cut by_end = with([](mqb::prefill::Cut& c) { c.rows = {{0, 2048}, {8192, 4096}}; });
  CHECK(rows(by_end, one, room) == rows(base, one, room));
  CHECK(rows(by_end, {{.request = 0, .n = 6200, .reach = 9000}}, room) == (List{4096, 2104}));
  CHECK(rows(by_end, {{.request = 0, .pos = 50000, .n = 6200}}, room) == rows(base, one, room));
  CHECK(rows(by_end, {{.request = 0, .pos = 50000, .n = 6200, .to_read = 9000}}, room) == (List{4096, 2104}));
  CHECK(rows(by_end, {{.request = 0, .n = 6200, .reach = 9000}}, {.rows = 3072, .requests = 8}) ==
        (List{3072, 3072, 56}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.slack = 256; }), one, room) == (List{2048, 2048, 2104}));
  const mqb::prefill::Cut joined = with([](mqb::prefill::Cut& c) { c.joined = true; });
  CHECK_EQ(plan_of(one, joined, room).walks.size(), 1u);
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.joined = true, c.slack = 256; }), one, room) == (List{2048, 2048, 2104}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.lanes = 4; }), one, room) == (List{2048, 2048, 2048, 56}));
  CHECK_EQ(plan_of(one, with([](mqb::prefill::Cut& c) { c.lanes = 4; }), room).walks.size(), 1u);
  const std::vector<RunAt> small{{.request = 0, .n = 1500}};
  CHECK(rows(base, small, room) == (List{1500}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.even = 64; }), small, room) == (List{768, 732}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.even = 256; }), small, room) == (List{768, 732}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.even = 1024; }), small, room) == (List{1024, 476}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.even = 64, c.even_from = 2000; }), small, room) == (List{1500}));
  const std::vector<RunAt> two{{.request = 0, .n = 1000}, {.request = 1, .n = 1500}};
  CHECK(rows(base, two, room) == (List{2024, 476}));   // 1048 rows of the second, down to 1024
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.multiple = 1; }), two, room) == (List{2048, 452}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.whole = 1500; }), two, room) == (List{1000, 1500}));
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.whole = 1499; }), two, room) == rows(base, two, room));
  const std::vector<RunAt> part{two[0], {.request = 1, .n = 1500, .cut_from = 0, .cut_end = 9000}};
  CHECK(rows(with([](mqb::prefill::Cut& c) { c.whole = 1500; }), part, room) == rows(base, two, room));   // of a longer cut
  CHECK(rows(base, two, {.rows = 4096, .requests = 1}) == (List{1000, 1500}));
  CHECK(rows(base, two, room, 1024) == (List{512, 488, 512, 512, 476}));   // 24 rows are no multiple: the next walk
  // snapshot points
  const List at{2000};
  const std::vector<RunAt> snap{{.request = 0, .n = 3000, .snaps = at}};
  CHECK(rows(base, snap, room) == (List{2048, 952}));
  CHECK(rows(base, snap, {.rows = 4096, .requests = 8}) == (List{2000, 1000}));
  CHECK_EQ(plan_of(snap, base, {.rows = 4096, .requests = 8}).walks.size(), 2u);
  CHECK_EQ(plan_of(snap, with([](mqb::prefill::Cut& c) { c.image_back = 72; }), room).walks.size(), 2u);
  CHECK_EQ(plan_of(snap, with([](mqb::prefill::Cut& c) { c.image_back = 1000; }), room).walks.size(), 1u);
  // the rows that may follow points are the walk's, its runs' together: the second run's point ends it, the first's not
  const List at_first{800}, at_second{900};
  const std::vector<RunAt> pair{{.request = 0, .n = 1500, .snaps = at_first}, {.request = 1, .n = 1500, .snaps = at_second}};
  CHECK_EQ(plan_of(pair, with([](mqb::prefill::Cut& c) { c.image_back = 1300; }), room).walks.size(), 1u);
  const mqb::prefill::Plan ended = plan_of(pair, with([](mqb::prefill::Cut& c) { c.image_back = 1299; }), room);
  CHECK_EQ(ended.walks.size(), 2u);
  for (const mqb::prefill::Part& t : ended.parts) CHECK_EQ(t.image, t.snap && t.run == 0);
  mqb::prefill::Room tail = room;
  tail.image_tail = 72;
  CHECK(rows(base, snap, tail) == (List{2000, 1000}));
  const List near{2000, 2100};
  const std::vector<RunAt> points{{.request = 0, .n = 2160, .snaps = near}};
  const mqb::prefill::Cut wide = with([](mqb::prefill::Cut& c) { c.rows = {{0, 4096}}, c.joined = true; });
  CHECK(rows(wide, points, tail) == (List{2000, 160}));
  CHECK(rows(wide, points, room) == (List{2160}));
  mqb::prefill::Room images = room;
  images.images = 2;   // one a chunk of two in flight
  CHECK_EQ(plan_of(points, wide, images).chunks.size(), 2u);
  // a point inside the first of three chunks: the second starts on a multiple from the run's start and is whole
  const List inside{1000};
  const std::vector<RunAt> three{{.request = 0, .n = 100}, {.request = 1, .n = 6000, .snaps = inside}};
  const mqb::prefill::Plan cut_on = plan_of(three, joined, room);
  CHECK(chunk_rows(cut_on) == (List{2020, 2048, 2032}));
  CHECK_EQ(cut_on.chunks[0].parts.size(), 3u);
  CHECK(cut_on.chunks[0].parts[1].snap);
  // what the rounds plan with
  mqb::prefill::Cut told = by_end;
  told.least = 512, told.grid = 64, told.block = 2048, told.stride = 4096, told.tail = 1, told.margin = 8;
  CHECK_EQ(mqb::prefill::facts(told, room).most_rows, 8192u);
  CHECK_EQ(mqb::prefill::facts(told, {.rows = 2048, .requests = 3}).most_rows, 4096u);
  CHECK_EQ(mqb::prefill::facts(told, {.rows = 2048, .requests = 3}).requests, 6u);
  CHECK_EQ(mqb::prefill::facts(told, room).least_rows, 512u);
  CHECK(!mqb::prefill::facts(told, room).reads_on && mqb::prefill::facts(joined, room).reads_on);
}

// The plan's rows as the engines' cutters name them.
std::vector<Rows> parts_of(const mqb::prefill::Plan& p) {
  std::vector<Rows> out;
  for (uint32_t c = 0; c < p.chunks.size(); ++c)
    for (const mqb::prefill::Part& t : p.chunks[c].parts) out.push_back({c, t.run, t.pos, t.rows});
  return out;
}
void same(const char* what, uint32_t n, const std::vector<Rows>& plan, const std::vector<Rows>& engine) {
  if (plan == engine) return;
  std::fprintf(stderr, "%s, %u rows: chunk, run, position, rows of the plan and of the engine\n", what, n);
  for (size_t i = 0; i < std::max(plan.size(), engine.size()); ++i) {
    for (const auto* v : {&plan, &engine})
      if (i < v->size()) std::fprintf(stderr, "  [%u %u %u %u]", (*v)[i][0], (*v)[i][1], (*v)[i][2], (*v)[i][3]);
      else std::fprintf(stderr, "  [-]");
    std::fputc('\n', stderr);
  }
  std::exit(1);
}
const List kLengths{1,    7,    63,   64,   65,   100,  448,   1000,  1023,  1024,  1025,  1300,  2047,  2048, 2049,
                    3000, 4095, 4096, 4097, 6000, 8191, 8192,  8193,  9000,  12116, 16384, 20000, 32767, 32768,
                    32769, 40000, 65536, 130000};
// A pair's even share of an odd number of rows whose half lies on the grid: the engines give the first chunk one row
// fewer than the second, the plan a step more.
bool half_on_grid(uint32_t rows, uint32_t grid) { return rows % 2 == 1 && rows > 1 && rows / 2 % grid == 0; }

// A model's cut on two cards, as its settings file gives it.
mqb::prefill::Cut cut_of(const model::Settings& settings) { return mqb::prefill::cut_of(settings, 2, mqb::prefill::Pass::L0, false); }

void qwen38_one() {
  // no image: the cards end at each point
  const mqb::prefill::Room room{.rows = 2048, .requests = 8};
  struct Case {
    uint32_t base, n;
    bool hooked;
    std::vector<std::array<uint32_t, 2>> chunks;   // position, rows
  };
  const std::vector<Case> cases{
      {0, 2048, false, {{0, 1024}, {1024, 1024}}},
      {0, 2820, false, {{0, 1472}, {1472, 1348}}},
      {0, 6000, false, {{0, 2048}, {2048, 2048}, {4096, 960}, {5056, 944}}},
      {100, 42, false, {{100, 42}}},   // one chunk: no pair
      {7, 100, false, {{7, 64}, {71, 36}}},
      // with states kept: every 4096 rows, the last block end, then the last multiple of 64 at least 8 before the end
      {0, 7000, true, {{0, 2048}, {2048, 2048}, {4096, 1024}, {5120, 1024}, {6144, 448}, {6592, 384}, {6976, 24}}},
  };
  const mqb::prefill::Cut cut = cut_of(model::kQwen38);
  for (const Case& c : cases) {
    List points;
    if (c.hooked)
      for (uint32_t at = mqb::prefill::next_point(mqb::prefill::facts(cut, room), c.base, c.base + c.n); at < c.base + c.n;
           at = mqb::prefill::next_point(mqb::prefill::facts(cut, room), at, c.base + c.n))
        points.push_back(at);
    std::vector<Rows> want;
    for (const auto& [pos, rows] : c.chunks) want.push_back({uint32_t(want.size()), 0, pos, rows});
    same("Qwen3.8, one request", c.n, parts_of(plan_of({{.request = 0, .pos = c.base, .n = c.n, .snaps = points}}, cut, room)),
         want);
  }
}

// A new prompt of 8,000 ids on two cards, its state kept at a system prompt's end, at the last block's end and at the grid
// point before its end, on both passes: a walk to each point further back than the settings' image_back, the last one over
// the grid point; with rows enough behind a point, one walk of two halves.
void qwen38_points() {
  const mqb::prefill::Room room{.rows = 4096, .requests = 1, .image = true, .images = 3};
  for (const mqb::prefill::Pass pass : {mqb::prefill::Pass::L0, mqb::prefill::Pass::L0Int8}) {
    const mqb::prefill::Cut cut = mqb::prefill::cut_of(model::kQwen38, 2, pass, false);
    const mqb::prefill::Facts f = mqb::prefill::facts(cut, room);
    List points{4992};
    for (uint32_t at = 0; (at = mqb::prefill::next_point(f, at, 8000)) < 8000;) points.push_back(at);
    CHECK(points == (pass == mqb::prefill::Pass::L0 ? List{4992, 6144, 7936} : List{4992, 6144}));
    CHECK_EQ(cut.image_back, 72u);
    CHECK_EQ(plan_of({{.request = 0, .n = 8000, .last = true, .snaps = points}}, cut, room, 2, 0, 2048).walks.size(), 3u);
    CHECK_EQ(mqb::prefill::waiting(cut, room).rows, 72u);

    mqb::prefill::Cut over = cut;
    over.image_back = 4096;
    const mqb::prefill::Plan p = plan_of({{.request = 0, .n = 8000, .last = true, .snaps = points}}, over, room, 2, 0, 2048);
    CHECK_EQ(p.walks.size(), 1u);
    CHECK_EQ(p.chunks.size(), 2u);
    for (const mqb::prefill::Part& part : p.parts) CHECK_EQ(part.image, part.snap);
    CHECK_EQ(mqb::prefill::waiting(over, room).points, 3u);
    CHECK_EQ(mqb::prefill::waiting(over, room).rows, 4096u);
  }
}

using Runs = std::vector<std::array<uint32_t, 2>>;   // position, rows
const std::vector<Runs> kCalls{{{0, 1000}, {0, 2000}},
                               {{0, 100}, {640, 100}},
                               {{0, 2048}, {0, 2048}},
                               {{1024, 1500}, {0, 700}, {64, 900}},
                               {{0, 512}, {0, 512}, {0, 512}, {0, 512}},
                               {{0, 3000}, {2048, 900}},
                               {{0, 40}, {0, 50}, {0, 2100}, {128, 1700}},
                               {{0, 300}, {0, 300}, {0, 300}, {0, 300}, {0, 300}, {0, 300}, {0, 300}, {0, 300}}};
std::vector<RunAt> runs_at(const Runs& call) {
  std::vector<RunAt> out;
  for (const auto& [pos, n] : call) out.push_back({.request = uint32_t(out.size()), .pos = pos, .n = n, .last = true});
  return out;
}

// The first of the two chunks `total` rows are shared out over: on the 256-row tiles of the products.
uint32_t shared_half(uint32_t total) { return total >= 1024 ? (total / 2 + 255) & ~255u : total; }

void muse() {
  const mqb::prefill::Cut cut = cut_of(model::kMuse15);
  const mqb::prefill::Room room{.rows = 4096, .requests = 8, .image = true};
  for (uint32_t base : {0u, 10u, 5000u})
    for (uint32_t n : kLengths) {
      if (n >= 1024 && half_on_grid(n, 256)) continue;
      std::vector<Rows> want;   // two chunks in flight from 1,024 to 8,192 rows, else chunks of the widest
      const uint32_t rows = n >= 1024 && n <= 8192 ? shared_half(n) : 4096;
      for (uint32_t at = 0; at < n; at += rows)
        want.push_back({uint32_t(want.size()), 0, base + at, std::min(rows, n - at)});
      same("Muse, one request", n, parts_of(plan_of({{.request = 0, .pos = base, .n = n}}, cut, room)), want);
    }
  // Qwen3.8's int8 pass reads in chunks as wide as its scratch, up to 16,384 rows; the lossless pass in the scratch's
  for (const uint32_t cards : {1u, 2u}) {
    const mqb::prefill::Cut wide = mqb::prefill::cut_of(model::kQwen38, cards, mqb::prefill::Pass::L0Int8, false);
    const mqb::prefill::Cut l0 = mqb::prefill::cut_of(model::kQwen38, cards, mqb::prefill::Pass::L0, false);
    CHECK_EQ(wide.rows.size(), 1u);
    CHECK_EQ(wide.rows[0].rows, 16384u);
    CHECK(l0.rows.empty());
    const auto of = [&](const mqb::prefill::Cut& c, uint32_t scratch, uint32_t n) {
      return chunk_rows(plan_of(runs_at({{0, n}}), c, {.rows = scratch, .requests = 8, .image = true}, cards));
    };
    if (cards == 1) {
      CHECK(of(wide, 16384, 10000) == (List{10000}));
      CHECK(of(wide, 16384, 40000) == (List{16384, 16384, 7232}));
      CHECK(of(wide, 8192, 10000) == (List{8192, 1808}));
      CHECK(of(wide, 4096, 10000) == of(l0, 4096, 10000));   // a scratch of the model's own width: the same chunks
    } else {
      CHECK(of(wide, 16384, 10000) == (List{5056, 4944}));
      CHECK(of(wide, 16384, 40000) == (List{16384, 16384, 3648, 3584}));
      CHECK(of(wide, 4096, 10000) == of(l0, 4096, 10000));
    }
  }
  // the int8 pass: a run of up to 192 rows a card rounds by its number of rows and is not cut, a longer one is
  const mqb::prefill::Cut int8 = mqb::prefill::cut_of(model::kMuse15, 2, mqb::prefill::Pass::L0Int8, false);
  CHECK_EQ(int8.whole, model::muse::split_rows(2));
  CHECK_EQ(mqb::prefill::cut_of(model::kMuse15, 1, mqb::prefill::Pass::L0Int8, false).whole, model::muse::split_rows(1));
  CHECK(chunk_rows(plan_of(runs_at({{0, 900}, {0, 907}}), int8, room)) == (List{964, 843}));
  CHECK(chunk_rows(plan_of(runs_at({{0, 300}, {0, 1700}}), int8, room)) == (List{1004, 996}));
  CHECK(chunk_rows(plan_of(runs_at({{0, 700}, {0, 380}}), int8, room)) == (List{700, 380}));
  CHECK(chunk_rows(plan_of(runs_at({{0, 900}, {0, 200}}), int8, room)) == (List{768, 332}));   // the longer one is cut
  for (const Runs& call : kCalls) {   // the first chunk's rows: the shared half, less what a cut on 64 leaves over
    uint32_t total = 0;
    for (const auto& r : call) total += r[1];
    if (total > 2 * 4096) continue;
    const mqb::prefill::Plan p = plan_of(runs_at(call), cut, room);
    const uint32_t half = shared_half(total);
    CHECK_EQ(p.chunks.size(), half < total ? 2u : 1u);
    CHECK(p.chunks[0].rows <= half && p.chunks[0].rows + 64 > half);
  }
}

void qwen4() {
  namespace q4 = model::qwen4;
  const mqb::prefill::Cut cut = cut_of(model::kFlashNext);
  CHECK_EQ(cut.lanes, q4::kTpPfChunks);
  for (const uint32_t scratch : {q4::kPfCWide, q4::kPfCLong, 2 * q4::kPfCLong}) {
    for (uint32_t i = 0; i < 2 * kLengths.size(); ++i) {   // a prompt from its start, and behind 50,000 rows
      const uint32_t n = kLengths[i / 2], base = i % 2 * 50000;
      // chunks of 2,048 rows up to a walk of them, then 4,096; from 32,768 ids on a quarter of the prompt in whole 2,048
      // rows, at most the scratch
      const uint32_t quarter = std::max((n + 3) / 4 + q4::kPfC - 1, q4::kPfCWide) / q4::kPfC * q4::kPfC;
      const uint32_t cap = n <= q4::kTpPfChunks * q4::kPfC ? q4::kPfC : n < 32768 ? q4::kPfCWide : std::min(quarter, scratch);
      std::vector<Rows> engine;
      for (uint32_t at = 0; at < n; at += cap)
        engine.push_back({uint32_t(engine.size()), 0, base + at, std::min(cap, n - at)});
      const mqb::prefill::Room room{.rows = scratch, .requests = 8, .image = true};
      same("Flash-Next, one request", n, parts_of(plan_of({{.request = 0, .pos = base, .n = n}}, cut, room)), engine);
    }
  }
  // several requests: a pass is filled from row 0, a run that crosses goes on from the last multiple of 64 that fits
  const mqb::prefill::Room room{.rows = 2048, .requests = 8, .image = true};
  same("Flash-Next, two requests", 2, parts_of(plan_of(runs_at({{0, 3000}, {0, 3000}}), cut, room)),
       {{0, 0, 0, 2048}, {1, 0, 2048, 952}, {1, 1, 0, 1088}, {2, 1, 1088, 1912}});
  for (const Runs& call : kCalls)
    for (const uint32_t snap : {0u, 640u}) {
      const List point{snap};
      std::vector<RunAt> runs = runs_at(call);
      for (RunAt& r : runs)
        if (snap > r.pos && snap < r.pos + r.n) r.snaps = point;
      holds(plan_of(runs, cut, room), runs, cut, room, 2, 0);
    }
}

void inkling2() {
  const mqb::prefill::Cut cut = cut_of(model::kInkling2);
  const mqb::prefill::Room room{.rows = 4096, .requests = 8, .image = true, .image_tail = 0};
  for (uint32_t i = 0; i < 2 * kLengths.size(); ++i) {   // a prompt from its start, and behind 50,000 rows
    const uint32_t n = kLengths[i / 2], base = i % 2 * 50000;
    // chunks of 2,048 rows, 4,096 from 8,192 ids on; a tail of up to 256 rows joins the last one where it has the room
    const uint32_t cap = n >= 8192 ? 4096 : 2048, last = std::min(4096u, cap + 256);
    std::vector<Rows> want;
    for (uint32_t at = 0, rows; at < n; at += rows) {
      rows = n - at <= last ? n - at : cap;
      want.push_back({uint32_t(want.size()), 0, base + at, rows});
    }
    same("Inkling 2 Mini, one request", n, parts_of(plan_of({{.request = 0, .pos = base, .n = n}}, cut, room)), want);
  }
}

// The calls of a start (split_call) with every model's settings on two cards: there is one exactly where the pass
// splits chunks, its plan has the split chunk, and with two requests that chunk holds rows of both.
void start_calls() {
  const struct {
    const char* name;
    const model::Settings& settings;
    mqb::prefill::Room room;
  } models[] = {
      {"Qwen3.8-27B", model::kQwen38, {.rows = 4096, .requests = 8, .image = true, .images = 8}},
      {"Muse Glimmer 1.5", model::kMuse15, {.rows = 4096, .requests = 8, .image = true, .image_tail = 64}},
      {"Inkling 2 Mini", model::kInkling2, {.rows = 16384, .requests = 8, .image = true, .image_tail = 0, .images = 8}},
      {"Qwen4-35B-A3B", model::kQwen4, {.rows = 16384, .requests = 8, .image = true, .images = 8}},
      {"Qwen3.8-Flash-Next", model::kFlashNext, {.rows = 16384, .requests = 8, .image = true, .images = 8}},
  };
  for (const auto& m : models)
    for (const mqb::prefill::Pass pass : {mqb::prefill::Pass::L0, mqb::prefill::Pass::L0Int8}) {
      const bool int8 = pass == mqb::prefill::Pass::L0Int8;
      const mqb::prefill::Cut cut = mqb::prefill::cut_of(m.settings, 2, pass, false);
      const auto split = [&](uint32_t rows, uint32_t chunks) { return Fiber::of(m.settings, 2, rows, int8, chunks); };
      const mqb::prefill::PlanAsk ask{{}, pass, 2, m.room, 0, 0, 1u << 20};
      const model::RowSplit* const rule = m.settings.prompt.row_split.find(2);
      const bool splits = rule && rule->rows(int8);
      const uint32_t one = mqb::prefill::split_call(ask, cut, split, 1, 1), two = mqb::prefill::split_call(ask, cut, split, 1, 2),
                     shared = mqb::prefill::split_call(ask, cut, split, 2, 1);
      std::printf("%s, %s: a split chunk from %u ids on, two in flight from %u, one of two requests from %u\n", m.name,
                  int8 ? "int8 pass" : "bf16 pass", one, two, shared);
      CHECK(splits == (one != 0) && splits == (shared != 0));
      CHECK(two == 0 || two >= one);
    }
}

}  // namespace

int main() {
  start_calls();
  every_plan();
  every_value();
  qwen38_one();
  qwen38_points();
  muse();
  qwen4();
  inkling2();
  std::puts("xmx_caesar_cut_test: ok");
  return 0;
}
