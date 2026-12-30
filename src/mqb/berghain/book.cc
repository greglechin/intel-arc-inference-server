#include "mqb/berghain/book.h"

#include <algorithm>
#include <bit>
#include <numeric>
#include <cmath>
#include <utility>

namespace mqb::berghain {

double shipped_ms(std::span<const Timed> points, uint32_t rows, uint32_t requests, uint32_t depth) {
  uint32_t group = 0, nearest = UINT32_MAX;
  for (const Timed& t : points) {
    const uint32_t far = t.requests > requests ? t.requests - requests : requests - t.requests;
    if (t.rows == rows && far < nearest) {
      nearest = far;
      group = t.requests;
    }
  }
  if (nearest == UINT32_MAX) return 0;
  // The two points around the depth, or the two at the end it lies past. The planner asks for every list it weighs.
  const Timed *below[2] = {}, *above[2] = {};   // the nearest first
  for (const Timed& t : points) {
    if (t.rows != rows || t.requests != group) continue;
    const bool under = t.depth < depth;
    const Timed** const at = under ? below : above;
    const auto nearer = [&](const Timed* o) { return !o || (under ? t.depth > o->depth : t.depth < o->depth); };
    if (nearer(at[0])) at[1] = std::exchange(at[0], &t);
    else if (nearer(at[1])) at[1] = &t;
  }
  if (!(below[0] && above[0]) && !below[1] && !above[1]) return (below[0] ? below[0] : above[0])->ms;
  const Timed& lo = below[0] && above[0] ? *below[0] : below[0] ? *below[1] : *above[0];
  const Timed& hi = below[0] && above[0] ? *above[0] : below[0] ? *below[0] : *above[1];
  if (hi.depth == lo.depth) return lo.ms;
  const double at = (double(depth) - lo.depth) / (double(hi.depth) - lo.depth);
  return std::max(0.0, std::lerp(lo.ms, hi.ms, at));
}

Book::Book(const CardFacts& cards, std::span<const SourceFacts> sources, const PromptFacts& prompts)
    : cards_(cards), sources_(sources.begin(), sources.end()), prompts_(prompts) {
  for (const Timed& t : prompts_.call_ms) prompt_points_.push_back(t.rows);
  std::ranges::sort(prompt_points_);
  prompt_points_.erase(std::ranges::unique(prompt_points_).begin(), prompt_points_.end());
}

void Book::Cell::add(double r) {
  ratio[n++ % kKeep] = float(r);
  if (n < kEnough) return;
  const uint32_t have = std::min(n, kKeep);
  std::array<float, kKeep> sorted = ratio;
  std::ranges::sort(std::span(sorted).first(have));
  figure = sorted[have / 3];
}

uint64_t Book::key(Kind kind, uint32_t what, uint32_t requests, uint32_t depth) {
  // requests in groups 1, 2, 3..4, 5..8, 9..16, more; depth by powers of two from 1,024
  const uint32_t group = std::min<uint32_t>(std::bit_width(std::max(requests, 1u) - 1u), 5);
  uint32_t d = 0;
  while (d < 15 && (uint32_t(1024) << d) < depth) ++d;
  return uint64_t(kind) << 60 | uint64_t(what) << 16 | uint64_t(group) << 8 | d;
}

namespace {
constexpr uint64_t of_what(uint64_t cell) { return cell >> 16; }
}  // namespace

double Book::learned(uint64_t cell) const {
  if (!learns()) return 1.0;
  if (const auto c = cells_.find(cell); c != cells_.end())
    if (const double f = c->second.figure; f > 0) return f;
  const auto l = last_.find(of_what(cell));
  return l != last_.end() ? l->second : 1.0;
}

void Book::took(uint64_t cell, double shipped, double ms) {
  if (!learns() || shipped <= 0 || ms <= 0) return;
  Cell& c = cells_[cell];
  c.add(ms / shipped);
  if (c.figure > 0) last_[of_what(cell)] = c.figure;
}

double Book::list_shipped(int list, const Shape& shape) const {
  return shipped_ms(facts(list).ms, facts(list).rows, shape.requests, shape.depth);
}

void Book::lists(const Shape& shape, bool trees, std::vector<Pick>& out) const {
  out.clear();
  for (size_t i = 0; i < cards_.lists.size(); ++i) {
    const ListFacts& l = cards_.lists[i];
    if (trees != l.trees || (l.one_request && !shape.one_in_order)) continue;
    if (shape.requests < l.least || shape.requests > l.most || shape.requests > l.rows) continue;
    if (!l.deal.empty() && shape.requests != l.deal.size() &&
        (shape.requests > l.deal.size() || !std::ranges::all_of(l.deal, [&](uint32_t d) { return d == l.deal[0]; })))
      continue;
    if (shape.deepest < l.from || shape.deepest >= l.until) continue;
    const double shipped = list_shipped(int(i), shape);
    if (shipped <= 0) continue;   // a list without a time is not planned with
    const uint64_t cell = key(kList, uint32_t(i), shape.requests, shape.depth);
    const auto c = cells_.find(cell);
    out.push_back({int(i), shipped * learned(cell), learns() && (c == cells_.end() || c->second.n < kEnough)});
  }
  std::ranges::stable_sort(out, {}, &Pick::ms);
}

bool Book::takes(int list, std::span<const uint32_t> rows, std::span<const uint32_t> room) const {
  const ListFacts& l = facts(list);
  uint32_t total = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (rows[i] > room[i] || (l.run != 0 && rows[i] > l.run)) return false;
    if (!l.deal.empty() && (rows[i] > l.deal[i] || (l.padded && l.deal[i] > room[i]))) return false;
    total += rows[i];
  }
  return total <= l.rows;
}

bool Book::fills(int list, std::span<const uint32_t> rows) const {
  const ListFacts& l = facts(list);
  return !l.whole || std::accumulate(rows.begin(), rows.end(), 0u) == l.rows;
}

Book::Pick Book::list(const Shape& shape, bool trees, std::span<const uint32_t> rows,
                      std::span<const uint32_t> room) const {
  std::vector<Pick> all;
  lists(shape, trees, all);
  for (const Pick& p : all)
    if (takes(p.list, rows, room) && fills(p.list, rows)) return p;
  return {};
}

std::vector<uint32_t> Book::together(std::span<const Stand> of) const {
  std::vector<uint32_t> best, take;
  double best_ms = 0;
  for (const ListFacts& l : cards_.lists) {
    if (l.trees) continue;
    const bool alike = std::ranges::all_of(l.deal, [&](uint32_t d) { return d == l.deal[0]; });
    uint32_t most = std::min({l.most, l.rows, uint32_t(of.size())}), least = std::max(l.least, 1u);
    if (!l.deal.empty()) most = std::min(most, uint32_t(l.deal.size()));
    if (!l.deal.empty() && !alike) least = std::max(least, uint32_t(l.deal.size()));
    if (l.whole) least = std::max(least, l.rows);
    if (l.one_request) most = std::min(most, 1u);
    if (most < std::max<size_t>(least, best.size())) continue;
    // each share to the first request behind the last one that has the room; one that stands deep enough is among them
    const auto fits = [&](uint32_t i, size_t share) {
      return of[i].pos < l.until && of[i].room >= (l.padded ? l.deal[share] : 1u) && (!l.one_request || of[i].in_order);
    };
    take.clear();
    bool has = false;
    for (uint32_t i = 0; i < of.size() && take.size() < most; ++i) {
      if (!fits(i, take.size()) || (!has && of[i].pos < l.from && take.size() + 1 == most)) continue;
      take.push_back(i);
      has = has || of[i].pos >= l.from;
    }
    if (!has || take.size() < least || take.size() < best.size()) continue;
    uint64_t sum = 0;
    for (const uint32_t i : take) sum += of[i].pos;
    const double ms = shipped_ms(l.ms, l.rows, uint32_t(take.size()), uint32_t(sum / take.size()));
    if (ms <= 0 || (take.size() == best.size() && ms >= best_ms)) continue;
    best = take;
    best_ms = ms;
  }
  return best;
}

double Book::pass_shipped(uint32_t source, std::span<const PassRows> passes, uint32_t depth) const {
  const SourceFacts& s = sources_[source];
  if (s.passes != 0 && passes.size() > s.passes) return -1;
  double ms = 0;
  for (const PassRows& p : passes) {
    const double one = shipped_ms(s.pass_ms, p.rows, p.requests, depth);
    if (one <= 0) return -1;
    ms += s.stepwise ? one * p.depth : one;
  }
  return ms;
}

namespace {
uint32_t asked(std::span<const PassRows> passes) {
  uint32_t n = 0;
  for (const PassRows& p : passes) n += p.requests;
  return n;
}
}  // namespace

double Book::pass(uint32_t source, std::span<const PassRows> passes, uint32_t depth) const {
  const double shipped = pass_shipped(source, passes, depth);
  return shipped <= 0 ? shipped : shipped * learned(key(kPass, source, asked(passes), depth));
}

double Book::prompt_shipped(uint32_t rows, uint32_t depth) const {
  const std::vector<uint32_t>& p = prompt_points_;   // the line through the two points around
  if (p.empty()) return 0;
  const auto at = [&](uint32_t r) { return shipped_ms(prompts_.call_ms, r, 1, depth); };
  if (p.size() == 1) return at(p[0]);
  size_t i = 1;
  while (i + 1 < p.size() && p[i] < rows) ++i;
  const double f = (double(rows) - p[i - 1]) / (double(p[i]) - p[i - 1]);
  return std::max(0.0, std::lerp(at(p[i - 1]), at(p[i]), f));
}

double Book::prompt(uint32_t rows, uint32_t depth) const {
  return prompt_shipped(rows, depth) * learned(key(kPrompt, 0, std::bit_width(rows), depth));
}

uint32_t Book::prompt_rows(double ms, uint32_t pos) const {
  const uint32_t grid = std::max(1u, prompts_.grid);
  uint32_t fits = 0, over = prompts_.most_rows / grid + 1;   // in grid steps: the time rises with the rows
  while (over - fits > 1) {
    const uint32_t mid = fits + (over - fits) / 2;
    (prompt(mid * grid, pos + mid * grid) <= ms ? fits : over) = mid;
  }
  return fits * grid;
}

uint32_t Book::prompt_rows_at(double share, uint32_t pos) const {
  const uint32_t grid = std::max(1u, prompts_.grid);
  const auto rate = [&](uint32_t rows) { return rows / std::max(prompt(rows, pos + rows), 1e-9); };
  double best = 0;   // on a line the rate has no peak between two points
  for (const uint32_t rows : prompt_points_)
    if (rows <= prompts_.most_rows) best = std::max(best, rate(rows));
  if (prompts_.most_rows > 0) best = std::max(best, rate(prompts_.most_rows));
  uint32_t rows = grid;
  while (rows + grid <= prompts_.most_rows && rate(rows) < share * best) rows += grid;
  return rows;
}

bool Book::first_pass(uint32_t source, std::span<const PassRows> passes) {
  bool first = false;
  for (const PassRows& p : passes)
    first |= ran_.insert(uint64_t(source + 1) << 48 | uint64_t(p.requests) << 32 | p.rows).second;
  return first;
}

void Book::list_took(int list, const Shape& shape, double ms) {
  took(key(kList, uint32_t(list), shape.requests, shape.depth), list_shipped(list, shape), ms);
}

void Book::pass_took(uint32_t source, std::span<const PassRows> passes, uint32_t depth, double ms) {
  took(key(kPass, source, asked(passes), depth), pass_shipped(source, passes, depth), ms);
}

void Book::prompt_took(uint32_t rows, uint32_t depth, double ms) {
  took(key(kPrompt, 0, std::bit_width(rows), depth), prompt_shipped(rows, depth), ms);
}

}  // namespace mqb::berghain
