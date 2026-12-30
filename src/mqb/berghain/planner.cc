#include "mqb/berghain/planner.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace mqb::berghain {

double Planner::plain_price(const Book::Shape& shape) const {
  const std::vector<uint32_t> one(shape.requests, 1), any(shape.requests, UINT32_MAX);
  const Book::Pick p = book_.list(shape, false, one, any);
  if (p.list < 0) throw std::logic_error("Planner: no list takes a row of each request");
  return p.ms + book_.rest();
}

double Planner::plain_ms(const Book::Shape& shape) const {
  const Outcome& o = outcome(shape);
  return plain_price(shape) * (o.plain_rounds >= kEnough ? o.plain_ms / o.plain_price : 1.0);
}

void Planner::part(std::span<const Request> requests, const Book::Shape& shape) {
  for (const Request r : requests) step_.of.push_back({.request = r});
  const double plain = plain_price(shape);
  step_.plain += plain;
  step_.left += plain;
}

Planner::Mode Planner::begin(const Book::Shape& shape) {
  Outcome& o = outcome(shape);
  if (o.speed() == 0.0 || o.speed() >= shape.requests / plain_ms(shape)) {
    o.wait = kRetry, o.skipped = 0;
    return mode_ = Mode::Draft;
  }
  if (++o.skipped < o.wait) return mode_ = Mode::Plain;
  o.wait = std::min(2 * o.wait, kWindow), o.skipped = 0;
  return mode_ = Mode::Retry;
}

void Planner::trunks(std::span<const Candidate> c) {
  trunk_.resize(std::max(trunk_.size(), c.size()));
  line_.clear();
  branches_ = false;
  std::vector<uint8_t> nodes;
  for (size_t i = 0; i < c.size(); ++i) {
    draft_tree::trunk(c[i].drafts, nodes);
    const bool branches = nodes.size() < c[i].drafts.size();
    branches_ = branches_ || branches;
    trunk_[i].clear();
    if (c[i].grows) branches_ = true;   // its drafts are its trunk
    if (branches)
      for (const uint8_t n : nodes) trunk_[i].push_back(c[i].drafts.odds[n]);
    line_.push_back(branches ? std::span<const double>(trunk_[i]) : c[i].drafts.odds);
  }
}

Planner::Plan Planner::fill(std::span<const Candidate> c, const Book::Shape& shape, const Spent& spent, double sunk,
                            bool drafts, std::span<const uint32_t> tests, uint32_t due) {
  const uint32_t m = uint32_t(c.size());
  const double speed = outcome(shape).speed(), plain = plain_price(shape);
  // the step's other lists: their time, their plain rounds, and what the one of their requests with the least to spare has:
  // it may come to be one id behind, all rounds together
  double beside_ms = 0, beside_plain = 0, beside = std::numeric_limits<double>::infinity();
  if (shape.parted) {
    beside_ms = step_.ms + step_.left - plain;
    beside_plain = step_.plain - plain;
    for (const Step::Of& o : step_.of)
      if (!std::ranges::contains(c, o.request, &Candidate::request)) beside = std::min(beside, o.ids + of_[o.request].ahead + 1.0);
  }
  Plan top, trial;   // trial: on a list this server has hardly timed
  top.worth = trial.worth = -std::numeric_limits<double>::infinity();
  std::vector<Book::Pick> lists;
  std::vector<uint32_t> n(m);
  std::vector<double> ids(m);
  std::vector<uint8_t> barred(m);
  std::vector<uint32_t> rows(m), room(m);
  for (uint32_t i = 0; i < m; ++i) room[i] = c[i].room;
  for (const bool trees : {false, true}) {
    if (trees && !branches_) break;
    // the odds of candidate i's draft `at`, below 0 where it has none; a tree that grows makes the node here
    const auto odds = [&](uint32_t i, uint32_t at) {
      if (trees && c[i].grows) return c[i].grows->odds(at);
      const std::span<const double> of = trees ? c[i].drafts.odds : line_[i];
      return at < of.size() ? of[at] : -1.0;
    };
    const auto can = [&](uint32_t i) { return drafts && !barred[i] && n[i] + 1 < c[i].room && odds(i, n[i]) >= 0; };
    book_.lists(shape, trees, lists);
    bool tested = false;   // the cheapest list that takes the test drafts has been filled
    for (const Book::Pick& l : lists) {
      // The first list that takes the due test drafts runs them whatever the floor says; a retry goes no wider.
      const bool exempt = due > 0 && !tested;
      if (mode_ == Mode::Retry && due > 0 && !exempt) break;
      bool refused = false;   // the floor refused a deal of the likeliest drafts
      for (const bool weakest : {false, true}) {   // whose rows come first: the likeliest drafts', the requests' below the floor
        if (weakest && (!refused || exempt)) break;
        std::ranges::fill(n, 0u);
        std::ranges::fill(ids, 1.0);
        std::ranges::fill(barred, uint8_t(0));
        std::ranges::fill(rows, 1u);
        if (!book_.takes(l.list, rows, room)) break;
        std::optional<double> pass = spent(l.list, n);
        // one draft more of candidate i, or i is barred: what does not fit now fits no wider deal either
        const auto add = [&](uint32_t i) {
          ++rows[i];
          ++n[i];
          if (book_.takes(l.list, rows, room))
            if (const std::optional<double> p = spent(l.list, n); p) {
              pass = p;
              ids[i] += odds(i, n[i] - 1);
              return true;
            }
          --rows[i];
          --n[i];
          barred[i] = 1;
          return false;
        };
        bool all = true;   // of the tests that must be in; those behind them join where rows are free
        for (uint32_t t = 0; t < tests.size(); ++t) {
          const bool in = can(tests[t]) && add(tests[t]);
          if (!in && t < std::max(due, 1u)) all = false;
        }
        if (!all) break;
        while (true) {
          const double ms = *pass + l.ms + book_.rest(), floor = share_ * (ms - sunk + beside_ms) / (plain + beside_plain);
          uint32_t next = m;
          const bool none = std::ranges::all_of(n, [](uint32_t k) { return k == 0; });   // a plain round always holds
          bool holds = floor <= beside + 1e-9;
          double most = 0;
          for (uint32_t i = 0; i < m; ++i) {
            const Request r = c[i].request;
            const double below = floor + owed(r) - 1.0 - std::min(double(n[i]), rate(r) * (ids[i] - 1.0));
            if (below <= 1e-9) continue;
            holds = false;
            if (weakest && can(i) && below > most) {
              most = below;
              next = i;
            }
          }
          refused = refused || !holds;
          if ((holds || none || exempt) && book_.fills(l.list, rows)) {
            tested = tested || due > 0;
            const double sum = std::accumulate(ids.begin(), ids.end(), 0.0);
            const auto keep = [&](Plan& p, double w) {
              if (w <= p.worth) return;
              p = {l.list, trees, n, ids, sum, ms, w};
            };
            keep(top, worth(sum, ms, speed));
            if (l.untimed) keep(trial, worth(sum, ms - 0.1 * l.ms, speed));
          }
          if (next == m) {   // the likeliest draft not yet in
            most = 0;
            for (uint32_t i = 0; i < m; ++i)
              if (can(i) && odds(i, n[i]) > most) {
                most = odds(i, n[i]);
                next = i;
              }
          }
          if (next == m) break;
          add(next);
        }
      }
    }
  }
  return trial.list >= 0 && trial.worth >= top.worth ? trial : top;
}

Planner::Plan Planner::best(std::span<const Candidate> c, const Book::Shape& shape, const Spent& spent, double sunk) {
  // The requests whose first draft goes in whatever its odds: the due ones, the longest without a verified draft
  // first (a retry: at least one), then those whose last test draft was kept, then those that join.
  trunks(c);
  std::vector<uint32_t> tests;
  uint32_t due_n = 0;
  if (mode_ != Mode::Plain) {
    for (uint32_t i = 0; i < c.size(); ++i)
      if (!c[i].drafts.empty() && c[i].room > 1) tests.push_back(i);
    const auto rank = [&](uint32_t i) {
      const Standing& s = of_[c[i].request];
      if (due(c[i].request)) return 3;
      return s.follow || s.testing ? 2 : s.waited >= kWindow / 2 || mode_ == Mode::Retry ? 1 : 0;
    };
    std::ranges::stable_sort(tests, [&](uint32_t a, uint32_t b) {
      return rank(a) != rank(b) ? rank(a) > rank(b) : of_[c[a].request].waited > of_[c[b].request].waited;
    });
    due_n = uint32_t(std::ranges::count_if(tests, [&](uint32_t i) { return rank(i) == 3; }));
    if (mode_ == Mode::Retry && !tests.empty()) due_n = std::max(due_n, 1u);
    if (tests.empty() || (due_n == 0 && rank(tests[0]) < 2)) tests.clear();   // nobody to join
    std::erase_if(tests, [&](uint32_t i) { return rank(i) == 0; });
  }
  if (!tests.empty())
    if (Plan p = fill(c, shape, spent, sunk, true, tests, due_n); p.list >= 0) return p;
  Plan p = fill(c, shape, spent, sunk, mode_ == Mode::Draft, {}, 0);
  if (p.list < 0) throw std::logic_error("Planner: no list takes a row of each request");
  return p;
}

// What the asks' passes have room for beside them, at no pass more and none of more rows: a draft for each request that has
// none, then one more at a time for the one with the fewest.
void Planner::fill_up(std::vector<DraftAsk>& asks, std::span<const Asker> askers, uint32_t source, Drafters& drafters) {
  const SourceFacts& f = book_.sources()[source];
  std::vector<uint32_t> rows;
  for (const PassRows& p : drafters.passes(source, asks)) rows.push_back(p.rows);
  const auto fits = [&] { return std::ranges::equal(drafters.passes(source, asks), rows, {}, &PassRows::rows); };
  std::vector<uint32_t> most;   // of each ask
  for (size_t i = 0; i < askers.size(); ++i) {
    const Asker& a = askers[i];
    const uint32_t deepest = std::min(f.most, a.room - 1);
    if (most.size() < asks.size() && asks[most.size()].request == a.request) {
      most.push_back(deepest);
      continue;
    }
    if (!a.copy.empty() || deepest == 0 || (a.sampled && !f.samples)) continue;
    const auto at = asks.insert(asks.begin() + std::ptrdiff_t(most.size()),
                                DraftAsk{.request = a.request, .pos = a.pos, .anchor = a.anchor,
                                         .depth = f.whole_block ? deepest : 1, .temperature = a.temperature, .seed = a.seed});
    if (fits()) most.push_back(deepest);
    else asks.erase(at);
  }
  while (true) {
    DraftAsk* next = nullptr;
    for (size_t i = 0; i < asks.size(); ++i)
      if (asks[i].depth < most[i] && (!next || asks[i].depth < next->depth)) next = &asks[i];
    if (!next) return;
    ++next->depth;
    if (!fits()) most[size_t(next - asks.data())] = --next->depth;
  }
}

Planner::Ask Planner::ask(std::span<const Asker> askers, const Book::Shape& shape, Drafters& drafters) {
  Ask out;
  if (mode_ == Mode::Plain) return out;
  const std::span<const SourceFacts> sources = book_.sources();
  std::vector<Candidate> c(askers.size());
  std::vector<std::vector<double>> expected(askers.size());
  std::vector<DraftAsk> asks;
  double most_worth = -std::numeric_limits<double>::infinity();
  for (uint32_t s = 0; s < sources.size(); ++s) {
    const SourceFacts& f = sources[s];
    for (size_t i = 0; i < askers.size(); ++i) {
      const Asker& a = askers[i];
      c[i] = {.request = a.request, .room = a.room};
      if (!a.copy.empty()) {
        c[i].drafts = draft_tree::chain({}, a.copy);
        continue;
      }
      if (!a.sampled || f.samples) {
        const std::span<const double> odds = drafters.expect(s, a.request);
        expected[i].assign(odds.begin(), odds.end());
        c[i].drafts = draft_tree::chain({}, expected[i]);
        of_[a.request].drafts = true;
      }
    }
    const auto name = [&](int list, std::span<const uint32_t> n) {
      asks.clear();
      for (size_t i = 0; i < askers.size(); ++i) {
        const Asker& a = askers[i];
        if (n[i] == 0 || !a.copy.empty()) continue;
        const uint32_t more = f.whole_block ? f.most : f.stepwise ? std::min(n[i] + 1, book_.share(list, i) - 1) : n[i];
        const uint32_t depth = std::min({more, f.most, a.room - 1});
        asks.push_back({.request = a.request, .pos = a.pos, .anchor = a.anchor, .depth = depth,
                        .temperature = a.temperature, .seed = a.seed});
      }
    };
    const Spent spent = [&](int list, std::span<const uint32_t> n) -> std::optional<double> {
      name(list, n);
      if (asks.empty()) return 0.0;
      const double ms = book_.pass(s, drafters.passes(s, asks), shape.depth);
      if (ms <= 0) return std::nullopt;
      return ms;
    };
    const Plan p = best(c, shape, spent, 0.0);
    if (p.worth <= most_worth) continue;
    most_worth = p.worth;
    name(p.list, p.n);
    out = {};
    if (asks.empty()) continue;
    if (!f.stepwise) fill_up(asks, askers, s, drafters);
    const std::span<const PassRows> passes = drafters.passes(s, asks);
    out = {int(s), asks, {passes.begin(), passes.end()}, book_.pass(s, passes, shape.depth)};
  }
  const double speed = outcome(shape).speed();
  if (out.source < 0 || !sources[size_t(out.source)].stepwise || speed == 0.0) return out;
  // A step of the pass is shared by its requests: a draft less likely than its part of that time is not worth it.
  uint32_t deepest = 0;
  for (const DraftAsk& a : out.asks) deepest = std::max(deepest, a.depth);
  const double below = kTimeWeight * speed * out.ms / deepest / double(out.asks.size());
  for (DraftAsk& a : out.asks) {
    const Standing& s = of_[a.request];
    const bool test = mode_ == Mode::Retry || s.waited >= kWindow / 2 || s.follow || s.testing;
    a.stop_below = test ? 0.0 : below;
  }
  return out;
}

Planner::Plan Planner::cut(std::span<const Candidate> c, const Book::Shape& shape, double spent) {
  return best(c, shape, [&](int, std::span<const uint32_t>) { return std::optional(spent); }, spent);
}

void Planner::planned(std::span<const Candidate> c, const Plan& plan) {
  if (mode_ == Mode::Plain) return;
  for (size_t i = 0; i < c.size(); ++i) {
    Standing& s = of_[c[i].request];
    s.testing = plan.n[i] > 0 && (due(c[i].request) || s.follow || mode_ == Mode::Retry);
    s.follow = false;
    if (plan.n[i] > 0) s.waited = 0;
    else s.waited += s.drafts || !c[i].drafts.empty();
  }
}

void Planner::wrote(std::span<const Candidate> c, const Plan& plan, std::span<const uint32_t> kept,
                    const Book::Shape& shape, double ms, bool passed) {
  if (!book_.learns()) ms = plan.ms;   // a plan never follows the clock then
  Outcome& o = outcome(shape);
  const double plain = plain_ms(shape);
  const uint32_t ids = std::accumulate(kept.begin(), kept.end(), uint32_t(c.size()));
  const bool drafted = passed || std::ranges::any_of(plan.n, [](uint32_t n) { return n > 0; });
  if (drafted) {
    // a retry that wrote more than plain rounds do counts alone: what drafts were worth before is over
    const double plain_speed = shape.requests / plain;
    if (o.speed() > 0 && o.speed() < plain_speed && ids / ms >= plain_speed) o.ids = o.ms = 0;
    o.ids = o.ids * kFade + ids;
    o.ms = o.ms * kFade + ms;
    ++o.rounds;
  } else {
    o.plain_ms = o.plain_ms * kFade + ms;
    o.plain_price = o.plain_price * kFade + plan.ms;
    ++o.plain_rounds;
  }
  constexpr double kKeeps = 1.0 - 1.0 / kWindow;
  // in a step of `took` plain rounds
  const auto ahead = [&](Request r, double wrote, double took) { of_[r].ahead = of_[r].ahead * kKeeps + wrote - share_ * took; };
  for (size_t i = 0; i < c.size(); ++i) {
    Standing& s = of_[c[i].request];
    if (std::exchange(s.testing, false)) s.follow = kept[i] > 0;
    if (plan.n[i] > 0) {
      s.promised = s.promised * kKeeps + plan.each[i] - 1.0;
      s.kept = s.kept * kKeeps + kept[i];
    }
    if (!shape.parted) ahead(c[i].request, kept[i] + 1.0, drafted ? ms / plain : 1.0);
  }
  if (!shape.parted) return;
  step_.ms += ms;
  step_.left -= plain_price(shape);
  step_.drafted = step_.drafted || drafted;
  for (size_t i = 0; i < c.size(); ++i)
    if (const auto o = std::ranges::find(step_.of, c[i].request, &Step::Of::request); o != step_.of.end())
      o->ids = kept[i] + 1.0, o->stepped = true;
  if (!std::ranges::all_of(step_.of, &Step::Of::stepped)) return;
  for (const Step::Of& o : step_.of) ahead(o.request, o.ids, step_.drafted ? step_.ms / step_.plain : 1.0);
}

}  // namespace mqb::berghain
