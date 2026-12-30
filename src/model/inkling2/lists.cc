#include "model/inkling2/lists.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "model/inkling2/share.h"

namespace model::inkling2 {
namespace {
// The first position a step of 3 to 8 rows is faster at with its full visits' attention in key spans (Decode's deep
// form), for a card with every head and one with half of them. The spans cost about the same at every number of rows,
// so the fewer the rows, the deeper they start; 1 and 2 rows never take them.
constexpr uint32_t kNever = UINT32_MAX;
constexpr std::array<uint32_t, 6> kDeepFrom{kNever, 32768, 16384, 16384, 16384, 16384},
    kSplitDeepFrom{81920, 40960, 40960, 16384, 16384, 16384};
}  // namespace

Lists::Lists(const CopyAsk& ask, uint32_t cards, bool deep, bool trees) {
  const auto add = [&](const ListRow& r, const Recipe& how = {}) {
    rows.push_back(r);
    rows.back().at_start = false;   // recorded at its first use: most of the table is never asked for
    rows.back().paged = r.most == 0;   // the full visits find a request's rows through its table of pages
    rows.back().whole = r.role == ListRole::Step || r.role == ListRole::Tree;
    rows.back().grouped = r.rows > 1 && r.role != ListRole::Best;   // the projections and the controllers side by side
    recipes.push_back(how);
  };
  // A request's own steps. A row's bits are the same in every list but those of a deep step, whose attention rounds
  // its queries to bf16 and merges spans, and of the greedy head, which may miss the full head's winner.
  for (const bool logits : {true, false}) {
    if (!logits && ask.deterministic) continue;
    for (uint32_t m = 1; m <= kRows; ++m) {
      const uint32_t from =
          ask.deterministic || !deep || m < 3 ? kNever : (cards > 1 ? kSplitDeepFrom : kDeepFrom)[m - 3];
      ListRow r{.role = ListRole::Step, .rows = m, .kept = m == 1 ? 1u : 0u, .upto = from == kNever ? 0 : from,
                .exact = logits, .logits = logits};
      add(r);
      if (from == kNever) continue;
      r.from = from, r.upto = 0, r.exact = false;
      add(r, {.deep = true});
    }
  }
  for (uint32_t had = 2; had <= kRows; ++had)
    for (uint32_t kept = 1; kept <= had; ++kept) add({.role = ListRole::Keep, .rows = had, .kept = kept});
  // Steps of several requests, a request's rows at most kRows. The attention launches a run a request, so a step of
  // more requests than a card's is a recording of its own: what a step of fewer costs does not depend on the copy's.
  const uint32_t few = std::min(ask.requests, kInkling2.requests_a_card);
  std::vector<ListRow> shared;
  const auto share = [&](uint32_t m, uint32_t least, uint32_t most) {
    const ListRow r{.role = ListRole::Step, .rows = m, .least = least, .most = most, .run = kRows};
    if (r.most > 1 && r.held_by(ask.requests)) shared.push_back(r);   // one request has the lists of its own
  };
  for (uint32_t m = 2; m <= kStepRows; ++m) share(m, m > kRows ? 2 : 1, few);
  for (uint32_t m = few + 1; m <= kStepRows; ++m) share(m, few + 1, ask.requests);

  const uint32_t widest = std::max(most_rows(rows), most_rows(shared));
  for (uint32_t m = 1; m <= widest; ++m) add({.role = ListRole::Best, .rows = m, .least = 1, .most = ask.requests});
  if (trees) {
    if (widest < kStepRows) add({.role = ListRole::Best, .rows = kStepRows, .least = 1, .most = ask.requests});
    // Draft trees of any requests, 1 to 16 rows each. The attention takes a request's rows in runs of kRows, so of 16
    // rows one request may have two.
    for (const uint32_t m : kTreeRows) {
      const uint32_t two = m > kRows ? 1 : 0;
      add({.role = ListRole::Tree, .rows = m, .least = 1, .most = few}, {.runs = few + two, .tree = true});
      if (ask.requests > few && m > few)
        add({.role = ListRole::Tree, .rows = m, .least = few + 1, .most = std::min(ask.requests, m)},
            {.runs = ask.requests + two, .tree = true});
    }
    keep_tree = uint32_t(rows.size());
    add({.role = ListRole::Keep, .rows = kStepRows, .kept = ListRow::kAny, .least = 1, .most = ask.requests},
        {.tree = true});
  }
  if (shared.empty()) return;
  for (const ListRow& r : shared) add(r, {.runs = r.most});
  keep_rows = uint32_t(rows.size());
  add({.role = ListRole::Keep, .rows = kStepRows, .kept = ListRow::kAny, .least = 1, .most = ask.requests});
}

uint32_t Lists::keep_of(uint32_t had, uint32_t kept) const {
  for (uint32_t i = 0; i < rows.size(); ++i)
    if (rows[i].role == ListRole::Keep && rows[i].kept == kept && rows[i].rows == had) return i;
  throw std::logic_error("Inkling 2 Mini: no list keeps " + std::to_string(kept) + " of " + std::to_string(had) + " rows");
}

Lists lists_of(const CopyAsk& ask, uint32_t cards) {
  const Part part{0, cards};
  const bool kv8 = ask.kv == KvForm::Int8;
  return {ask, cards, mqb::blocks::KernelSet::built(deep_attention(part, kv8)), ask.draft_trees && trees_built(part, kv8)};
}

}  // namespace model::inkling2
