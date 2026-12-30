#include "mqb/engine/sides/batch_cards.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mqb/mnemosyne/kv_form.h"

namespace mqb::engine {

BatchCards::BatchCards(Conductor& conductor, const Prices& prices, uint32_t max_len, uint32_t vocab,
                       bool deterministic, std::function<uint32_t(uint32_t)> head)
    : c_(conductor), head_(std::move(head)), prices_(prices), max_len_(max_len), deterministic_(deterministic) {
  facts_.rest_ms = prices.rest_ms;
  facts_.requests = c_.requests();
  facts_.vocab = vocab;
  lists();
}

void BatchCards::lists() {
  facts_.lists.clear();
  table_.clear();
  ids_only_.clear();
  const std::span<const model::ListRow> table = c_.card(0).table();
  const auto named = [&](const model::ListRow& t) {
    // a list for more requests than the copy holds: bound to the requests of its deal, or stepping no fewer
    if (t.least > c_.requests() || (t.bound && t.deal.size() > c_.requests())) return false;
    return (t.role == model::ListRole::Step || t.role == model::ListRole::Tree) && (!deterministic_ || t.exact) &&
           c_.card(0).drafts_on(uint32_t(&t - table.data()));
  };
  // The same list in a form that leaves ids alone and keeps no logits: not a list of its own for the rounds, it is
  // the one a step takes where no request reads its rows.
  // A row's bits do not depend on its list where every list a step may take computes the plain step's: the rounds
  // then learn their times from the calls.
  facts_.rows_free = std::ranges::all_of(table, [&](const model::ListRow& t) { return !named(t) || t.exact; });
  const auto twin = [](const model::ListRow& a, const model::ListRow& b) {
    return a.role == b.role && a.rows == b.rows && a.least == b.least && a.most == b.most && a.from == b.from &&
           a.upto == b.upto && a.bound == b.bound && a.run == b.run && std::ranges::equal(a.deal, b.deal);
  };
  for (uint32_t i = 0; i < table.size(); ++i) {
    const model::ListRow& t = table[i];
    if (!named(t)) continue;
    if (!t.logits && std::ranges::any_of(table, [&](const model::ListRow& o) { return o.logits && named(o) && twin(o, t); }))
      continue;
    uint32_t ids_only = i;
    for (uint32_t j = 0; t.logits && j < table.size(); ++j)
      if (!table[j].logits && named(table[j]) && twin(t, table[j])) ids_only = j;
    berghain::ListFacts f;
    f.rows = t.rows;
    f.trees = t.role == model::ListRole::Tree;
    f.least = t.most == 0 ? 1 : t.least;   // a request's own list
    f.most = t.most == 0 ? 1 : t.most;
    f.one_request = t.most == 0 && !t.paged;   // the request's rows lie in order
    f.deal.assign(t.deal.begin(), t.deal.end());
    f.run = t.run;
    f.whole = t.whole;
    f.padded = !t.deal.empty();            // a run takes its whole share of the deal
    f.from = t.from;
    f.until = t.upto == 0 ? UINT32_MAX : t.upto;
    if (prices_.ms) f.ms = prices_.ms(t);
    facts_.lists.push_back(std::move(f));
    table_.push_back(i);
    ids_only_.push_back(ids_only);
  }
}

uint32_t BatchCards::room(berghain::Request r) const {
  // the pages it holds, which nobody else can take before its step; behind them, for one that holds no page for its
  // next row, the free ones
  const uint32_t at = c_.pos(r);
  const uint64_t held = uint64_t(c_.pool().held(r)) * mnemosyne::kKvPage;
  const uint64_t most = std::min<uint64_t>(max_len_, held > at ? held : c_.pool().room(r));
  return most > at ? uint32_t(most - at) : 0;
}

std::span<const uint32_t> BatchCards::verify(uint32_t list, std::span<const berghain::Run> runs,
                                             std::span<const berghain::Request> rows_of) {
  if (list >= table_.size()) throw std::logic_error("mqb: the copy has no list " + std::to_string(list));
  runs_.clear();
  for (const berghain::Run& r : runs) runs_.push_back({r.request, r.ids, r.parent});
  best_ = {};
  // where no request reads its rows, the form that leaves ids alone
  const uint32_t row = rows_of.empty() ? ids_only_[list] : table_[list];
  const std::span<const uint32_t> ids = c_.step(row, runs_, !rows_of.empty());
  if (!rows_of.empty()) best_ = c_.best();
  // the runs' own rows: a run that takes a whole share of its list has further ones behind them
  ids_.clear();
  at_.clear();
  const bool bound = c_.card(0).table()[row].bound;   // its ids lie a block a run, else row after row
  uint32_t block = 0;
  for (size_t i = 0; i < runs.size(); ++i) {
    const uint32_t row0 = c_.card(0).row0(runs[i].request), n = uint32_t(runs[i].ids.size());
    const uint32_t from = bound ? block : row0;
    for (uint32_t k = 0; k < n; ++k) {
      ids_.push_back(ids[from + k]);
      at_.push_back(row0 + k);
    }
    block += facts_.lists[list].deal.empty() ? n : facts_.lists[list].deal[i];
  }
  return ids_;
}

berghain::Row BatchCards::row(uint32_t index) {
  if (index >= at_.size() || at_[index] >= best_.rows)
    throw std::logic_error("mqb: the last step read no best ids of row " + std::to_string(index));
  const size_t at = size_t(at_[index]) * best_.width;
  return {{best_.ids + at, best_.width}, {best_.values + at, best_.values ? best_.width : 0}};
}

void BatchCards::commit(std::span<const berghain::Keep> keeps) {
  keeps_.clear();
  paths_.resize(keeps.size());
  // a request keeps its pending id's row, the first of its run, and `rows` rows behind it
  for (size_t i = 0; i < keeps.size(); ++i) {
    const berghain::Keep& k = keeps[i];
    paths_[i].clear();
    if (!k.path.empty()) {
      paths_[i].push_back(0);
      paths_[i].insert(paths_[i].end(), k.path.begin(), k.path.end());
    }
    keeps_.push_back({k.request, k.rows + 1, k.next, paths_[i]});
  }
  c_.keep(keeps_);
}

}  // namespace mqb::engine
