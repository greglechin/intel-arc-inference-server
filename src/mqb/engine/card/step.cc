// A step's host half on one card: before its lists are submitted, right behind the submit, and once they have ended.
#include <algorithm>
#include <stdexcept>
#include <string>

#include "mqb/engine/card/card.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine::card {

Work Card::begin(const Step& step) {
  if (began_.on) throw std::logic_error("mqb card: a step begins before the last one ended");
  const model::ListRow& row = table_.at(step.list);
  const uint32_t n = uint32_t(step.runs.size());
  if (row.role != model::ListRole::Step && row.role != model::ListRole::Tree)
    throw std::logic_error("mqb card: a step takes a Step or a Tree list");
  if (ask_.deterministic && !row.exact)
    throw std::logic_error("mqb card: this list's rows are not the plain step's bits, and the copy is deterministic");
  if (n == 0 || (row.most == 0 ? n != 1 : n < row.least || n > row.most))
    throw std::logic_error("mqb card: the list takes " + std::to_string(row.least) + " to " +
                           std::to_string(row.most) + " requests, the step has " + std::to_string(n));
  model::ListKey key = key_of(step.list, step.runs);
  // a drafter that follows kept rows from the model's taps: only lists whose taps the model gives, on a card it
  // taps on (a model may tap on one card of its copy only)
  if (drafts_ && drafts_->reads_taps() && share_.taps().here() && share_.taps().step_taps(key) == nullptr)
    throw std::logic_error("mqb card: the model gives no taps of this list's rows, and a loaded drafter reads them");

  std::vector<model::StepRun> runs;
  std::vector<uint32_t> shares;
  uint32_t at = 0, rows = 0, reach = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const Run& r = step.runs[i];
    const Request& q = reqs_.at(r.request);
    for (uint32_t j = 0; j < i; ++j)
      if (step.runs[j].request == r.request)
        throw std::logic_error("mqb card: request " + std::to_string(r.request) + " has two runs in one step");
    if (open(r.request))
      throw std::logic_error("mqb card: request " + std::to_string(r.request) +
                             "'s last step was neither kept nor dropped");
    // a run's rows lie at its place of the deal, or behind the run before it
    const uint32_t p = row.bound ? place(key, r.request) : i;
    if (!row.deal.empty() && p >= row.deal.size())
      throw std::logic_error("mqb card: the list's deal has no place " + std::to_string(p));
    const uint32_t share = row.deal.empty() ? uint32_t(r.ids.size()) : row.deal[p];
    if (r.ids.empty() || r.ids.size() > share || (row.run != 0 && r.ids.size() > row.run))
      throw std::logic_error("mqb card: a run of " + std::to_string(r.ids.size()) + " rows in a share of " +
                             std::to_string(share));
    if ((row.role == model::ListRole::Tree) != !r.parent.empty() ||
        (!r.parent.empty() && r.parent.size() != r.ids.size()))
      throw std::logic_error("mqb card: a Tree list takes every run's parents, a Step list none");
    uint32_t row0 = at;
    if (!row.deal.empty()) {
      row0 = 0;
      for (uint32_t d = 0; d < p; ++d) row0 += row.deal[d];
    }
    at = row0 + share;
    rows = std::max(rows, at);
    if (at > row.rows) throw std::logic_error("mqb card: the step's rows pass the list's " + std::to_string(row.rows));
    if (uint64_t(q.pos) + share > ask_.max_len)
      throw std::runtime_error("mqb card: request " + std::to_string(r.request) + " at " + std::to_string(q.pos) +
                               " has no room for " + std::to_string(share) + " rows in " +
                               std::to_string(ask_.max_len));
    reach = std::max(reach, q.pos + share);
    runs.push_back({r.request, q.pos, r.ids, r.parent, row0, {}});
    shares.push_back(share);
  }
  // every run's pages before anything is written: a step that cannot have them all changes nothing
  if (pool_) {
    const uint32_t behind = share_.kv_behind();
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t pos = runs[i].pos;
      pool_->need(runs[i].request, pos + shares[i], pos - std::min(pos, behind), pos, "a step", "its rows' K/V");
    }
    for (model::StepRun& r : runs) r.pages = pool_->pages_of(r.request);
  }
  key.variant = share_.set_step(key, runs);
  Recorded& list = take(key, reach);
  tables_to_card();

  Work work;
  front(work);
  push(work, list.list->handle());
  best_.reset();
  if (step.best) {   // the rows' best ids ride behind the step
    model::ListKey best = key;
    best.list = find(model::ListRole::Best, row.rows);
    best.variant = 0;
    push(work, take(best, reach).list->handle());
    best_ = best;
    best_based_ = false;
  }
  if (drafts_) {
    drafts_lists_.clear();
    drafts_->behind(seat_.rank, key, rows, drafts_lists_);
    for (l0::CmdList* l : drafts_lists_) work.behind.push_back(l->handle());
  }
  if (pool_)
    for (uint32_t i = 0; i < n; ++i) pool_->wrote(runs[i].request, runs[i].pos + shares[i]);

  began_.on = true;
  began_.key = key;
  began_.runs = std::move(runs);
  began_.found.clear();
  if (row.bound) {
    for (const model::StepRun& r : began_.runs) began_.found.push_back(share_.step_rows(key, place(key, r.request)));
  } else {
    model::StepRows f = share_.step_rows(key, 0);
    for (;;) {
      began_.found.push_back(f);
      if (!f.more) break;
      f = *f.more;
    }
  }
  // the blocks as one chain for the join of the cards' ids
  began_.chain.assign(began_.found.size(), {});
  for (size_t i = 0; i < began_.found.size(); ++i) {
    const model::StepRows& f = began_.found[i];
    Candidates& c = began_.chain[i];
    c.rows = f.rows;
    c.ids = f.ids;
    c.values = f.values;
    c.width = f.width;
    c.real = f.real;
    c.takes = f.takes;
    c.more = i + 1 < began_.found.size() ? &began_.chain[i + 1] : nullptr;
  }
  return work;
}

void Card::submitted() {
  if (began_.on) share_.fed(began_.key, began_.runs);
}

Candidates Card::found() const { return began_.on && !began_.chain.empty() ? began_.chain.front() : Candidates{}; }

Candidates Card::best() {
  if (!best_) return {};
  const model::StepRows f = share_.step_rows(*best_, 0);
  if (!best_based_ && f.first != 0)   // once a step: the card's own columns become the copy's
    for (size_t i = 0; i < size_t(f.rows) * f.width; ++i)
      if (f.ids[i] < f.real) f.ids[i] += f.first;
  best_based_ = true;
  Candidates c;
  c.rows = f.rows;
  c.ids = f.ids;
  c.values = f.values;
  c.width = f.width;
  c.real = f.real == UINT32_MAX ? UINT32_MAX : f.real + f.first;
  c.takes = f.takes;
  return c;
}

model::ListKey Card::head_key(uint32_t request) const {
  model::ListKey key{.list = UINT32_MAX};
  for (uint32_t i = 0; i < table_.size() && key.list == UINT32_MAX; ++i) {
    const model::ListRow& row = table_[i];
    if (row.role != model::ListRole::Step || row.rows != 1 || (ask_.deterministic && !row.exact)) continue;
    if (row.most != 0 && row.least > 1) continue;
    key.list = i;
    if (row.most == 0 || row.bound) {
      key.n = 1;
      key.requests[0] = uint8_t(request);
    }
  }
  if (key.list == UINT32_MAX) throw std::logic_error("mqb card: the model's table has no list of one row");
  return key;
}

void Card::read_head(uint32_t request, float* host, size_t width, bool held) {
  const model::StepRows f = share_.step_rows(head_key(request), 0);
  if (!f.logits) throw std::logic_error("mqb card: the list of one row keeps no logits");
  if (f.values == nullptr && seat_.rank != 0) return;   // the head whole on every card: card 0 writes the row
  const size_t cols = f.logits_row / sizeof(float);
  if (f.logits_first + cols > width) throw std::logic_error("mqb card: a logits row is wider than the copy's");
  // the head's launch has ended (its id was joined). The copy engine is busy with the states the prompt's call kept (75 MB
  // a point, 6 ms on the link), and the prompt's first id would wait behind them: the row is read on the compute engine,
  // but where a submission held for other requests waits at the gate there
  std::optional<l0::CmdList>& list = held ? beside_ : head_row_;
  if (!list) list.emplace(held ? l0::CmdList::immediate_copy(ctx_) : l0::CmdList::immediate_async(ctx_));
  list->copy(host + f.logits_first, f.logits, f.logits_row);
  list->host_synchronize();
  share_.shape_logits({host + f.logits_first, cols});
}

Candidates Card::head(uint32_t request) {
  const model::StepRows f = share_.step_rows(head_key(request), 0);
  Candidates c;
  c.rows = 1;
  c.ids = f.ids;
  c.values = f.values;
  c.width = f.width;
  c.real = f.real;
  c.takes = f.takes;
  return c;
}

std::pair<const model::StepRows*, uint32_t> Card::locate(uint32_t row) const {
  if (table_.at(began_.key.list).bound) {   // a block a run, at the run's rows
    for (size_t i = 0; i < began_.runs.size(); ++i)
      if (row >= began_.runs[i].row0 && row - began_.runs[i].row0 < began_.found[i].rows)
        return {&began_.found[i], row - began_.runs[i].row0};
  } else {
    uint32_t base = 0;
    for (const model::StepRows& f : began_.found) {
      if (row - base < f.rows) return {&f, row - base};
      base += f.rows;
    }
  }
  throw std::logic_error("mqb card: the last step's list has no row " + std::to_string(row));
}

void Card::end(bool ended) {
  if (settling_) {   // before anything else asks the model about that request
    share_.stepped(*settling_, ended);
    settling_.reset();
  }
  if (!began_.on) return;
  began_.on = false;
  share_.stepped(began_.key, ended);
  if (!ended) return;   // the conductor names the requests that lost their state (forget)
  if (!held_paths_.empty()) share_.no_path(began_.key, began_.runs);   // until keep() says which rows move
  ++steps_;
  for (const model::StepRun& r : began_.runs) {
    Request& q = reqs_[r.request];
    q.stepped = true;
    q.kept = false;
    q.step = steps_;
    q.list = began_.key;
    q.row0 = r.row0;
    q.had = uint32_t(r.ids.size());
    q.base = q.pos;
    q.ids.resize(q.had);
    for (uint32_t k = 0; k < q.had; ++k) {
      const auto [rows, at] = locate(r.row0 + k);
      q.ids[k] = rows->ids[size_t(at) * rows->width];
    }
  }
}

void Card::read_rows(uint32_t row0, uint32_t n, float* host, size_t width) {
  // the step has ended, and a submission held behind it may wait at the gate on the compute engine: the rows are
  // read on the copy engine, which that does not hold up
  if (!beside_) beside_.emplace(l0::CmdList::immediate_copy(ctx_));
  std::vector<std::span<float>> read;
  for (uint32_t i = 0; i < n; ++i) {
    const auto [rows, at] = locate(row0 + i);
    if (!rows->logits) throw std::logic_error("mqb card: the last step's list keeps no logits");
    const bool whole = rows->values == nullptr;   // the head whole on every card: card 0 writes the row
    if (whole && seat_.rank != 0) continue;
    const size_t cols = rows->logits_row / sizeof(float);
    const size_t first = rows->logits_first;
    if (first + cols > width) throw std::logic_error("mqb card: a logits row is wider than the copy's");
    float* const to = host + size_t(i) * width + first;
    beside_->copy(to, static_cast<const uint8_t*>(rows->logits) + size_t(at) * rows->logits_row, rows->logits_row);
    read.push_back({to, cols});
  }
  beside_->host_synchronize();
  for (const std::span<float> row : read) share_.shape_logits(row);
}

}  // namespace mqb::engine::card
