// What a request keeps of a step, and what rides in front of a card's next submission.
#include <algorithm>
#include <stdexcept>
#include <string>

#include "mqb/draft_tree/rows.h"
#include "mqb/engine/card/card.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine::card {

void Card::told(std::span<const model::Kept> kept) {
  if (kept.empty()) return;
  keys_.clear();
  share_.keep(kept, keys_);
  const uint64_t step = reqs_[kept.front().request].step;
  size_t before = waiting_.size();   // the lists that waited before this call
  for (const model::ListKey& key : keys_) {
    const model::ListRow& row = table_.at(key.list);
    if (row.role != model::ListRole::Keep) throw std::logic_error("mqb card: a model's keep names Keep lists");
    if (step == held_step_ && std::ranges::contains(held_paths_, key)) continue;   // it waits at the gate, its words written
    const bool whole = key.n == 0;   // named with no request: it covers every run of the step
    // named again: it runs once
    before -= size_t(std::count_if(waiting_.begin(), waiting_.begin() + ptrdiff_t(before),
                                   [&](const Waiting& w) { return w.key == key; }));
    std::erase_if(waiting_, [&](const Waiting& w) { return w.key == key; });
    // a request's shortened keep takes the place of its first, which waited before this call; the lists one keep names
    // for a request (a path's moves, then its ring slots) all run
    const auto old = std::remove_if(waiting_.begin(), waiting_.begin() + ptrdiff_t(before), [&](const Waiting& w) {
      return !whole && !w.whole && w.step == step && w.key.n == key.n && w.key.requests == key.requests;
    });
    const auto end = waiting_.begin() + ptrdiff_t(before);
    before -= size_t(end - old);
    waiting_.erase(old, end);
    waiting_.push_back({key, step, whole});
  }
}

void Card::keep(std::span<const Keep> keeps) {
  std::vector<model::Kept> kept;
  for (const Keep& k : keeps) {
    const Request& q = reqs_.at(k.request);
    if (!q.stepped) throw std::logic_error("mqb card: request " + std::to_string(k.request) + " has no step to keep");
    if (k.rows == 0 || k.rows > q.had || (!k.path.empty() && k.path.size() != k.rows))
      throw std::logic_error("mqb card: request " + std::to_string(k.request) + " keeps 1 to " +
                             std::to_string(q.had) + " rows of its step");
    kept.push_back({q.list, k.request, q.row0, q.had, k.rows, q.base, k.next, k.path});
  }
  told(kept);
  for (const Keep& k : keeps) {
    Request& q = reqs_[k.request];
    q.kept = true;
    q.pos = q.base + k.rows;
    q.pending = k.next;
  }
}

void Card::forget(std::span<const uint32_t> requests) {
  std::vector<model::Kept> dropped;
  for (const uint32_t r : requests) {
    Request& q = reqs_.at(r);
    // A run nothing was kept of, or one whose Keep list has not ridden yet: it would write over what comes next. A run
    // of an earlier step is behind it, also where another request's step in the same list waits: the model has that
    // step's rows in its tables now, and is told of no other.
    const bool waits = q.kept && std::ranges::any_of(waiting_, [&](const Waiting& w) { return w.step == q.step; });
    if (open(r) || waits) dropped.push_back({q.list, r, q.row0, q.had, 0, q.base, q.pending, {}});
    // a list of the request's own goes with it; one for every run of the step the model names again, without this one
    std::erase_if(waiting_, [&](const Waiting& w) {
      return !w.whole && w.step == q.step && w.key.n == 1 && w.key.requests[0] == r;
    });
    q.stepped = q.kept = false;
  }
  told(dropped);
}

void Card::hold_paths(std::vector<ze_command_list_handle_t>& held) {
  held_paths_.clear();
  const auto chain = [](const model::StepRun& r) { return draft_tree::is_chain(r.parent); };
  if (table_.at(began_.key.list).role != model::ListRole::Tree || std::ranges::all_of(began_.runs, chain)) return;
  share_.path_lists(began_.key, began_.runs, held_paths_);
  for (const model::ListKey& key : held_paths_) {
    if (table_.at(key.list).role != model::ListRole::Keep)
      throw std::logic_error("mqb card: a model puts a kept path in order with Keep lists");
    held.push_back(take(key, 0, /*held=*/true).list->handle());
  }
  held_step_ = steps_ + 1;
}

void Card::gate_opens() {
  if (held_paths_.empty()) return;
  // the step has not ended: its lists failed, and the words may still be those of the step before it
  if (began_.on) share_.no_path(began_.key, began_.runs);
  held_paths_.clear();
}

void Card::keeps(Work& work) {
  for (const Waiting& w : waiting_) {
    for (uint32_t r = 0; r < requests(); ++r)
      if (reqs_[r].kept && reqs_[r].step == w.step && !std::ranges::contains(work.also, r)) work.also.push_back(r);
    if (w.whole)
      for (uint32_t r = 0; r < requests(); ++r)
        if (open(r) && reqs_[r].step == w.step)
          throw std::logic_error("mqb card: request " + std::to_string(r) +
                                 "'s run of the last step is kept or dropped before the next submission");
    push(work, take(w.key, 0).list->handle());
  }
  if (!waiting_.empty()) tables_to_card();
  waiting_.clear();
}

void Card::front(Work& work) {
  keeps(work);
  if (!drafts_) return;
  drafts_lists_.clear();
  drafts_also_.clear();
  drafts_->front(seat_.rank, drafts_lists_, drafts_also_);
  for (l0::CmdList* l : drafts_lists_) push(work, l->handle());
  for (const uint32_t r : drafts_also_)
    if (!std::ranges::contains(work.also, r)) work.also.push_back(r);
}

Work Card::settle(uint32_t request) {
  Work work;
  front(work);
  const Request& q = reqs_.at(request);
  if (!share_.settled(request)) {
    model::ListKey key{.list = UINT32_MAX, .n = 1};
    for (uint32_t i = 0; i < table_.size(); ++i)
      if (table_[i].role == model::ListRole::Settle) key.list = i;
    if (key.list == UINT32_MAX)
      throw std::logic_error("mqb card: the model's state is not settled and its table has no Settle list");
    key.requests[0] = uint8_t(request);
    const model::StepRun run{request, q.pos, {}, {}, 0, pages_from(request, 0)};
    key.variant = share_.set_step(key, {&run, 1});
    push(work, take(key, q.pos).list->handle());
    settling_ = key;
  }
  if (!work.lists.empty()) tables_to_card();
  return work;
}

}  // namespace mqb::engine::card
