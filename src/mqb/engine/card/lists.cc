// The lists a card records: which, when, and how a list is named for the requests that step in it.
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/round_parts.h"
#include "mqb/engine/card/card.h"
#include "mqb/mnemosyne/mqb_copier_l0.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine::card {

Card::Card(l0::Context& ctx, model::FamilyCard& share, const model::CardSeat& seat, const model::CopyAsk& ask)
    : ctx_(ctx),
      share_(share),
      seat_(seat),
      ask_(ask),
      pages_(share.page_table()),
      now_(l0::CmdList::immediate(ctx)),
      reqs_(ask.requests),
      media_(ask.requests) {
  const std::span<const model::ListRow> rows = share.lists();
  table_.assign(rows.begin(), rows.end());
  if (ask.requests == 0 || ask.requests > model::kMostRequests)
    throw std::logic_error("mqb card: a copy holds 1 to " + std::to_string(model::kMostRequests) + " requests");
}

void Card::record_start() {
  for (uint32_t i = 0; i < table_.size(); ++i) {
    const model::ListRow& row = table_[i];
    if (!row.at_start || row.bound || (ask_.deterministic && !row.exact)) continue;
    if (row.most != 0) {
      take(model::ListKey{.list = i}, 0);
      continue;
    }
    for (uint32_t q = 0; q < requests(); ++q) {
      model::ListKey key{.list = i, .n = 1};
      key.requests[0] = uint8_t(q);
      take(key, 0);
    }
  }
}

void Card::retap() {
  if (began_.on) throw std::logic_error("mqb card: lists are recorded again between two steps");
  lists_.clear();
}

void Card::profile(bool on) {
  retap();
  profile_ = on;
}

std::vector<Card::Ran> Card::ran() {
  std::vector<Ran> out;
  for (auto& r : lists_)
    if (r->launches && std::exchange(r->ran, false)) out.push_back({r->key, r->launches.get()});
  return out;
}

uint32_t Card::find(model::ListRole role, uint32_t rows, uint32_t kept) const {
  for (uint32_t i = 0; i < table_.size(); ++i)
    if (table_[i].role == role && table_[i].rows == rows && (role != model::ListRole::Keep || table_[i].kept == kept))
      return i;
  throw std::logic_error("mqb card: the model's table has no list of that role for " + std::to_string(rows) + " rows");
}

model::ListKey Card::key_of(uint32_t list, std::span<const Run> runs) const {
  const model::ListRow& row = table_.at(list);
  model::ListKey key{.list = list};
  if (row.most == 0) {   // a request's own
    key.n = 1;
    key.requests[0] = uint8_t(runs[0].request);
    return key;
  }
  if (!row.bound) return key;
  // as many requests as the deal has places: the ones that step, then the lowest others, in rising order
  const size_t places = row.deal.empty() ? runs.size() : row.deal.size();
  if (runs.size() > places || places > requests())
    throw std::logic_error("mqb card: a list bound to " + std::to_string(places) + " requests takes no more runs");
  std::array<bool, model::kMostRequests> in{};
  for (const Run& r : runs) in.at(r.request) = true;
  size_t have = runs.size();
  for (uint32_t q = 0; q < requests() && have < places; ++q)
    if (!in[q]) in[q] = true, ++have;
  for (uint32_t q = 0; q < requests(); ++q)
    if (in[q]) key.requests[key.n++] = uint8_t(q);
  return key;
}

bool Card::drafts_on(uint32_t list) const {
  if (!drafts_ || !drafts_->reads_taps() || !share_.taps().here()) return true;
  const model::ListRow& row = table_.at(list);
  std::vector<Run> runs(row.most == 0 ? 1 : row.deal.empty() ? row.least : row.deal.size());
  for (uint32_t q = 0; q < runs.size(); ++q) runs[q].request = q;
  return share_.taps().step_taps(key_of(list, runs)) != nullptr;
}

uint32_t Card::place(const model::ListKey& key, uint32_t request) const {
  for (uint32_t i = 0; i < key.n; ++i)
    if (key.requests[i] == request) return i;
  throw std::logic_error("mqb card: request " + std::to_string(request) + " has no place in the list");
}

Card::Recorded& Card::take(const model::ListKey& key, uint32_t reach, bool held) {
  for (auto& r : lists_)
    if (r->key == key && r->held == held) {
      if (reach > r->reach) record(*r, reach);
      r->used = ++clock_;
      if (r->launches) r->launches->reset();
      r->ran = true;
      return *r;
    }
  const model::ListRow& row = table_.at(key.list);
  if (row.bound && row.kept_sets != 0) {   // the least used recording of that row makes room
    const auto same = [&](const auto& r) { return r->key.list == key.list; };
    if (uint32_t(std::ranges::count_if(lists_, same)) >= row.kept_sets) {
      auto least = lists_.end();
      for (auto it = lists_.begin(); it != lists_.end(); ++it)
        if (same(*it) && (least == lists_.end() || (*it)->used < (*least)->used)) least = it;
      lists_.erase(least);
    }
  }
  auto made = std::make_unique<Recorded>();
  made->key = key;
  made->held = held;
  record(*made, reach);
  made->used = ++clock_;
  made->ran = true;
  lists_.push_back(std::move(made));
  return *lists_.back();
}

void Card::record(Recorded& r, uint32_t reach) {
  const model::ListRow& row = table_.at(r.key.list);
  common::round_count(common::RoundCount::Lists);
  const std::vector<model::ListWords> words = share_.words(r.key);
  l0::CmdList list = row.grouped ? l0::CmdList::regular_grouped(ctx_) : l0::CmdList::regular(ctx_);
  auto launches = profile_ ? std::make_unique<l0::Launches>(ctx_) : nullptr;
  list.profile(launches.get());
  // the words in at the head, the model's launches, the words out as the last commands: one list
  for (const model::ListWords& w : words) list.copy(w.card, w.host, w.bytes);
  const uint32_t holds = share_.record(r.key, reach, list);
  list.layer(l0::Launches::kNone);
  // a list that keeps rows: the drafters' launches behind the model's
  if (drafts_ && (row.role == model::ListRole::Keep || row.kept != 0)) drafts_->record_keep(seat_.rank, r.key, list);
  for (const model::ListWords& w : words) list.copy(w.host, w.card, w.bytes);
  list.close();
  if (holds < reach)
    throw std::logic_error("mqb card: a list recorded for position " + std::to_string(reach) + " holds to " +
                           std::to_string(holds));
  r.list.emplace(std::move(list));
  r.launches = std::move(launches);
  r.reach = holds;
}

void Card::push(Work& work, ze_command_list_handle_t list) const {
  if (work.lists.size() == work.lists.capacity())
    throw std::logic_error("mqb card: a submission holds " + std::to_string(Work::kMost) + " lists");
  work.lists.push_back(list);
}

std::unique_ptr<mnemosyne::CopyList> Card::copy_list(mnemosyne::MQBCopier::Kind kind) {
  // strided rows of a K/V buffer past the driver's reach go through a small allocation, on the rows' list
  const bool far = kind == mnemosyne::MQBCopier::Kind::Rows && share_.memory().kv > mnemosyne::kCopyRowsReach;
  if (far && !slices_) slices_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, kSliceBytes);
  return std::make_unique<mnemosyne::L0CopyList>(ctx_, kind, far ? slices_->as<uint8_t>() : nullptr, kSliceBytes);
}

}  // namespace mqb::engine::card
