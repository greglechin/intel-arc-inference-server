#include "model/qwen4/taps.h"

#include <algorithm>
#include <cstring>

#include "model/qwen4/record.h"

namespace model::qwen4 {
using mqb::blocks::Control;

// --- the model's own drafting layer -------------------------------------------------------------------------------

DraftHead::DraftHead(Card& card) : card_(card) {
  // several requests on the 16-row stage, as the verify over them
  const bool stage = std::ranges::contains(card.model().lists.stages, kWideRows);
  for (uint32_t n = 1; n <= (stage ? card.desc().seqs : 1u); ++n)
    if (draft_rows(n) != (rows_.empty() ? 0 : rows_.back())) rows_.push_back(draft_rows(n));
}

const Words& DraftHead::words_of(uint32_t request) const {
  const Card::Request& q = card_.request(request);
  return q.head_control ? *q.head_control : *q.draft_control;
}

std::vector<ListWords> DraftHead::words(const mqb::speculation::StepList& list) {
  std::vector<ListWords> w;
  for (const mqb::speculation::Request r : list.requests) w.push_back(words_of(r).range());
  if (list.rows > 1 && card_.has_head()) w.push_back(card_.stage_control(kWideRows).range());
  return w;
}

// (the kernels are the card's, which outlives every list)
std::shared_ptr<void> DraftHead::record(const mqb::speculation::StepList& list, l0::CmdList& into) {
  record_draft(card_, list, into);
  return nullptr;
}

void DraftHead::set(const mqb::speculation::StepList& list, std::span<const Row> table) {
  for (const Row& row : table) {
    Control& c = *words_of(row.request).host;
    c.cur_token[0] = row.id;
    c.n_active = 1;
    // the layer reads the hidden row before the id's: one position behind it
    c.pos = row.pos - 1;
  }
  if (list.rows == 1 || !card_.has_head()) return;
  // what runs once over several requests' rows reads their number and each row's id in the stage's words
  Control& all = *card_.stage_control(kWideRows).host;
  all.n_active = uint32_t(table.size());
  uint32_t* const ids = list.rows > kDfRows ? all.wide_cur : all.cur_token;
  std::fill_n(ids, list.rows, 0u);
  for (uint32_t i = 0; i < table.size(); ++i) ids[i] = table[i].id;
}

mqb::engine::Candidates DraftHead::found(const mqb::speculation::StepList& list) {
  for (uint32_t i = 0; i < list.requests.size(); ++i) {
    const Control& c = *words_of(list.requests[i]).host;
    ids_[i] = c.out_token[0];
    values_[i] = c.out_value[0];
  }
  mqb::engine::Candidates a;
  a.rows = uint32_t(list.requests.size());
  a.ids = ids_.data();
  if (card_.cards() > 1) a.values = values_.data();
  return a;
}

const float* DraftHead::stat(const mqb::speculation::StepList& list) const {
  for (uint32_t i = 0; i < list.requests.size(); ++i)
    std::memcpy(stat_[i].data(), words_of(list.requests[i]).host->draft_stat, sizeof(stat_[i]));
  return stat_[0].data();
}

const void* DraftHead::logits(const mqb::speculation::StepList& list, uint32_t row) const {
  const size_t vocab = card_.desc().vocab;   // the card's share
  if (list.rows > 1) return card_.stage(kWideRows).logits.as<float>() + row * vocab;
  const Card::Request& q = card_.request(list.requests[row]);
  return (q.head ? q.head->logits : q.buffers.logits).as<float>() + list.step * vocab;   // a row a step
}

// --- the rows a block drafter reads -------------------------------------------------------------------------------

Tapped::Tapped(Card& card) : card_(card) {
  if (card.model().head) head_ = std::make_unique<DraftHead>(card);
}

mqb::speculation::TapRows Tapped::rows() const {
  return card_.model().tapped();
}

const void* Tapped::step_taps(const ListKey& list) const {
  const Form form = card_.model().lists.form(list).form;
  const bool taps = form == Form::Rows || form == Form::Wide || form == Form::Shared;
  return taps ? card_.step_taps().at() : nullptr;
}

mqb::speculation::Embedding Tapped::embedding() const {
  mqb::speculation::Embedding e;
  e.table.data = card_.copy().loaded.parts[0].embed.ptr();
  e.table.K = card_.one().hidden;
  e.table.N = card_.one().vocab;
  e.host = true;   // in host memory, which every card reads
  return e;
}

mqb::speculation::Head Tapped::head() const {
  const mqb::loader::Slot& w = card_.part().lm_head;
  mqb::speculation::Head h;
  h.exact = {.data = w.ptr(), .scales = w.scales(), .K = w.K, .N = w.N, .bits = 8};
  h.rows = card_.desc().vocab;
  h.first = card_.rank() * h.rows;
  h.vocab = card_.one().vocab;
  h.vocab_used = card_.one().vocab_used;
  return h;
}

const CardSeat::Landing* Tapped::landing(uint32_t rows) const {
  const Crossings& c = card_.crossings();
  if (c.widths.empty() || rows > c.widths.back()) return nullptr;
  return &card_.landing(2 * c.at(rows));
}

// The drafts' n-gram rows are read from the drive while the step that verifies them is set up. Not beside a head that
// drafts on several cards: reads from the drive beside its crossings had a card read a chunk's flag before the chunk.
void Tapped::drafted(mqb::speculation::Request request, uint32_t pos, std::span<const uint32_t> ids) {
  Copy& copy = card_.copy();
  if (card_.rank() != 0 || copy.rows.empty() || ids.empty() || (card_.model().head && card_.cards() > 1)) return;
  std::vector<uint32_t> next{card_.request(request).control->cur_token[0]};
  next.insert(next.end(), ids.begin(), ids.end());
  const uint32_t n = std::min(uint32_t(ids.size()), card_.model().request_rows() - 1);
  copy.rows[request].stage->ahead(pos, next.data(), 1, n);
}

}  // namespace model::qwen4
