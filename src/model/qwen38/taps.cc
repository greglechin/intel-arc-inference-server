#include "model/qwen38/taps.h"

#include <algorithm>
#include <cstring>

#include "model/qwen38/card.h"
#include "model/qwen38/record.h"

namespace model::q38 {

using mqb::blocks::Control;
using model::q38::DecodeScratchDims;

// --- the drafting head ------------------------------------------------------------------------------------------------

DraftHead::DraftHead(Card& card) : card_(card) {
  for (uint32_t n = 1; n <= std::min(card.share().shape.requests, DecodeScratchDims::kM); ++n) rows_.push_back(n);
}

uint32_t DraftHead::depth() const { return model::q38::MtpDims::kMaxK; }

std::vector<ListWords> DraftHead::words(const mqb::speculation::StepList& list) {
  const Share& s = card_.share();
  if (list.rows == 1) {
    const RequestAt& q = s.requests.at(list.requests[0]);
    return {{&q.card->draft, &q.words->draft, sizeof(Control)}};
  }
  return {{s.draft_words(s.words), s.draft_words(s.words_host), sizeof(DraftWords)}};
}

std::shared_ptr<void> DraftHead::record(const mqb::speculation::StepList& list, l0::CmdList& into) {
  record_draft(card_, list, into);
  return nullptr;
}

// The head reads the hidden row before the id's, so it stands one position behind it.
void DraftHead::set(const mqb::speculation::StepList& list, std::span<const Row> table) {
  const Share& s = card_.share();
  if (list.rows == 1) {
    Control& c = s.requests.at(table[0].request).words->draft;
    c.pos = table[0].pos - 1;
    c.n_active = 1;
    c.cur_token[0] = table[0].id;
    return;
  }
  DraftWords& w = *s.draft_words(s.words_host);
  w.step.n_active = list.rows;
  for (uint32_t m = 0; m < list.rows; ++m) {
    w.step.cur_token[m] = table[m].id;
    w.rows.row[m] = {.pos = table[m].pos - 1,
                     .kv_base = table[m].request * s.shape.table_pages() * mqb::mnemosyne::kKvPage,
                     .slot = table[m].request};
  }
}

mqb::engine::Candidates DraftHead::found(const mqb::speculation::StepList& list) {
  const Share& s = card_.share();
  Control& c = list.rows == 1 ? s.requests.at(list.requests[0]).words->draft : s.draft_words(s.words_host)->step;
  return {.rows = list.rows, .ids = c.out_token, .values = s.shape.cards > 1 ? c.out_value : nullptr};
}

const float* DraftHead::stat(const mqb::speculation::StepList& list) const {
  const Share& s = card_.share();
  for (uint32_t m = 0; m < list.rows; ++m) {
    const Control& c =
        list.rows == 1 ? s.requests.at(list.requests[0]).words->draft : s.draft_words(s.words_host)->odds[m];
    std::memcpy(stat_[m].data(), c.draft_stat, sizeof(stat_[m]));
  }
  return stat_[0].data();
}

const void* DraftHead::logits(const mqb::speculation::StepList& list, uint32_t row) const {
  const Share& s = card_.share();
  return list.rows == 1 ? s.head->logits.as<float>() + size_t(list.step) * Qwen35::kVocab
                        : s.scratch.logits.as<float>() + size_t(row) * s.head_rows();
}

// --- the rows a block drafter reads -----------------------------------------------------------------------------------

Taps::Taps(Card& card) : card_(card) {
  if (card.share().shape.step_head) head_ = std::make_unique<DraftHead>(card);
}

mqb::speculation::TapRows Taps::rows() const {
  return card_.share().shape.tap_rows();
}

const void* Taps::step_taps(const ListKey& list) const {
  const Share& s = card_.share();
  switch (card_.form(list).form) {
    case Form::Own:
    case Form::OwnTree:
    case Form::Rows:
    case Form::RowsTree: return s.taps.at();
    default: return nullptr;
  }
}

uint32_t Taps::most_step_rows() const { return card_.step_rows(); }

mqb::speculation::Embedding Taps::embedding() const {
  mqb::speculation::Embedding e;
  e.table = {.data = card_.share().weights.embed.ptr(), .K = card_.share().shape.whole->hidden, .N = Qwen35::kVocab};
  return e;
}

mqb::speculation::Head Taps::head() const {
  const Share& s = card_.share();
  const mqb::loader::Slot& w = s.weights.head;
  mqb::speculation::Head h;
  h.exact = {.data = w.ptr(), .scales = w.scales(), .K = w.K, .N = w.N, .bits = 8};
  if (const mqb::loader::Slot& c = s.weights.coarse)
    h.coarse = {.data = c.ptr(), .K = c.K, .N = c.N, .bits = 2, .layout = 3, .group = 64};
  h.first = s.head_first();
  h.rows = s.head_rows();
  h.vocab = Qwen35::kVocab;
  h.vocab_used = s.shape.whole->vocab_used;
  return h;
}

const CardSeat::Landing* Taps::landing(uint32_t rows) const { return card_.landing(rows); }
uint32_t Taps::max_len() const { return card_.share().shape.max_len; }
uint32_t Taps::requests() const { return card_.share().shape.requests; }

}  // namespace model::q38
