#include "model/mistral5/taps.h"

#include <algorithm>
#include <cstring>

namespace model::mistral5 {

static size_t best_at() { return (sizeof(DraftWords) + 63) / 64 * 64; }
static size_t hidden_at(const Dims& s) { return best_at() + size_t(s.requests) * 16; }

size_t DraftHead::bytes(const Dims& s) {
  return hidden_at(s) + (s.draft_here() ? size_t(s.requests) * s.d.hidden * kBf16 : 0);
}

DraftHead::DraftHead(Card& card)
    : card_(card), memory_(card.share().ctx, l0::MemKind::Device, bytes(card.share().s)),
      words_(card.share().ctx, memory_.ptr(), sizeof(DraftWords)),
      best_(card.share().ctx, memory_.as<std::byte>() + best_at(), size_t(card.share().s.requests) * 16) {
  for (uint32_t n = 1; n <= card.share().s.requests; ++n) rows_.push_back(n);
}

uint32_t DraftHead::depth() const { return card_.share().s.d.draft_depth; }
bool DraftHead::layer_here() const { return card_.share().s.draft_here(); }

std::vector<ListWords> DraftHead::words(const mqb::speculation::StepList& list) {
  return {words_.range(), {best_.card, best_.host.ptr(), size_t(list.rows) * 16}};
}

// (the kernels are the card's, which outlives every list)
std::shared_ptr<void> DraftHead::record(const mqb::speculation::StepList& list, l0::CmdList& into) {
  Share& c = card_.share();
  const DraftRoom room{.words = words_.card, .best = best_.card,
                       .hidden = c.s.draft_here() ? memory_.as<std::byte>() + hidden_at(c.s) : nullptr};
  record_draft(c, room, list.rows, list.step, card_.event(0), into);
  return nullptr;
}

// A row reads the hidden row in front of its id, and its K and V are that position's: one behind the id's.
void DraftHead::set(const mqb::speculation::StepList& list, std::span<const Row> table) {
  DraftWords w;
  const uint32_t pages = card_.share().s.table_pages();
  for (uint32_t i = 0; i < list.rows; ++i) {
    const Row& r = table[i];
    mqb::blocks::chain_words(w.row, i, 1, r.request, r.pos - 1, r.request * pages);
    w.id[i] = r.id;
    w.hidden[i] = r.request;
    w.groups[i] = {i, 1};
    w.held[i] = {i, r.request};
  }
  *words_.host.as<DraftWords>() = w;
}

mqb::engine::Candidates DraftHead::found(const mqb::speculation::StepList& list) {
  auto* const ids = best_.host.as<uint32_t>();
  return {.rows = list.rows, .ids = ids, .values = card_.share().s.at.cards > 1 ? ids + list.rows : nullptr};
}

const float* DraftHead::stat(const mqb::speculation::StepList& list) const { return best_.host.as<float>() + 2 * size_t(list.rows); }

const void* DraftHead::logits(const mqb::speculation::StepList&, uint32_t row) const {
  const Share& c = card_.share();
  return at(c.step.logits, size_t(row) * c.s.vocab() * kF32);
}

Tapped::Tapped(Card& card) : card_(card) {
  if (card.share().s.draft) head_ = std::make_unique<DraftHead>(card);
}

mqb::speculation::Embedding embedding_of(const Mistral5Desc& d, const void* embed) {
  return {.table = {.data = embed, .K = d.hidden, .N = d.vocab}, .host = true};
}
mqb::speculation::Head head_of(const Dims& s, const void* head, const void* scales) {
  return {.exact = {.data = head, .scales = scales, .K = s.d.hidden, .N = s.vocab(), .bits = 8},
          .first = s.at.rank * s.vocab(), .rows = s.vocab(), .vocab = s.d.vocab, .vocab_used = s.d.vocab};
}
mqb::speculation::Embedding Tapped::embedding() const { return embedding_of(card_.share().s.d, card_.share().embed); }
mqb::speculation::Head Tapped::head() const {
  const Share& c = card_.share();
  return head_of(c.s, c.w.head.ptr(), c.w.head.scales());
}

}  // namespace model::mistral5
