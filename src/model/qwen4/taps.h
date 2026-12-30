#pragma once
// What a drafter reads of Qwen4-35B-A3B and Qwen3.8-Flash-Next on one card (mqb/speculation/speculation_engine.h):
// the hidden rows behind five layers, the embedding, the head, and the model's own drafting layer. That layer lies
// whole on the last card; every card ranks its share of the vocabulary for each drafted id.
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "model/qwen4/card.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::qwen4 {

// The MTP head's lists: a draft step of every request that drafts, bound to their buffers (draft_rows). A request's words
// are its head's Control, on the cards without the head a Control of its own.
class DraftHead final : public mqb::speculation::StepHead {
 public:
  explicit DraftHead(Card& card);
  uint32_t depth() const override { return kMaxDraft; }
  std::span<const uint32_t> rows() const override { return rows_; }
  bool bound() const override { return true; }
  bool grouped() const override { return true; }
  uint32_t kept_sets() const override { return kKeptSets; }
  std::shared_ptr<void> record(const mqb::speculation::StepList& list, l0::CmdList& into) override;
  std::vector<ListWords> words(const mqb::speculation::StepList& list) override;
  void set(const mqb::speculation::StepList& list, std::span<const Row> table) override;
  mqb::engine::Candidates found(const mqb::speculation::StepList& list) override;
  const float* stat(const mqb::speculation::StepList& list) const override;
  const void* logits(const mqb::speculation::StepList& list, uint32_t row) const override;
  bool layer_here() const override { return card_.has_head(); }

 private:
  const Words& words_of(uint32_t request) const;
  Card& card_;
  std::vector<uint32_t> rows_;
  // the last answers asked for, row by row, as the lists' requests leave them each in its own words
  std::array<uint32_t, kMostRequests> ids_{}, values_{};
  mutable std::array<std::array<float, 2>, kMostRequests> stat_{};
};

class Tapped final : public mqb::speculation::Taps {
 public:
  explicit Tapped(Card& card);
  mqb::speculation::TapRows rows() const override;
  bool here() const override { return card_.has_taps(); }
  const void* step_taps(const ListKey& list) const override;
  uint32_t most_step_rows() const override { return card_.model().tap_rows(); }
  mqb::speculation::Embedding embedding() const override;
  mqb::speculation::Head head() const override;
  const CardSeat::Landing* landing(uint32_t rows) const override;
  void* event(uint32_t n) const override { return card_.event(n); }
  mqb::speculation::StepHead* step_head() override { return head_.get(); }
  void drafted(mqb::speculation::Request request, uint32_t pos, std::span<const uint32_t> ids) override;
  uint32_t max_len() const override { return card_.model().max_len; }
  uint32_t first_len() const override { return qwen4::first_len(card_.model().desc, card_.model().max_len); }
  uint32_t requests() const override { return card_.desc().seqs; }

 private:
  Card& card_;
  std::unique_ptr<DraftHead> head_;
};

}  // namespace model::qwen4
