#pragma once
// What a drafter reads of Qwen3.8-27B on one card (mqb/speculation/speculation_engine.h): the hidden rows behind the
// tapped layers, the embedding, the head, and the model's own drafting head.
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "model/qwen38/buffer_sizes.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::q38 {
class Card;

// The drafting head: whole on every card, which holds the same hidden rows; each ranks its share of the vocabulary. One
// request drafts on its own lists, 2 to 8 on lists that read a table of rows; the first step of a draft takes each
// request's hidden row from where its last step kept it, so a list is bound to its requests.
class DraftHead final : public mqb::speculation::StepHead {
 public:
  explicit DraftHead(Card& card);
  uint32_t depth() const override;
  std::span<const uint32_t> rows() const override { return rows_; }
  bool bound() const override { return true; }
  uint32_t kept_sets() const override { return 32; }
  std::shared_ptr<void> record(const mqb::speculation::StepList& list, l0::CmdList& into) override;
  std::vector<ListWords> words(const mqb::speculation::StepList& list) override;
  void set(const mqb::speculation::StepList& list, std::span<const Row> table) override;
  mqb::engine::Candidates found(const mqb::speculation::StepList& list) override;
  const float* stat(const mqb::speculation::StepList& list) const override;
  const void* logits(const mqb::speculation::StepList& list, uint32_t row) const override;
  bool layer_here() const override { return true; }

 private:
  Card& card_;
  std::vector<uint32_t> rows_;
  mutable std::array<std::array<float, 2>, model::q38::DecodeScratchDims::kM> stat_{};
};

class Taps final : public mqb::speculation::Taps {
 public:
  explicit Taps(Card& card);
  mqb::speculation::TapRows rows() const override;
  bool here() const override { return true; }
  const void* step_taps(const ListKey& list) const override;
  uint32_t most_step_rows() const override;
  mqb::speculation::Embedding embedding() const override;
  mqb::speculation::Head head() const override;
  const CardSeat::Landing* landing(uint32_t rows) const override;
  mqb::speculation::StepHead* step_head() override { return head_.get(); }
  uint32_t max_len() const override;
  uint32_t requests() const override;

 private:
  Card& card_;
  std::unique_ptr<DraftHead> head_;
};

}  // namespace model::q38
