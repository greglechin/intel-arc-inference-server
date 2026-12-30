#pragma once
// What a drafter reads of Mistral 5 on one card (mqb/speculation/speculation_engine.h): the embedding, the head, and the
// model's own drafting layer, which lies whole on the last card while every card ranks its share of the vocabulary.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "model/mistral5/card.h"
#include "model/mistral5/record.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::mistral5 {

// The drafting layer's lists: a step over a row each of any requests, one for every number of them.
class DraftHead final : public mqb::speculation::StepHead {
 public:
  explicit DraftHead(Card& card);
  static size_t bytes(const Dims& s);
  uint32_t depth() const override;
  std::span<const uint32_t> rows() const override { return rows_; }
  std::shared_ptr<void> record(const mqb::speculation::StepList& list, l0::CmdList& into) override;
  std::vector<ListWords> words(const mqb::speculation::StepList& list) override;
  void set(const mqb::speculation::StepList& list, std::span<const Row> table) override;
  mqb::engine::Candidates found(const mqb::speculation::StepList& list) override;
  const float* stat(const mqb::speculation::StepList& list) const override;
  const void* logits(const mqb::speculation::StepList& list, uint32_t row) const override;
  bool layer_here() const override;

 private:
  Card& card_;
  std::vector<uint32_t> rows_;
  l0::Mem memory_;   // the words, the answers, then each request's hidden row
  Staged words_, best_;
};

class Tapped final : public mqb::speculation::Taps {
 public:
  explicit Tapped(Card& card);
  mqb::speculation::TapRows rows() const override { return {}; }   // no list taps the model's rows
  bool here() const override { return false; }
  const void* step_taps(const ListKey&) const override { return nullptr; }
  uint32_t most_step_rows() const override { return card_.most_step_rows(); }
  mqb::speculation::Embedding embedding() const override;
  mqb::speculation::Head head() const override;
  const CardSeat::Landing* landing(uint32_t) const override { return nullptr; }
  void* event(uint32_t n) const override { return card_.event(n); }
  mqb::speculation::StepHead* step_head() override { return head_.get(); }
  uint32_t max_len() const override { return card_.share().s.max_len; }
  uint32_t requests() const override { return card_.share().s.requests; }

 private:
  Card& card_;
  std::unique_ptr<DraftHead> head_;
};

// The embedding and the output head as a drafter's launches bind them, `embed`, `head` and `scales` where they lie.
mqb::speculation::Embedding embedding_of(const Mistral5Desc& d, const void* embed);
mqb::speculation::Head head_of(const Dims& s, const void* head, const void* scales);

}  // namespace model::mistral5
