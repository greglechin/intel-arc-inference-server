#pragma once
// One copy of a model on its cards, made from the model's plug-in (model/model_family.h) for any model: the
// crossings between the cards, the model's share on each card, one card engine a share, the conductor, and the
// conductor's sides with the components that stand on them: the drafters (SpeculationEngine), the prompt pass
// (XMXCaesar) and the cards as the rounds see them. It names no model and holds no flow.
#include <memory>
#include <span>
#include <vector>

#include "model/model_family.h"
#include "mqb/engine/conductor.h"
#include "mqb/engine/copy_seats.h"
#include "mqb/engine/sides/batch_cards.h"
#include "mqb/engine/sides/draft_cards.h"
#include "mqb/engine/sides/prompt_copy.h"
#include "mqb/prefill/xmx_caesar.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine {

class Copy {
 public:
  // How a prompt is cut into calls and chunks and how a chunk's rows are split between the cards.
  struct Prompt {
    mqb::prefill::Cut cut;
    mqb::prefill::XMXCaesar::Split split;
    model::Wait waits = model::Wait::Event;   // how a compute list waits for rows that cross
  };
  // A model's, from its settings, for `cards` cards and the pass the copy is asked for.
  static Prompt prompt_of(const model::Settings& settings, uint32_t cards, const model::CopyAsk& ask);

  // `family` outlives the copy. `prices`: what the copy's settings say of its lists' times. `spare`: the card
  // memory each card's share may take beyond its plan (CardSeat::spare_bytes: the card's budget less the plan's
  // sum, the drafter and the crossings), one a card; empty: none.
  Copy(std::span<l0::Context* const> ctx, const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
       const model::CopyAsk& ask, const Prompt& prompt, const BatchCards::Prices& prices,
       std::span<const size_t> spare = {});
  ~Copy();

  uint32_t cards() const { return conductor_->cards(); }
  // The positions a request may reach: as asked, but no more than the pool comes to with every page the shares lend it.
  uint32_t max_len() const { return max_len_; }
  model::FamilyCard& share(uint32_t card) { return *shares_.at(card); }
  Conductor& conductor() { return *conductor_; }
  speculation::SpeculationEngine& drafters() { return *drafters_; }
  PromptCopy& prompt_copy() { return *prompt_copy_; }
  mqb::prefill::XMXCaesar& prompt() { return *prompt_; }
  BatchCards& batch() { return *batch_; }
  // One prompt call, and each run's request left where its rows ended.
  mqb::prefill::Read read(const mqb::prefill::Call& call);

 private:
  uint32_t max_len_ = 0;
  CopySeats seats_;
  std::vector<std::unique_ptr<model::FamilyCard>> shares_;
  std::unique_ptr<Conductor> conductor_;
  std::unique_ptr<DraftCards> draft_cards_;
  std::unique_ptr<speculation::SpeculationEngine> drafters_;
  std::unique_ptr<PromptCopy> prompt_copy_;
  std::unique_ptr<mqb::prefill::XMXCaesar> prompt_;
  std::unique_ptr<BatchCards> batch_;
};

}  // namespace mqb::engine
