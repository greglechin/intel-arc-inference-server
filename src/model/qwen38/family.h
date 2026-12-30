#pragma once
// Qwen3.8-27B as the registry holds it: what the model is, the card memory it needs, and its shares on the cards of a
// copy. The folder's other files are the share: what it holds (share.h), its lists as data (lists.h), its answers to the
// card engine (card.h), its prompt units (prompt.h), what a drafter reads of it (taps.h), its settings (config.jsonc).
#include "model/model_family.h"

namespace model::q38 {

class Family final : public ModelFamily {
 public:
  const FamilyInfo& info() const override;
  bool takes(const CheckpointFacts& checkpoint) const override;
  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override;
  std::shared_ptr<mqb::speculation::Taps> beside(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                                            uint32_t cards, mqb::prefill::Room& room) const override;
  FamilyCard::Memory plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                          uint32_t cards) const override;
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts& checkpoint,
                                                 const CopyAsk& ask, std::span<const CardSeat> seats) const override;
  std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const override;
};
extern const Family kFamily;

}  // namespace model::q38
