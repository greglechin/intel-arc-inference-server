#pragma once
// Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-INT4) as the registry holds it: what the model is, the memory it
// needs, and its shares on the cards of a copy. The folder's other files are the share: its lists (lists.h, record.cc),
// its answers to the card engine (card.h), its prompt units (prompt.h), its weights as a table (tensors.h), its settings
// (config.jsonc).
#include "model/model_family.h"
#include "model/muse15/lists.h"
#include "model/muse15/share.h"
#include "mqb/loader/checkpoint.h"

namespace model::muse {

class Card;

// The shares of a copy on its cards, a seat each in rank order, their weights still to be filled (Card::to_load).
// `checkpoint` null, here and in a plan: a copy whose weights never are.
std::vector<std::unique_ptr<Card>> shares(std::span<l0::Context* const> ctx, const Muse15Desc& d,
                                          const std::shared_ptr<const mqb::loader::Checkpoint>& checkpoint, const CopyAsk& ask,
                                          std::span<const CardSeat> seats);
// The memory of card `rank`'s share of them.
FamilyCard::Memory plan(const Muse15Desc& d, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const CopyAsk& ask,
                        uint32_t rank, uint32_t cards);

class Family final : public ModelFamily {
 public:
  const FamilyInfo& info() const override;
  bool takes(const CheckpointFacts& checkpoint) const override;
  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override;
  std::shared_ptr<mqb::speculation::Taps> beside(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                                            uint32_t cards, mqb::prefill::Room& room) const override;
  FamilyCard::Memory plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                          uint32_t cards) const override;
  PoolGrowth pool_growth(const CopyAsk& ask, uint32_t cards) const override;
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts& checkpoint,
                                                 const CopyAsk& ask, std::span<const CardSeat> seats) const override;
  std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const override;
};
extern const Family kFamily;

}  // namespace model::muse
