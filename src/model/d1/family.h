#pragma once
// LiquidAI's d1-Omni-2B and d1-2B behind model::ModelFamily: decision models on LFM3's text model. They do not write: a
// request's state and questions are read in one call, and its answers are made of rows of that read (routes.h).
#include <memory>
#include <span>
#include <vector>

#include "model/model_family.h"

namespace model::d1 {

class Family final : public ModelFamily {
 public:
  const FamilyInfo& info() const override;
  bool takes(const CheckpointFacts& checkpoint) const override;
  CrossingAsk crossings(const CopyAsk&, uint32_t) const override { return {}; }
  FamilyCard::Memory plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                          uint32_t cards) const override;
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts& checkpoint,
                                                 const CopyAsk& ask, std::span<const CardSeat> seats) const override;
  std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const override;
  std::unique_ptr<Routes> routes(const CheckpointFacts& checkpoint, std::span<mqb::media_tower::Units* const> media) const override;
};
extern const Family kFamily;

}  // namespace model::d1
