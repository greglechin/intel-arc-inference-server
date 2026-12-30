#pragma once
// What a drafter reads of Inkling 2 Mini on one card: the hidden rows behind four visits, the embedding and the head.
#include <span>

#include "model/inkling2/decode.h"
#include "model/inkling2/dspark.h"
#include "model/inkling2/share.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::inkling2 {

class TapsOf final : public mqb::speculation::Taps {
 public:
  TapsOf(Share& share, const Decode& decode, std::span<const ListRow> lists)
      : s_(share), decode_(decode), lists_(lists), own_(share, decode) {}
  mqb::speculation::TapRows rows() const override { return {kTapVisits, uint32_t(kTapVisits.size()), D::hidden}; }
  bool here() const override { return true; }
  const void* step_taps(const ListKey& list) const override;
  uint32_t most_step_rows() const override { return s_.shape.step_rows; }
  mqb::speculation::Embedding embedding() const override;
  mqb::speculation::Head head() const override;
  // A request's own list copies its ids in from the host at its head, so no draft can leave them on the card.
  const CardSeat::Landing* landing(uint32_t rows) const override { return decode_.landing(rows); }
  mqb::speculation::BlockHead* block_head() override { return s_.shape.own_drafter ? &own_ : nullptr; }
  uint32_t max_len() const override { return s_.shape.max_len; }
  uint32_t requests() const override { return s_.shape.requests; }

 private:
  const Share& s_;
  const Decode& decode_;
  const std::span<const ListRow> lists_;
  Dspark own_;
};

}  // namespace model::inkling2
