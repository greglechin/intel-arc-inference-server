#pragma once
// A block drafter for the small test family (small_family.h): the block drafters' one flow
// (mqb/speculation/kinds/dflash/drafter.h) over recorders whose kernels are host functions on the driver that is not
// there. A request's ring holds, by position, the two slots the model taps of a row. A draft list reads the text back
// out of the ring, checks every row of it against the model's own arithmetic (each card its heads, the sums cross)
// and proposes the ids the model writes next. A row that never came, came twice, at another position or into another
// request's ring gives drafts the model does not write.
//
// Lists: a request's own of 8 rows, and one of 32 rows over up to four requests; kept rows by 8 for one request, by 16
// for up to four. On one card its list walks; on several each card leaves its share of the candidates and either every
// card walks over the joined ones in a second stage, or the host does (Options::host_walks).
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "model/model_family.h"
#include "mqb/speculation/speculation_engine.h"

namespace small {

class SmallDrafter final : public mqb::speculation::Kind {
 public:
  struct Options {
    model::KvForm kv = model::KvForm::Bf16;   // the model's, whose words depend on it
    uint32_t window = 128;     // the positions a ring holds; a text longer than it is drafted wrong
    bool host_walks = false;
  };
  explicit SmallDrafter(Options options);   // also gives the stand-in driver its kernels
  std::string_view name() const override { return "small block"; }
  uint32_t number() const override { return mqb::speculation::kDFlash2; }
  mqb::speculation::Wants wants(const mqb::speculation::Load&) const override { return {{0, 1}, options_.window}; }
  bool fits(std::span<mqb::speculation::Taps* const> cards, const mqb::speculation::Load& load, std::string* why) const override;
  std::vector<size_t> plan(std::span<mqb::speculation::Taps* const> cards, const mqb::speculation::Load& load) const override;
  std::unique_ptr<mqb::speculation::Drafter> make(std::span<l0::Context* const> ctx,
                                             std::span<mqb::speculation::Taps* const> taps,
                                             std::span<const model::CardSeat> own,
                                             const mqb::speculation::Load& load) const override;

 private:
  Options options_;
};

// The drafts from depth `depth` of a block on are not the model's ids, in every draft from now on (UINT32_MAX: none).
void drafts_wrong_from(uint32_t depth);

}  // namespace small
