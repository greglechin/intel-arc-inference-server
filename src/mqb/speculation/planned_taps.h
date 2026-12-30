#pragma once
// A card's taps before there is a share: what they say, with no memory behind them, for the plan of a drafter's bytes
// (Kind::plan). A family fills one in from what its own plan is made of (ModelFamily::beside), so a start can ask a
// drafter exactly what it will take. Its pointers name no memory: nothing may be read or written through them.
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "model/model_family.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation {

// What stands for memory in it.
inline const uint8_t kNoMemory = 0;

// The model's own block drafter, by its shape alone.
class PlannedBlock final : public BlockHead {
 public:
  explicit PlannedBlock(const Shape& s) : shape_(s) {}
  Shape shape() const override { return shape_; }
  Memory memory(Request) const override { none(); }
  void draft(const Memory&, void*, const void*, l0::CmdList&) override { none(); }
  void follow(const Memory&, const void*, const void*, uint32_t, l0::CmdList&) override { none(); }
  void prompt(const Memory&, const void*, uint32_t, uint32_t, void*, size_t, l0::CmdList&) override { none(); }

 private:
  [[noreturn]] static void none() { throw std::logic_error("speculation: a planned block drafter has no memory"); }
  const Shape shape_;
};

class PlannedTaps final : public Taps {
 public:
  struct Facts {
    TapRows rows{};              // `layers` as the ask names them, which outlives the plan
    bool here = true;
    uint32_t step_rows = 0;
    Embedding embedding{};
    Head head{};
    std::vector<model::LandingAsk> landings{};   // the family's own (ModelFamily::crossings)
    uint32_t max_len = 0, requests = 1;
    uint32_t first_len = 0;   // 0: max_len
    std::unique_ptr<BlockHead> block{};
  };
  explicit PlannedTaps(Facts f) : f_(std::move(f)) {
    for (const model::LandingAsk& l : f_.landings) landings_.emplace_back().rows = l.rows;
  }
  TapRows rows() const override { return f_.rows; }
  bool here() const override { return f_.here; }
  const void* step_taps(const model::ListKey&) const override { return nullptr; }
  uint32_t most_step_rows() const override { return f_.step_rows; }
  Embedding embedding() const override { return f_.embedding; }
  Head head() const override { return f_.head; }
  const model::CardSeat::Landing* landing(uint32_t rows) const override {
    for (const model::CardSeat::Landing& l : landings_)
      if (rows <= l.rows) return &l;
    return nullptr;
  }
  BlockHead* block_head() override { return f_.block.get(); }
  uint32_t max_len() const override { return f_.max_len; }
  uint32_t first_len() const override { return f_.first_len != 0 ? f_.first_len : f_.max_len; }
  uint32_t requests() const override { return f_.requests; }

 private:
  Facts f_;
  std::vector<model::CardSeat::Landing> landings_;
};

}  // namespace mqb::speculation
