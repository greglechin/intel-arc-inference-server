#pragma once
// The rows of a model that a block drafter reads (Taps::rows), on one card, for every model: where they lie, for how
// many there is room, and what becomes of them. A model states the facts below and writes a row where it is told to.
//   TappedSteps    the rows of the last step list: a request's kept path of a draft tree is moved to its first rows
//   TappedPrompts  the rows of a prompt call's chunks in flight, from which the drafter's launches read a part's
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "l0/context.h"
#include "mqb/blocks/path_mover.h"
#include "mqb/blocks/row_moves.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/units.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation {

class TappedSteps {
 public:
  struct Facts {
    TapRows rows{};
    uint32_t most = 0;   // the rows of the widest list that leaves them on this card; 0: none does
    uint32_t past = 0;   // rows a drafter's list may read behind the last: a list of a fixed width from a kept row on
  };
  static size_t bytes(const Facts& f) { return f.most == 0 ? 0 : (size_t(f.most) + f.past) * f.rows.row_bytes(); }

  TappedSteps() = default;   // no list leaves any
  TappedSteps(l0::Context& ctx, const Facts& facts);
  explicit operator bool() const { return mem_ != nullptr; }
  size_t bytes() const { return mem_ ? mem_->size() : 0; }
  // Slot `slot` of the list's row `row`; null: there are none.
  void* at(uint32_t row = 0, uint32_t slot = 0) const {
    return mem_ ? mem_->as<uint8_t>() + facts_.rows.at(row, slot) : nullptr;
  }

  // The rows among those a mover brings to a chain's places: with the caches a Keep list names by their kind ...
  void moved_by(blocks::PathMover& mover) const {
    if (mem_) mover.step({mem_->ptr()}, facts_.rows.row_bytes());
  }
  // ... or as a kind of its own of a list that names every move: path[d] the row at depth d of request `request`'s run,
  // which starts at the list's row `row0`.
  void moved_by(blocks::RowMover& mover);
  void move(blocks::RowMover& mover, uint32_t request, std::span<const uint8_t> path, uint32_t row0) const;

 private:
  Facts facts_{};
  std::unique_ptr<l0::Mem> mem_;
  uint32_t kind_ = 0;   // the RowMover's
};

// The staging: as many rows as the cut can have in flight at once inside a drafter's window. Chunks apart lie one behind
// the other in one memory; joined chunks take their lane's in turn.
class TappedPrompts {
 public:
  struct Facts {
    TapRows rows{};             // `slots` 0: no drafter reads any
    uint32_t window = 0;        // the positions it reads back
    prefill::Cut cut{};          // the model's on this number of cards at this pass
    prefill::Room room{};        // what its units answer
    uint32_t past = 0;          // rows the drafter's launches may read behind the last: a product over whole tiles of rows
    bool every_row = false;     // the model's launches write every row of a chunk, each at its number in the chunk
  };
  static size_t bytes(const Facts& f);          // of every memory
  static uint32_t most_rows(const Facts& f);    // rows of one, those of `past` not among them
  static uint32_t memories(const Facts& f);
  // The first staged row of each part of the plan in its memory; kNone: the drafter reads none of its rows.
  static std::vector<uint32_t> places(const Facts& f, const prefill::Plan& plan);
  static constexpr uint32_t kNone = UINT32_MAX;

  TappedPrompts() = default;
  TappedPrompts(l0::Context& ctx, Facts facts);
  explicit operator bool() const { return !mem_.empty(); }
  size_t bytes() const;

  // The call's plan, which stays where it is until the call ends.
  void begin(const prefill::Plan& plan);
  // The memory of the chunks on lane `lane`, from slot `slot` of its first row on; null: there is none.
  void* memory(uint32_t lane, uint32_t slot = 0) const {
    return mem_.empty() ? nullptr : mem_[lane % mem_.size()]->as<uint8_t>() + facts_.rows.at(0, slot);
  }
  // Where the part's rows of Part::tap0 on go: its first row's number in the memory of its lane, and that row; kNone and
  // null: the drafter reads none of them.
  uint32_t row(const prefill::Part& part) const { return mem_.empty() ? kNone : row_[index(part)]; }
  uint8_t* at(const prefill::Chunk& chunk, const prefill::Part& part) const;
  // They, for the drafter's launches (PromptUnits::staged), and `scratch` that the chunk needs no more.
  prefill::PromptUnits::Staged staged(const prefill::Chunk& chunk, const prefill::Part& part, void* scratch,
                                      size_t scratch_bytes) const;

 private:
  size_t index(const prefill::Part& part) const { return size_t(&part - parts_); }

  Facts facts_{};
  std::vector<std::unique_ptr<l0::Mem>> mem_;
  const prefill::Part* parts_ = nullptr;
  std::vector<uint32_t> row_;   // a part's
};

}  // namespace mqb::speculation
