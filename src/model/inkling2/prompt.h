#pragma once
// Inkling 2 Mini's layers as the units of a prompt chunk on one card (mqb::prefill::PromptUnits).
//
// A chunk's rows go through the 48 visits. On one card a chunk is one unit. Among cards that share a copy a unit ends
// where rows cross: behind o_proj and behind the experts' sum, and on a chunk whose rows the cards split also behind
// the work between the products, which each card then runs over its own rows. The next unit begins with what the one
// before ended in: every card's parts of a sum added over the rows this card reads, card 0's first.
//
// The work between the products is short, shorter than its rows take to cross. A split chunk's attention and experts can be
// cut in two units each, behind their first products, where nothing crosses (Chunk::cuts).
//
// A unit reads the caches, rings and histories the chunk before it has left at every visit it reaches (units()).
#include <algorithm>
#include <array>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "model/inkling2/chunk_units.h"
#include "model/inkling2/crossings.h"
#include "model/inkling2/share.h"
#include "mqb/media_tower/media.h"
#include "mqb/prefill/call_memory.h"
#include "mqb/prefill/units.h"

namespace model::inkling2 {

class Units final : public mqb::prefill::PromptUnits {
 public:
  using Media = std::vector<std::shared_ptr<const mqb::media_tower::Placed>>;
  // `list`: the card's prompt list. `media`: a request's image rows, or null.
  Units(Share& share, l0::CmdList& list, const Media& media);

  mqb::prefill::Room room(mqb::prefill::Pass pass) const override;
  static mqb::prefill::Room room_of(const Shape& shape);
  Crossings crossings() const override { return {cross::kPoints, cross::kGroups}; }
  void* buffer(uint32_t lane, uint32_t buffer) const override;
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& chunk) const override;
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  Staged staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const override;
  Image image(const mqb::prefill::Chunk& chunk) const override;
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override;
  void head(uint32_t request) override;

  // A request's state at snapshot point `pos` of the last call, on the card; null: that call kept none there.
  const std::byte* snapshot_of(uint32_t request, uint32_t pos) const {
    const auto k = std::ranges::find_if(kept_, [&](const State& s) { return s.request == request && s.pos == pos; });
    return k == kept_.end() ? nullptr : k->at;
  }

 private:
  using Fiber = mqb::fiber::UbersMeerFiber;
  using Rows = Fiber::Rows;
  // A stream of the glue (its bf16 rows) whose int8 rows and scales lie beside it, so that the products that read the
  // stream take those and quantise nothing.
  struct GlueRows {
    const void* input = nullptr;
    void* xq = nullptr;
    void* xs = nullptr;
    uint32_t per = 1;   // scales a row: 1, or one a 64 columns (the experts' rows)
  };
  // What a unit ended in: the card's part of a sum (`part` set), its own rows of a gather, or nothing that crosses.
  struct Crossing {
    bool none = false;            // the unit is the first half of the attention or the experts
    const void* part = nullptr;   // fp32 [rows][hidden]
    void* sum = nullptr;
    bool more = false;            // the rest of the part is recorded while the rows other cards add cross
    std::vector<cross::Range> ranges{};
    size_t late = 0;              // the ranges from here on are read by the k and v products alone (0: none)
  };
  // Where a chunk stands.
  struct Walk {
    const uint32_t* ids = nullptr;
    uint32_t lane = 0;
    std::vector<Rows> prompts{};    // each part's rows of the chunk
    std::vector<size_t> media{};    // ... and the first of its image rows in the staging
    std::vector<std::byte*> images{};   // ... and where its request's state is kept, for a part with a snapshot point
    uint32_t visit = 0, phase = 0;  // the visit's next part: 0 its attention, 1 its experts, 2 the rest
    bool gathered = false;          // the part's glue has run and its rows crossed
    bool sent_first = false;        // the experts' rows other cards add are recorded
    bool halfway = false;           // the first half of the attention or the experts is recorded
    uint32_t crossed = 0;           // the crossing points behind it
    std::function<void()> late_arrive{};   // the k and v products' rows have crossed once it returns
    void *current = nullptr, *next = nullptr, *midpoint = nullptr, *prev_midpoint = nullptr;
    uint32_t finished = 0;          // the block banks written
    const void* quantized = nullptr;       // the rows int8_rows holds
    std::array<GlueRows, 3> glue_q{};
    std::optional<Crossing> crossing{};    // what the last unit ended in
    bool done = false;
  };
  // The rows of one part that this card computes itself: rows [first, first + rows) of the part.
  struct Own {
    const mqb::prefill::Part* part;
    uint32_t first, rows;
  };
  struct Record;   // one unit's recording

  Walk& walk(const mqb::prefill::Chunk& chunk) const { return walks_.at(size_t(&chunk - plan_->chunks.data())); }
  const PromptOf<Buffer>& lane(const Walk& w) const { return s_.prompt[w.lane]; }
  void arrive(const mqb::prefill::Chunk& chunk, Walk& w, uint32_t point, At& at);
  void send(const mqb::prefill::Chunk& chunk, Walk& w, uint32_t point, Crossing x, At& at);
  std::optional<Crossing> record(const mqb::prefill::Chunk& chunk, Walk& w);
  Fiber::Crossing sum_of(const mqb::prefill::Chunk& chunk, const Walk& w, uint32_t point) const;
  size_t stage_media(const mqb::prefill::Part& part, size_t first);
  void inject_media(void* x, const mqb::prefill::Part& part, size_t first);
  template <class F>
  void media_blocks(const mqb::prefill::Part& part, F&& f) const;

  Share& s_;
  l0::CmdList& list_;
  const Media& media_;
  const mqb::fiber::UbersMeerSums sums_;   // how the parts of a sum cross
  const mqb::prefill::Plan* plan_ = nullptr;   // the call's
  mutable std::vector<Walk> walks_;   // a chunk each
  struct State {
    uint32_t request = 0, pos = 0;
    const std::byte* at = nullptr;
  };
  std::vector<State> kept_;           // the last call's snapshot points whose states the images hold
  uint32_t turn_ = 0;                 // the image the next point of a lane takes
  mqb::prefill::Ends<> ends_;                  // where a request's prompt ended in the last call
  mqb::prefill::HostStage ids_, media_stage_;
  const Into into_{list_};
};

}  // namespace model::inkling2
