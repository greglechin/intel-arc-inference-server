#pragma once
// Muse Glimmer 1.5's layers as prompt units (mqb/prefill/units.h), for card r of N: a chunk of up to 4,096 rows of one or
// several requests through
//   unit 0            the embedding, the first norm, layer 0's attention and o_proj
//   unit 2 l + 1      o_proj's post-add, layer l's MLP
//   unit 2 l + 2      down's post-add (and a drafter's tap), layer l + 1's attention and o_proj
//   unit 2 x layers   the last post-add, the rows the heads read
// Each unit but the last ends in a product whose partial sums cross between the cards (crossings.h). One card has the
// whole products and nothing crosses: its chunk is one unit, the same launches in a row.
//
// The products by the pass and the chunk's rows: `l0` straight from the packed weights up to direct_rows(), else from
// bf16 copies, which a linear without a place for one gets unpacked again for every chunk; `l0-int8` from the packed
// weights over int8 activations.
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "model/muse15/chunk_units.h"
#include "model/muse15/crossings.h"
#include "model/muse15/share.h"
#include "mqb/blocks/control.h"
#include "mqb/media_tower/media.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/fiber/ubers_meer_sums.h"
#include "mqb/prefill/call_memory.h"
#include "mqb/prefill/units.h"
#include "mqb/speculation/tapped_rows.h"

namespace model::muse {

class Prompt final : public mqb::prefill::PromptUnits {
 public:
  // Where a step's row 0 leaves its answers, which a prompt's head writes too.
  struct Head {
    void *ctrl, *ctrl_host, *part, *logits, *argmax_part;
    bool wide_lists;
  };
  using Media = std::vector<std::shared_ptr<const mqb::media_tower::Placed>>;
  // `pages`: the requests' page table on the card; `media`: each request's image rows as they are when a call begins.
  Prompt(const Dims& s, Device& dev, Weights& w, const Head& head, void* pages, const Media& media);
  void bind(l0::CmdList& list) { list_ = &list; }
  // The staging of a drafter's rows of a copy like `s`.
  static mqb::speculation::TappedPrompts::Facts taps_of(const Dims& s);

  static mqb::prefill::Room room_of(const Dims& s);
  mqb::prefill::Room room(mqb::prefill::Pass) const override { return room_of(s_); }
  Crossings crossings() const override { return {named_.units(), cross::kGroups}; }
  void* buffer(uint32_t lane, uint32_t buffer) const override;
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& chunk) const override;
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  Staged staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const override;
  Image image(const mqb::prefill::Chunk& chunk) const override;
  void end(const mqb::prefill::Plan&, std::span<const uint32_t>) override {}
  void head(uint32_t request) override;

 private:
  using Fiber = mqb::fiber::UbersMeerFiber;
  using Rows = Fiber::Rows;
  // A chunk in flight has a lane of these.
  struct Lane {
    std::unique_ptr<l0::Mem> ctrl, ids, h, xq, part, q, g, attn;
    std::unique_ptr<l0::Mem> xq_i8, xs, xsum;   // l0-int8: the int8 activations, their rows' scales, their group sums
    std::unique_ptr<l0::Mem> peer, wire;        // several cards: the others' partial sums; int8 sums: this card's packed
  };
  // One request's rows of a chunk: [row0, row0 + rows) of it at positions from `pos`.
  struct Run {
    uint32_t request = 0, pos = 0, rows = 0, row0 = 0;
    bool one_walk = false;   // l0-int8: rows of a wide cut, whose attention reads the keys in one walk
  };
  struct Tap {
    uint32_t row0 = 0, rows = 0, at = 0;   // the chunk's rows, their first row in the lane's staging
  };
  struct Picture {
    uint32_t row = 0;
    std::span<const uint16_t> rows{};
  };
  struct LastRow {
    uint32_t request = 0, row = 0;
  };
  // What begin() staged for a chunk of the plan.
  struct Chunk {
    uint32_t ids = 0, ctrl = 0;   // its first id and its first Control in the host's staging
    std::vector<Run> runs{};
    std::vector<Tap> taps{};
    std::vector<Picture> images{};
    std::vector<LastRow> last{};
    // The requests [first, second) whose rings it writes so far round that it meets the window of a snapshot point, or
    // of the call's start: a save reads the window where it lies.
    std::pair<uint32_t, uint32_t> over{0, 0};
  };
  struct Unit;   // one unit's launches

  void make_tables();
  const Chunk& staged_chunk(const mqb::prefill::Chunk& chunk) const { return chunks_.at(walk0_.at(chunk.walk) + chunk.index); }
  uint32_t lane_of(const mqb::prefill::Chunk& chunk) const { return chunk.index % uint32_t(lanes_.size()); }
  // Twice the lanes' chunks: when a chunk takes a slot, the one that had it has ended on every card.
  uint32_t image_slot(const mqb::prefill::Chunk& chunk) const { return chunk.index % (2 * uint32_t(lanes_.size())); }

  const Dims& s_;
  Device& dev_;
  Weights& w_;
  Head head_;
  void* pages_;
  const Media& media_;
  l0::CmdList* list_ = nullptr;
  mqb::fiber::UbersMeerSums sums_{{}};      // the partial sums' rows on their way between the cards
  cross::Crossings named_;

  std::vector<Lane> lanes_;
  mqb::speculation::TappedPrompts taps_;    // the rows a drafter reads
  std::unique_ptr<l0::Mem> wide_k_, wide_v_;   // a global layer's K and V of one request in bf16
  std::unique_ptr<l0::Mem> silu_, sigmoid_;    // their values of every bf16 word
  std::unique_ptr<l0::Mem> unpacked_;          // `l0`: a linear's bf16 weights where it has no copy
  std::unique_ptr<l0::Mem> last_rows_;         // [requests][hidden]: the activation row a request's head reads

  mqb::prefill::HostStage ids_host_, ctrl_host_, images_host_;
  std::unique_ptr<l0::Mem> head_ctrl_host_;
  size_t image_bytes_ = 0;                     // a slot's
  std::vector<Chunk> chunks_;
  std::vector<uint32_t> walk0_;
};

}  // namespace model::muse
