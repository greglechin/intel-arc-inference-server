#pragma once
// Qwen3.8-27B's layers as prompt units (mqb/prefill/units.h), for card r of N: a chunk of one or several requests' rows.
//
// One card: a chunk is one unit, the whole pass over its parts. Cards that share a copy: a unit is a layer's mixer or
// its MLP, and ends in a product whose halves the cards add. In a chunk that is long enough each card folds and norms its
// own rows (Chunk::split): a layer's half then takes three units - the fold and norm of the card's rows, the products
// that read every normed row, the rest - and keeps the products' scratch between the second and the third.
//
// Behind the units a chunk has a tail where rows are read that later chunks write over: with the drafting head every
// row normed and the head's K/V, else the normed row of each prompt that ends there. The head of a prompt reads that
// row, whatever ran since. One card records it at its unit's end.
//
// A snapshot point's state is copied into host memory of this card's, layer by layer as the layers leave it, in the
// order it has on the card; a later part or chunk rewrites it there.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "l0/memory.h"
#include "model/qwen38/chunk_units.h"
#include "model/qwen38/share.h"
#include "model/qwen38/step.h"
#include "model/qwen38/tp_ubers_meer.h"
#include "model/qwen_vision/chunk_rows.h"
#include "mqb/fiber/ubers_meer_sums.h"
#include "mqb/prefill/call_memory.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/int8.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/prefill_chunks.h"
#include "mqb/prefill/units.h"

namespace model::q38 {

class Prompt final : public mqb::prefill::PromptUnits {
 public:
  // Takes the card memory of the prompt pass and rewrites the weights it reads in forms of its own.
  explicit Prompt(Share& share);
  // The card's prompt list, which outlives this object: before the first call.
  void bind(l0::CmdList& list);

  static mqb::prefill::Room room_of(const Shape& d);
  mqb::prefill::Room room(mqb::prefill::Pass) const override { return room_of(d_); }
  Crossings crossings() const override;
  void* buffer(uint32_t lane, uint32_t buffer) const override;
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& chunk) const override;
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  bool tails(const mqb::prefill::Plan& plan, uint32_t walk) const override;
  void tail(const mqb::prefill::Chunk& chunk, At& at) override;
  Staged staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const override;
  Image image(const mqb::prefill::Chunk& chunk) const override;
  void walked(const mqb::prefill::Plan& plan, uint32_t walk, uint32_t ran) override;
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override;
  void head(uint32_t request) override;

  // The state of `request` at the snapshot point `pos` of the last call, laid out as on the card: the delta-net state,
  // the ring, the hidden row. Null: that call kept none there.
  uint8_t* snapshot(uint32_t request, uint32_t pos) const;
  size_t bytes() const;   // card memory
  size_t image_bytes() const;   // host memory: the images of every point a walk holds, each made when a call first needs it
  bool int8_linears() const { return int8_ != nullptr; }   // the int8 pass's state of the linears is here
  // The same before it is made, without the weights' second form in the memory left over.
  static size_t bytes_of(const Shape& shape);
  // The staging of a drafter's rows.
  static mqb::speculation::TappedPrompts::Facts taps_of(const Shape& shape);

 private:
  using Fiber = mqb::fiber::UbersMeerFiber;
  static constexpr uint32_t kHeadPasses = 2;   // prefill::tp_mtp_kv_passes at most
  // The buffers of a chunk in flight. The products' halves are the cards' among several alone.
  struct Lane {
    std::unique_ptr<l0::Mem> resid;   // bf16 [rows][hidden]; null: the pass scratch's
    std::unique_ptr<l0::Mem> own;     // fp32 [rows][hidden]: this card's half of a unit's product
    std::unique_ptr<l0::Mem> own_b;   // ... rounded to bf16, what crosses and folds
    std::unique_ptr<l0::Mem> land;    // bf16 [2][rows][hidden]: the other card's halves, by the unit's parity
    std::unique_ptr<l0::Mem> ids;     // host memory, u32 [rows]; null: the pass scratch's
    std::unique_ptr<l0::Mem> words;   // host memory: mqb::blocks::Control, a part's and behind them the head's passes
    std::unique_ptr<l0::Mem> positions;   // the rotary positions, with a vision tower
    std::unique_ptr<qwen_vision::RowStage> media;
  };
  // What a chunk of the walk was staged as; each vector but the first holds an entry a part.
  struct Pass {
    std::vector<ChunkUnit> steps;   // several cards
    std::vector<PassRun> runs;
    std::vector<qwen_vision::ChunkRows> media;
    std::vector<PrefillTaps> taps;
    std::vector<std::function<void(uint32_t)>> state_at;
    std::vector<uint8_t*> image;    // where the part ends at a snapshot point
    // What crosses of the last unit's halves.
    enum class Last { None, HeadRow, Every } last = Last::None;
  };
  struct Snapshot {
    uint32_t request = 0, pos = 0, image = 0;
  };

  void rewrite_weights();
  void stage_walk(const mqb::prefill::Plan& plan, uint32_t walk);
  void stage_chunk(const mqb::prefill::Chunk& chunk, uint32_t& image);
  // Each card folds and norms its own rows of the chunk.
  bool splits(const mqb::prefill::Chunk& chunk) const { return d_.cards > 1 && !sums_int8_ && chunk.split.split(); }
  const Pass& pass_of(const mqb::prefill::Chunk& chunk) const { return passes_.at(chunk.index); }
  const Lane& lane_of(const mqb::prefill::Chunk& chunk) const { return lanes_.at(chunk.index % lanes_.size()); }
  uint8_t* resid(const Lane& l) const { return (l.resid ? *l.resid : s_.resid).as<uint8_t>(); }
  uint32_t* ids(const Lane& l) const { return (l.ids ? *l.ids : s_.ids).as<uint32_t>(); }
  TpHalves halves(const Lane& l, uint32_t unit) const;
  void round_half(const Lane& l, uint32_t row, uint32_t n, bool fp32);
  // How unit `u`'s halves of a chunk cross, and whether the head's row alone does.
  Fiber::Crossing halves_cross(const mqb::prefill::Chunk& chunk, uint32_t u) const;
  Fiber rows_of(const mqb::prefill::Chunk& chunk) const { return splits(chunk) ? chunk.split : Fiber::whole(d_.cards, chunk.rows); }
  void whole_chunk(const mqb::prefill::Chunk& chunk);
  void shared_step(const mqb::prefill::Chunk& chunk, const ChunkUnit& step, At& at);
  void copy_taps(const mqb::prefill::Chunk& chunk, uint32_t layer);
  // The drafting head's rows of a part: the hidden row before its position, then its own.
  uint16_t* normed_of(const mqb::prefill::Part& part, size_t index) const;
  uint8_t* last_row(uint32_t request) const { return last_rows_.as<uint8_t>() + (size_t(request) + 1) * d_.hidden_row(); }
  void norm_parts(const mqb::prefill::Chunk& chunk);
  void head_kv(const mqb::prefill::Chunk& chunk);

  Share& share_;
  const Shape& d_;
  std::optional<mqb::prefill::Context> cx_;
  mqb::prefill::KernelCache kc_;
  model::q38::PrefillScratch s_;
  std::unique_ptr<mqb::prefill::Int8State> int8_;
  bool sums_int8_ = false;                     // the halves cross as int8 rows
  mqb::fiber::UbersMeerSums sums_;                // how a half lies as it crosses
  q38::tp_cross::Crossings named_;
  std::vector<Lane> lanes_;
  std::vector<std::vector<uint32_t>> sites_;   // the taps whose rows a layer's start finds in the residual
  mqb::speculation::TappedPrompts taps_;       // the rows a drafter reads
  std::unique_ptr<l0::Mem> normed_;            // the drafting head: bf16, a chunk's normed rows, a row before each part
  std::unique_ptr<l0::Mem> head_slab_;         // several cards: the head's bf16 slab
  l0::Mem last_rows_;                          // bf16 [1 + requests][hidden]: the normed row a request's head reads
  std::vector<PrefillSlot> slots_;   // a request's state and pages

  // the call's
  std::span<const mqb::prefill::Run> runs_{};
  std::vector<uint32_t> base_;                 // each run's first position
  std::vector<Snapshot> snapshots_;
  mqb::prefill::Ends<> ends_;                           // where a request's prompt ended whose head nobody has asked for
  // the walk's
  std::vector<Pass> passes_;
  std::vector<std::unique_ptr<l0::Mem>> images_;   // host memory, made at first use
};

}  // namespace model::q38
