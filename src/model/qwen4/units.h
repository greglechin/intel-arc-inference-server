#pragma once
// Qwen4-35B-A3B's and Qwen3.8-Flash-Next's prompt units (mqb/prefill/units.h) on one card: a chunk's rows through the
// layers, recorded by the model's walk (model/qwen4/prompt.h, Q4ChunkWalk) a part at a time. One card: a
// chunk is one unit. Several: a unit is a layer's mixer or its MoE block, whole, or in parts where the cards split its
// rows or cross the cut of a rotated layer; the parts are the same for every chunk of a walk.
//
// The state at a snapshot point is copied into an image in host memory layer by layer, behind the part that ends there
// and before the rows behind it: no card waits.
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "l0/memory.h"
#include "model/model_family.h"
#include "model/qwen4/card.h"
#include "model/qwen4/prompt.h"
#include "model/qwen_vision/chunk_rows.h"
#include "mqb/prefill/call_memory.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/int8.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/units.h"

namespace model::qwen4 {

// The chunks in flight: the lanes of the settings' exchange, one on one card.
uint32_t lanes_of(const Model& m);
// The images of a state that wait to be stored at once, and as many again that a save may still read.
inline constexpr uint32_t kImages = 4;
// The most parts of a chunk: a request's rows, and one more behind each snapshot point.
constexpr uint32_t parts_of(uint32_t requests) { return requests + kImages; }
mqb::prefill::Room room_of(const Model& m, uint32_t prompt_rows);
// The staging of a drafter's rows, on every card: under the row split each taps its own and sends them to the first.
mqb::speculation::TappedPrompts::Facts prompt_taps(const Model& m, uint32_t prompt_rows);
// The card memory the units take beside the prompt scratch and the crossings.
size_t extra_bytes(const Model& m, uint32_t prompt_rows);

class Units final : public mqb::prefill::PromptUnits {
 public:
  Units(Card& card, const FamilyCard::PromptLists& lists);
  ~Units() override;

  mqb::prefill::Room room(mqb::prefill::Pass pass) const override;
  Crossings crossings() const override;
  void* buffer(uint32_t lane, uint32_t buffer) const override;

  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override;
  std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from, uint32_t rows) override;
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& chunk) const override;
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) override;
  bool tails(const mqb::prefill::Plan& plan, uint32_t walk) const override;
  void tail(const mqb::prefill::Chunk& chunk, At& at) override;
  void recorded(const mqb::prefill::Chunk& chunk) override;
  Staged staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const override;
  Image image(const mqb::prefill::Chunk& chunk) const override;
  void landed(const mqb::prefill::Chunk& chunk) override;
  void walked(const mqb::prefill::Plan& plan, uint32_t walk, uint32_t ran) override;
  void end(const mqb::prefill::Plan& plan, std::span<const uint32_t> rows) override;
  void dropped() override;
  void head(uint32_t request) override;

  // Request `request` begins anew: no prompt of it goes on.
  void left(uint32_t request);
  // The image of request `r`'s state at `pos`, or null: the request stands there.
  const uint8_t* image_of(uint32_t r, uint32_t pos) const;
  size_t bytes() const;
  bool int8_mixers() const { return int8_ != nullptr; }   // the int8 pass's state of the four mixer linears is here

 private:
  // What the chunks have beside the scratch, a lane's rows of a buffer behind the other's (PfDevSizes).
  struct Beside {
    std::unique_ptr<l0::Mem> fold, yf, H1, inj1, lists1, packed, x1, route_rows, ple_ring, rot_box, mtp_part, mtp_q16, mtp_R;
  };
  static_assert(mqb::blocks::gpu_state::buffers_problem<l0::Mem, Beside, PfDevSizes>().empty(),
                mqb::blocks::gpu_state::buffers_problem<l0::Mem, Beside, PfDevSizes>());
  // A chunk in flight, which its walk points into until the lane's next chunk.
  struct Lane {
    Q4Lane own;
    mqb::experts::View ring;
    std::vector<Q4PfRun> runs;
    std::vector<ChunkUnit> units;   // several cards
    std::optional<Q4ChunkWalk> walk;
  };
  // A copy of a snapshot: behind the part's rows of `layer` (`ngram`: of the n-gram layer's state; the layers' count:
  // the MTP head's). `ring`: the n-gram convolution's, which the card that computed the part's last row holds.
  struct StateCopy {
    uint32_t layer;
    bool ngram, ring;
    const uint8_t* dev;
    size_t at, bytes;
  };
  struct Snap {
    uint32_t part = 0, request = 0, pos = 0;   // the plan's part that ends there
    uint32_t image = 0;                        // its place among the 2 x kImages
    std::vector<StateCopy> copies;
  };
  struct Head {
    uint32_t end = 0;        // the position behind the prompt
    bool int8_sums = false;  // the form its last chunk's sums crossed in
  };

  uint32_t index(const mqb::prefill::Chunk& c) const { return plan_->walks[c.walk].chunk0 + c.index; }
  uint32_t part0(const mqb::prefill::Chunk& c) const { return uint32_t(c.parts.data() - plan_->parts.data()); }
  ChunkShape shape(const mqb::prefill::Chunk& chunk) const;
  void open(const mqb::prefill::Chunk& c);
  bool reads_ahead(const mqb::prefill::Walk& w) const;
  bool ahead_ = true;   // the call's: some expert lies in host memory
  void bind_lane(uint32_t lane);
  std::vector<StateCopy> copies_of(uint32_t request, uint32_t pos);
  uint8_t* image_at(uint32_t i) const;
  // The one other card of the two: a rotated layer's whole form writes into its box.
  uint32_t peer() const {
    if (cards_ != kTpCards)
      throw std::logic_error("Qwen4: a rotated layer's words cross between two cards");
    return 1 - rank_;
  }
  void lend();
  // The scratch to the host's experts, unless a prompt goes on: its next call would take the scratch back at once.
  void give_scratch();

  Card& card_;
  const uint32_t cards_, rank_, lanes_, rows_;
  const bool overlap_, rotation_parts_;
  mqb::prefill::Context cx_;
  mqb::prefill::KernelCache kc_;
  Qwen4ExpPrefillScratch s_;
  std::unique_ptr<mqb::prefill::Int8State> int8_;
  Beside beside_;
  mqb::speculation::TappedPrompts taps_;                  // the rows a drafter reads
  std::optional<l0::Mem> positions_;                      // [lane] of a chunk's rotary positions
  l0::Mem last_;                                          // the prompts' last rows, a place a request
  std::vector<Lane> lane_;

  // the call
  const mqb::prefill::Plan* plan_ = nullptr;
  std::span<const mqb::prefill::Run> runs_;
  Q4PromptCard walks_;   // what every walk of the call is recorded with
  mqb::prefill::HostStage ids_, words_;      // each chunk's ids; its Controls
  std::vector<std::unique_ptr<qwen_vision::RowStage>> pictures_;   // [2 x lanes] a chunk's rotary positions and image rows
  std::vector<uint32_t> chunk_ids_;         // [chunk]: its first id in ids_
  std::vector<Snap> snaps_;                 // in the order of the parts
  uint32_t image_set_ = 0;                  // the set of images the next snapshots take
  uint32_t set_before_ = 0;                 // ... before the call
  mqb::prefill::Ends<Head> heads_;
  std::vector<bool> goes_on_;               // [request]: its prompt has rows left for a later call
};

}  // namespace model::qwen4
