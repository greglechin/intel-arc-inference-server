#pragma once
// Muse Glimmer 1.5 on card r of N, as the card engine asks it (model/model_family.h): the lists' recorder and words, the
// step's rows, a request's state and K/V as pieces, and the rows a drafter reads. No flow: it submits nothing of a
// step and waits for nothing.
//
// What the model is to these questions:
//   - no recurrent state: a request's state is the newest 2,047 rows of each sliding layer's K and V rings, which hold
//     8,192 positions a request, so a state a few thousand rows back is still on the card
//   - the global layers' K and V lie on the pool's pages in packed 4-bit rows, which the kernels find through the page
//     table by a row's request and position
//   - every list takes any requests, and keeping rows needs launches only where they are a draft tree's path
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "model/model_family.h"
#include "model/muse15/lists.h"
#include "model/muse15/prompt.h"
#include "model/muse15/share.h"
#include "mqb/blocks/path_mover.h"
#include "mqb/blocks/top_logits.h"
#include "mqb/loader/table.h"
#include "mqb/media_tower/media.h"
#include "mqb/mnemosyne/growing_pool.h"
#include "mqb/speculation/speculation_engine.h"
#include "mqb/speculation/tapped_rows.h"

namespace model::muse {

// The best ids a row of a Best list has, and the binary that finds them.
inline constexpr uint32_t kBest = 64;
inline std::string best_kernels(const Dims& s) { return "drafter_candidate_K" + std::to_string(kBest) + s.shared(); }

// What the build holds for these widths.
Built built(const Dims& dims);

class Card final : public FamilyCard, private mqb::speculation::Taps {
 public:
  // Buffers alone: the weights are still to be filled (to_load). `checkpoint` null: they never are. `spare`: what every card of the copy has left for
  // the bf16 copies of weights, a part of it in segments the pool may take.
  Card(l0::Context& ctx, const Dims& dims, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, uint32_t pool_pages,
       const Built& built, const CardSeat& seat, size_t spare);
  ~Card() override;

  mqb::loader::Table& to_load() { return *to_load_; }
  void loaded() { to_load_.reset(); }

  std::span<const ListRow> lists() const override { return table_; }
  std::vector<ListWords> words(const ListKey& key) override;
  uint32_t record(const ListKey& key, uint32_t reach, l0::CmdList& into) override;
  PageTable page_table() override;
  uint32_t set_step(const ListKey& key, std::span<const StepRun> runs) override;
  StepRows step_rows(const ListKey& key, uint32_t run) override;
  void keep(std::span<const Kept> kept, std::vector<ListKey>& run) override;
  void path_lists(const ListKey& step, std::span<const StepRun> runs, std::vector<ListKey>& run) const override;
  void no_path(const ListKey& step, std::span<const StepRun> runs) override;

  void state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot,
                    std::vector<mqb::mnemosyne::CopyPiece>& out) override;
  void kv_pieces(uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load,
                 std::vector<mqb::mnemosyne::CopyPiece>& out) override;
  void page_pieces(uint32_t page, uint32_t rows, std::vector<mqb::mnemosyne::CopyPiece>& out) override;
  size_t state_bytes() const override;
  size_t kv_row_bytes() const override;
  uint64_t kv_key() const override;
  // A step's words name every row's position and request, so nothing on the card says where a request stands.
  void placed(uint32_t, uint32_t, uint32_t) override {}
  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override;

  Lends lends() const override {
    return {pool_->most_lent(), "the prompt pass's bf16 copies of weights"};
  }
  uint32_t lend_pages(uint32_t pages) override;
  void take_back(uint32_t pages) override;

  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override;
  mqb::speculation::Taps& taps() override { return *this; }
  Memory memory() const override {
    Memory m = dev_.held;
    if (s_.int8_pass) m.int8.push_back(Dims::kInt8Linears);
    return m;
  }

 private:
  // The decode lists' scratch, one for all of them: rows of the widest list, the attention's partials of 16.
  struct Scratch {
    void *h, *xq, *part, *qv, *g, *attn_acc, *attn_ms, *attn_out, *logits, *argmax_part, *sw_amax, *post_a, *post_ssa,
        *post_ssh, *post_mh, *post_mn;
  };
  // What a request's last step left for its keep: which step it was and its place.
  struct Stepped {
    uint64_t step = 0;
    uint32_t list = 0, pos = 0, row0 = 0, rows = 0;
    std::vector<uint32_t> pages;   // those of positions [pos, pos + rows), from pos's on
  };
  // The Keep list of a row count.
  struct Keeper {
    uint32_t list = 0, rows = 0;
    std::unique_ptr<mqb::blocks::PathMover> mover;
  };

  void make_scratch();
  void make_pool(uint32_t pages, size_t spare);
  void place_copies(size_t own);
  void note_segments();
  void record_rows(const ListRow& list, bool shared, const Launch& launch);

  // mqb::speculation::Taps
  mqb::speculation::TapRows rows() const override;
  bool here() const override { return s_.taps; }
  const void* step_taps(const ListKey& list) const override;
  uint32_t most_step_rows() const override { return most_rows(table_); }
  mqb::speculation::Embedding embedding() const override;
  mqb::speculation::Head head() const override;
  const CardSeat::Landing* landing(uint32_t rows) const override;
  uint32_t max_len() const override { return s_.max_len; }
  uint32_t requests() const override { return s_.requests; }

  Dims s_;
  Device dev_;
  std::vector<ListRow> table_;
  CardSeat::Landing land_{};   // the residual's all-reduce, 16 rows behind 16; null pointers on one card
  Weights w_;
  std::optional<mqb::loader::Table> to_load_;   // the lines over w_, until they are loaded

  std::vector<std::unique_ptr<l0::Mem>> scratch_mem_;
  Scratch b_{};
  std::unique_ptr<l0::Mem> ctrl_, ctrl_host_, tree_, tree_host_, best_host_;
  mqb::speculation::TappedSteps taps_;   // the rows a drafter reads
  std::unique_ptr<mqb::blocks::TopLogits> best_;   // a row's best ids on this card's columns, for a sampler
  StepRows more_{};            // a 32-row list's second half

  std::unique_ptr<l0::Mem> pages_, pages_host_;
  std::optional<mqb::mnemosyne::GrowingPool> pool_;      // the pages, and those it may borrow

  uint64_t steps_ = 0;
  std::vector<Stepped> stepped_;
  std::vector<Keeper> keepers_;
  std::vector<std::shared_ptr<const mqb::media_tower::Placed>> media_;
  std::unique_ptr<Prompt> prompt_;
};

}  // namespace model::muse
