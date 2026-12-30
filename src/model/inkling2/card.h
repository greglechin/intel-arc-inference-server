#pragma once
// Inkling 2 Mini's share on card r of N, as the card engine asks it (model::FamilyCard): which lists it can record,
// the words they read and write, what keeping a step's rows runs, and where a chat's bytes lie.
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "model/inkling2/decode.h"
#include "model/inkling2/lists.h"
#include "model/inkling2/share.h"
#include "model/inkling2/taps.h"
#include "model/model_family.h"
#include "mqb/blocks/path_mover.h"
#include "mqb/media_tower/media.h"

namespace model::inkling2 {

class Units;

class Card final : public FamilyCard {
 public:
  Card(l0::Context& ctx, const D& desc, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const CopyAsk& ask,
       const CardSeat& seat);
  ~Card() override;
  // The weights are loaded by share().to_load(), then loaded().
  Share& share() { return share_; }
  void loaded() { share_.loaded(); }

  std::span<const ListRow> lists() const override { return lists_.rows; }
  std::vector<ListWords> words(const ListKey& key) override;
  uint32_t record(const ListKey& key, uint32_t reach, l0::CmdList& into) override;
  PageTable page_table() override;
  uint32_t set_step(const ListKey& key, std::span<const StepRun> runs) override;
  StepRows step_rows(const ListKey& key, uint32_t run) override;
  void shape_logits(std::span<float> row) const override;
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
  void placed(uint32_t request, uint32_t pos, uint32_t pending) override;
  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override;
  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override;
  mqb::speculation::Taps& taps() override { return taps_; }
  Memory memory() const override { return share_.size.memory(); }

 private:
  const ListRow& row(const ListKey& key) const { return lists_.rows.at(key.list); }
  bool own_rows(const ListRow& r) const;   // a request's own list that reads its rows as a table's
  void write_rows(mqb::blocks::BatchRow* to, const StepRun& run) const;

  const bool deterministic_;
  Share share_;
  const Lists lists_;
  Decode decode_;
  TapsOf taps_;
  std::vector<std::shared_ptr<const mqb::media_tower::Placed>> media_;   // a request's image rows
  std::unique_ptr<Units> units_;
  Buffer best_host_;
  std::unique_ptr<mqb::blocks::PathMover> mover_;   // the kept paths of a step of draft trees; null: no such lists
  std::vector<std::vector<uint32_t>> pages_;    // ... and each request's pages in it, from its position's on
  uint64_t rows_step_ = 0, keep_step_ = 0;   // the row steps so far, and the one KeepWords holds
};

}  // namespace model::inkling2
