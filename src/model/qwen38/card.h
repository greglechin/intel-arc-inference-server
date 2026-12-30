#pragma once
// Qwen3.8-27B's share of a card as the card engine asks it (model/model_family.h): the lists and their launches, the
// words of a step, what keeping rows needs, and where a chat's bytes lie.
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "model/model_family.h"
#include "model/qwen38/kept_paths.h"
#include "model/qwen38/lists.h"
#include "model/qwen38/prompt.h"
#include "model/qwen38/share.h"
#include "model/qwen38/taps.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/row_moves.h"
#include "mqb/speculation/chat_pieces.h"

namespace model::q38 {

// The best ids of a row: C candidates of the build's kernel, over this card's share of the head; "": none is built.
std::string best_variant(const Shape& shape);
// The lists of a copy, and the rows of the scratch they need (Shape::scratch_rows is not read).
Lists lists_for(const Shape& shape, uint32_t draft_most, bool coarse);
// Whether the head's 2-bit copy is held: a drafter's steps on one card.
bool holds_coarse(const Shape& shape);
// The card memory of such a share over `weights` bytes of them.
FamilyCard::Memory memory_of(const Shape& shape, const Lists& lists, size_t weights);
// The landings of the decode lists between the cards.
std::vector<LandingAsk> landings_of(const Shape& shape, const Lists& lists);

class Card final : public FamilyCard {
 public:
  Card(l0::Context& ctx, const Shape& shape, Lists lists, Weights weights, const CardSeat& seat);

  std::span<const ListRow> lists() const override { return lists_.rows; }
  std::vector<ListWords> words(const ListKey& key) override;
  uint32_t record(const ListKey& key, uint32_t reach, l0::CmdList& into) override;
  PageTable page_table() override;
  uint32_t set_step(const ListKey& key, std::span<const StepRun> runs) override;
  StepRows step_rows(const ListKey& key, uint32_t run) override;
  void stepped(const ListKey& key, bool ended) override;
  void keep(std::span<const Kept> kept, std::vector<ListKey>& run) override;
  void path_lists(const ListKey& step, std::span<const StepRun> runs, std::vector<ListKey>& run) const override;
  void no_path(const ListKey& step, std::span<const StepRun> runs) override;
  bool settled(uint32_t request) const override;
  void state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot,
                    std::vector<mqb::mnemosyne::CopyPiece>& out) override;
  void kv_pieces(uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load,
                 std::vector<mqb::mnemosyne::CopyPiece>& out) override;
  void page_pieces(uint32_t page, uint32_t rows, std::vector<mqb::mnemosyne::CopyPiece>& out) override;
  void restored(uint32_t request, uint32_t pos, std::span<const uint8_t> image) override;
  uint32_t kv_behind() const override { return s_.shape.step_head ? 1 : 0; }
  size_t state_bytes() const override;
  size_t kv_row_bytes() const override;
  uint64_t kv_key() const override;
  void placed(uint32_t request, uint32_t pos, uint32_t pending) override;
  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override;
  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override;
  mqb::speculation::Taps& taps() override { return taps_; }
  Memory memory() const override;

  // What the drafting head's lists and a block drafter read here.
  Share& share() { return s_; }
  const Share& share() const { return s_; }
  const ListForm& form(const ListKey& key) const { return lists_.form(key); }
  uint32_t step_rows() const { return lists_.step_rows; }
  // Where the other card's part of a sum lands for a list of `rows` rows; null: one card.
  const CardSeat::Landing* landing(uint32_t rows) const;
  // The folded row, one for the lists of every landing.
  void* folded_row() const { return landings_.back().own; }
  // What the recorder binds beside the share: the kernels, the word that says which head a step runs, the states a tree
  // goes back to, and what lies between the parts of a chain past 16 rows. Null: no list needs it.
  mqb::blocks::KernelSet& kernels() { return kernels_; }
  const void* head_choice() const { return coarse_->ptr(); }
  const l0::Mem* tree_states() const { return tree_states_.get(); }
  const l0::Mem* chain_state() const { return chain_state_.get(); }
  const l0::Mem* chain_conv() const { return chain_conv_.get(); }
  // The rows of hidden the drafting head's lists of several requests use, in MtpBuffers::hh: each request's own, a
  // step's rows, the head's inputs, the draft's chain.
  uint32_t hidden_row(uint32_t request) const { return request * (model::q38::DecodeScratchDims::kM + 1); }
  uint32_t saved_row() const { return hidden_row(s_.shape.requests); }
  uint8_t* hidden_at(uint32_t row) const { return s_.head->hh.as<uint8_t>() + size_t(row) * s_.shape.hidden_row(); }

 private:
  // A request's last step: which step of the card's, its list, where its rows lie, and what is kept of them.
  struct Stepped {
    uint64_t step = 0;
    ListKey list{};
    uint32_t pos = 0, row0 = 0, half = 0;      // half: the one its kept rows of before lie in (Control::gdn_pend)
    std::vector<uint8_t> path{};               // the kept rows of a tree, where they are no chain
    std::optional<std::pair<uint32_t, uint32_t>> hidden{};   // the kept hidden row and its place, rows of MtpBuffers::hh
  };
  void record_path(l0::CmdList& into);
  void record_ring(l0::CmdList& into);
  std::vector<mqb::speculation::CardRows> kv_tensors() const;
  void set_own(const ListKey& key, const StepRun& run);
  void set_rows(const ListKey& key, std::span<const StepRun> runs);
  uint32_t rows_of(const ListKey& key) const { return lists_.rows[key.list].rows; }
  mqb::blocks::RowMover& mover() { return kept_ ? kept_->moves() : *hidden_; }

  Lists lists_;
  Share s_;
  Prompt prompt_;
  Taps taps_;
  std::vector<CardSeat::Landing> landings_;
  mqb::blocks::BatchLayout layout_;                             // where a request's positions lie in the page table's
  std::unique_ptr<l0::Mem> coarse_;                         // u32: the head choice of the lists that read it
  std::unique_ptr<l0::Mem> tree_states_;                    // the states one request's draft tree goes back to
  std::unique_ptr<l0::Mem> chain_state_, chain_conv_;       // a chain past 16 rows: the state between its parts
  std::unique_ptr<KeptPaths> kept_;                // the kept paths of a list of trees
  std::unique_ptr<mqb::blocks::RowMover> hidden_;               // the kept hidden rows
  uint32_t hidden_kind_ = 0;
  std::optional<mqb::blocks::BestIds> best_;
  std::map<uint32_t, std::unique_ptr<l0::Mem>> best_rows_;  // by rows: their ids, then their values
  std::vector<Stepped> stepped_;                            // by request
  uint64_t steps_ = 0;
  mqb::blocks::KernelSet kernels_;
};

}  // namespace model::q38
