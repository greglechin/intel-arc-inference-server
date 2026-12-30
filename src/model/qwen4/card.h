#pragma once
// Qwen4-35B-A3B's and Qwen3.8-Flash-Next's share on card r of N (model/model_family.h). A request has buffers of its own;
// its Control (mqb/blocks/control.h) is the block of words its lists read and write, in card memory with the host's copy.
// The host's copies hold where every request stands between two steps, the rows a step kept and that the next list
// replays into the recurrent states among them (Control::gdn_pend).
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "model/model_family.h"
#include "model/qwen4/buffers.h"
#include "model/qwen4/copy.h"
#include "model/qwen4/lists.h"
#include "model/qwen4/pieces.h"
#include "mqb/blocks/control.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/media_tower/media.h"
#include "mqb/blocks/path_mover.h"
#include "mqb/blocks/top_logits.h"
#include "mqb/experts/experts.h"
#include "mqb/speculation/chat_pieces.h"

namespace model::qwen4 {

// The landings a copy asks for, in this order (ModelFamily::crossings): for each width of lists the mixers' partial
// sums and the experts', then the words of an int3 layer's rotation across the cut. A list of up to 4 rows, of up to
// 16, of 32 and of 64 rows each has its own, laid out for its rows.
struct Crossings {
  std::vector<uint32_t> widths;    // ascending; landing 2 i the mixers' at widths[i], 2 i + 1 the experts'
  bool rotation = false;           // the landing behind them
  uint32_t head = 0;               // the last, of so many rows (0: none): the MTP head's normed rows, for the other
                                   // cards' shares of the vocabulary; an event says they are there
  uint32_t at(uint32_t rows) const;   // the index in widths that takes a list of `rows` rows
  uint32_t rotation_at() const { return uint32_t(2 * widths.size()); }
  uint32_t head_at() const { return rotation_at() + (rotation ? 1 : 0); }
};
// They follow from the model, the requests and the cards alone, whatever the checkpoint's form.
Crossings crossings_of(const Qwen4ExpDesc& d, uint32_t requests, bool head, uint32_t cards);
CrossingAsk ask_of(const Qwen4ExpDesc& d, const Crossings& c);

// A Control in card memory with the host's copy: the one a request's or the head's buffers hold, or one of its own.
struct Words {
  Words(l0::Context& ctx, void* at)
      : mem(ctx, l0::MemKind::Host, sizeof(mqb::blocks::Control)), host(mem.as<mqb::blocks::Control>()), card(at) {
    std::memset(static_cast<void*>(host), 0, sizeof(mqb::blocks::Control));
  }
  explicit Words(l0::Context& ctx) : Words(ctx, nullptr) {
    own.emplace(ctx, l0::MemKind::Device, sizeof(mqb::blocks::Control));
    card = own->ptr();
  }
  ListWords range() const { return {card, host, sizeof(mqb::blocks::Control)}; }
  mqb::blocks::Control* operator->() const { return host; }
  l0::Mem mem;
  std::optional<l0::Mem> own;
  mqb::blocks::Control* host;
  void* card;
};

class Units;
class Tapped;

class Card final : public FamilyCard {
 public:
  Card(l0::Context& ctx, std::shared_ptr<Copy> copy, const CardSeat& seat);
  ~Card() override;

  std::span<const ListRow> lists() const override { return model().lists.rows; }
  std::vector<ListWords> words(const ListKey& key) override;
  uint32_t record(const ListKey& key, uint32_t reach, l0::CmdList& into) override;
  PageTable page_table() override;

  uint32_t set_step(const ListKey& key, std::span<const StepRun> runs) override;
  StepRows step_rows(const ListKey& key, uint32_t run) override;
  void fed(const ListKey& key, std::span<const StepRun> runs) override;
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
  void saved(uint32_t request, uint32_t pos, std::span<uint8_t> image) override;
  void restored(uint32_t request, uint32_t pos, std::span<const uint8_t> image) override;
  uint32_t kv_behind() const override { return model().head ? 1 : 0; }
  size_t state_bytes() const override;
  size_t kv_row_bytes() const override;
  uint64_t kv_key() const override;
  void placed(uint32_t request, uint32_t pos, uint32_t pending) override;
  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override;

  Lends lends() const override;
  uint32_t lend_pages(uint32_t pages) override;
  void take_back(uint32_t pages) override;
  bool wants_idle() const override { return experts_ && experts_->waits(); }
  void idle() override { experts_->settle(); }

  bool prompt_grouped() const override;
  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override;
  mqb::speculation::Taps& taps() override;
  Memory memory() const override;

  // --- what the prompt units and the taps read of the share ---------------------------------------------------------
  // One request's part of the card.
  struct Request {
    Request(l0::Context& ctx, const Qwen4ExpDesc& card, const Qwen4ExpDesc& one, uint32_t max_len, uint32_t rows,
            bool head, bool other_half);
    Qwen4ExpBuffers buffers;
    Words control;
    // the MTP head, on the card that holds it; the other cards' draft words
    std::unique_ptr<Qwen4ExpMtpBuffers> head;
    std::optional<Words> head_control, draft_control;
    // the words of the Keep list that writes a wide form's ring slots, the model's and the head's
    Words ring_control;
    // of a step of draft trees: the rows its kept path moves in this request's buffers, the taps and the pool (null: no
    // list takes trees); where the run began in its list, its pages from its position on, and the steps so far
    std::unique_ptr<mqb::blocks::PathMover> paths;
    uint32_t row0 = 0;
    std::vector<uint32_t> pages;
    uint64_t steps = 0;
    std::optional<Words> head_ring_control;
    // the last step: the ids its rows read (the padding among them) and the half its pending rows lay in before it
    std::array<uint32_t, kWideRows> ids{};
    uint32_t parity = 0;
    std::shared_ptr<const mqb::media_tower::Placed> media;
  };
  const Model& model() const { return copy_->model; }
  Copy& copy() { return *copy_; }
  l0::Context& context() { return ctx_; }
  uint32_t rank() const { return seat_.rank; }
  uint32_t cards() const { return seat_.cards; }
  const Qwen4ExpDesc& one() const { return copy_->loaded.desc; }
  const Qwen4ExpDesc& desc() const { return desc_; }                      // the card's halves
  Q4DevicePart& part() { return copy_->loaded.parts[rank()]; }
  bool has_head() const { return model().head && rank() + 1 == cards(); }   // the MTP head lies here
  bool has_taps() const { return model().taps && rank() == 0; }
  Request& request(uint32_t r) { return *requests_.at(r); }
  const Request& request(uint32_t r) const { return *requests_.at(r); }
  Qwen4ExpPool& pool() { return *pool_; }
  const mqb::speculation::TappedSteps& step_taps() const { return step_taps_; }
  const Crossings& crossings() const { return cross_; }
  void* event(uint32_t n) const { return n < events_.size() ? events_[n] : nullptr; }
  // The experts in host memory (null: the card's experts have no table to be read through).
  mqb::experts::Experts* experts() { return experts_.get(); }
  // The request's buffers hold its own state from here on, no list of the copy running.
  void claim(uint32_t request);
  SnapBase tensors(uint32_t request) const;
  const CardSeat::Landing& landing(uint32_t i) const { return landings_.at(i); }
  // The rows of a step over several requests; the 16 are those a drafting layer over several runs on too.
  Qwen4ExpBuffers& stage(uint32_t rows) { return stage_of(rows).buffers; }
  Words& stage_control(uint32_t rows) { return stage_of(rows).control; }
  mqb::blocks::KernelSet& kernels() { return kernels_; }
  // A list of draft trees: the table of its rows, and the recurrent states behind each of them.
  const l0::Mem* tree() const { return tree_ ? &*tree_ : nullptr; }
  const l0::Mem* tree_states() const { return tree_states_ ? &*tree_states_ : nullptr; }

 private:
  std::vector<mqb::speculation::CardRows> kv_tensors() const;
  // A row stage: the buffers and the Control of the launches that run once over every row of several requests.
  struct Stage {
    Stage(l0::Context& ctx, const Qwen4ExpDesc& card, const Qwen4ExpDesc& one, uint32_t max_len, uint32_t rows, bool head);
    uint32_t rows;
    Qwen4ExpBuffers buffers;
    Words control;
  };
  // A step that was set and has not ended.
  struct Out {
    ListKey key;
    std::vector<uint32_t> stepping;
    struct Idle {
      uint32_t request, n_active, pending, head_active;
    };
    std::vector<Idle> idle;   // the bound requests without rows, their words as they were
  };
  Stage& stage_of(uint32_t rows);
  void set_own(const ListKey& key, const StepRun& run);
  void set_tree(const ListKey& key, std::span<const StepRun> runs);
  void bind_paths(uint32_t request);
  void set_shared(const ListKey& key, std::span<const StepRun> runs, Out& out);
  void set_head(Request& q, uint32_t pos, uint32_t rows);
  void check(const ListKey& key, std::span<const StepRun> runs) const;
  uint32_t* best_rows(const ListKey& key);

  l0::Context& ctx_;
  std::shared_ptr<Copy> copy_;
  CardSeat seat_;
  std::vector<CardSeat::Landing> landings_;
  std::vector<std::vector<void*>> landing_ends_;   // the landings' pointers, which the seat only lends
  std::vector<void*> events_;
  Qwen4ExpDesc desc_;
  Crossings cross_;
  std::unique_ptr<Qwen4ExpPool> pool_;
  std::vector<uint32_t> table_;                             // the pages' table as the host holds it
  std::vector<std::unique_ptr<Request>> requests_;
  std::vector<std::unique_ptr<Stage>> stages_;
  mqb::speculation::TappedSteps step_taps_;
  // lists of draft trees: the table of a list's rows on the card and as the host writes it, the states behind them
  std::optional<l0::Mem> tree_, tree_host_, tree_states_;
  std::vector<Out> out_;
  std::unique_ptr<mqb::experts::Experts> experts_;
  std::unique_ptr<mqb::blocks::TopLogits> best_;   // the candidates' kernels (null: not built at this share of the head)
  // host: the candidates of a Best list, u32 [rows][C] ids, then their logits, by its rows and where its step's logits
  // lie (a request's own buffers; kMostRequests: a row stage)
  std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<l0::Mem>> best_rows_;
  mqb::blocks::KernelSet kernels_{ctx_, false};
  std::unique_ptr<Units> units_;
  std::unique_ptr<Tapped> tapped_;
};

}  // namespace model::qwen4
