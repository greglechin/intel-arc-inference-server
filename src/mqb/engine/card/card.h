#pragma once
// The card engine: a model's share on card r of N as the conductor drives it. Written once for every model. It
// owns what is the same in all of them: the lists a card records and when (lists.cc), a step's host half before
// and after its lists run (step.cc), what a request keeps and what rides in front of the next submission
// (keep.cc), a chat's place, pages and bytes (chat.cc). What is the model's it asks its share (model::FamilyCard):
// data in, data out. It submits nothing and waits for nothing but its own immediate copies while the card is idle:
// every submission, wait and failure is the conductor's.
#include <cstdint>
#include <functional>
#include <inplace_vector>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/launches.h"
#include "l0/memory.h"
#include "model/model_family.h"
#include "mqb/engine/call.h"
#include "mqb/media_tower/media.h"

namespace mqb::speculation {
class SpeculationEngine;
}

namespace mqb::engine::card {

// What a call puts on one card, as one submission: `lists` in the order they run (what waits in front, then the
// call's own, then what reads its rows), and `behind`: lists submitted right behind it that nothing but the next
// submission's order waits for.
struct Work {
  static constexpr size_t kMost = 24;
  std::inplace_vector<ze_command_list_handle_t, kMost> lists;
  std::inplace_vector<ze_command_list_handle_t, 8> behind;
  // Requests whose rows the lists in front store, beside the call's own: they lose their state with the call.
  std::inplace_vector<uint32_t, model::kMostRequests> also;
};

// A step as the rounds name it: the row of the model's table, the runs in rising order of their requests, and
// whether the rows' best ids are read with it (the table's Best list of that many rows rides behind).
struct Step {
  uint32_t list = 0;
  std::span<const Run> runs{};
  bool best = false;
};

class Card {
 public:
  // `share`: the model's share on this card, which outlives the card engine. `ask`: what the copy holds.
  Card(l0::Context& ctx, model::FamilyCard& share, const model::CardSeat& seat, const model::CopyAsk& ask);
  // The copy's drafters (null: none): their lists in front of this card's next submission and right behind a
  // step, and their launches inside the model's lists that keep rows.
  void drafters(speculation::SpeculationEngine* drafters) { drafts_ = drafters; }
  Card(const Card&) = delete("owns the card's recorded lists");
  Card& operator=(const Card&) = delete("owns the card's recorded lists");

  // The copy's pool and copier, handed in once before any call; pool_card() is this card's part of the pool.
  void bind(mnemosyne::MQBMnemosyne& pool, mnemosyne::MQBCopier& copier);
  mnemosyne::MQBMnemosyne::Card pool_card();
  std::unique_ptr<mnemosyne::CopyList> copy_list(mnemosyne::MQBCopier::Kind kind);
  // The card memory the card engine itself takes beside a share whose plan is `plan`, for a start's sum: the
  // allocation the rows of a K/V buffer past a strided copy's reach pass through.
  static constexpr size_t kSliceBytes = size_t(16) << 20;
  static size_t own_bytes(const model::FamilyCard::Memory& plan) { return plan.kv > mnemosyne::kCopyRowsReach ? kSliceBytes : 0; }

  // The model's table, and the lists recorded when the copy is made.
  std::span<const model::ListRow> table() const { return table_; }
  // Whether a step may take list `list` with the drafters that are loaded: one that reads the model's taps needs them.
  bool drafts_on(uint32_t list) const;
  void record_start();
  // A drafter was loaded or unloaded: every list is recorded again at its next use (the ones that write taps
  // change, and a model's share alone knows which those are).
  void retap();

  // --- a profile ----------------------------------------------------------------------------------------------
  // Every list of the model's is recorded again at its next use, with an event a launch (`on`), or without.
  void profile(bool on);
  // The lists that ran since the last ask, each with its launches' labels and times of its last run; asked once
  // those calls have ended. Valid until the next call that records or runs a list.
  struct Ran {
    model::ListKey key;
    const l0::Launches* launches = nullptr;
  };
  std::vector<Ran> ran();

  // --- a step: begin, the conductor's submit, submitted, its wait and join, end -----------------------------
  // The host half before the submit: the step is checked against the table's row, every run's pages are taken
  // before anything is written, the words are written, the list is recorded where it is not yet. A throw changes
  // nothing on this card.
  Work begin(const Step& step);
  // Right behind the submit, on the thread that made it.
  void submitted();
  // Where the step's ids lie on this card, for the join of the cards'; null rows: no step.
  Candidates found() const;
  // Once a call's lists have ended and the ids are joined (`ended`), or have failed: the step's ids into the
  // requests' records, and the model is told of the Settle list that ran.
  void end(bool ended);
  // The ids of a request's rows of its last step, the pending id's row first, and its first row in the list.
  std::span<const uint32_t> ids(uint32_t request) const { return reqs_.at(request).ids; }
  uint32_t row0(uint32_t request) const { return reqs_.at(request).row0; }
  // The list of a request's last step and its position before it.
  const model::ListKey& list(uint32_t request) const { return reqs_.at(request).list; }
  uint32_t base(uint32_t request) const { return reqs_.at(request).base; }
  // The step between begin() and end(): its list and its runs with their first rows.
  const model::ListKey& step_key() const { return began_.key; }
  std::span<const model::StepRun> step_runs() const { return began_.runs; }
  // The rows' best ids of the step that asked for them, once its lists have ended: best first, with what the card
  // ranks them by; the ids count from the copy's first column. No rows: the step asked for none.
  Candidates best();
  // Where the head of a request's prompt leaves its id on this card: the first row of the request's list of one
  // row (a prompt unit writes there).
  Candidates head(uint32_t request);
  // ... and that row's logits as this card holds them, as read_rows() gives a step's. `held`: a submission waits at the
  // gate on the compute engine.
  void read_head(uint32_t request, float* host, size_t width, bool held);
  // The requests' page table as the pool changed it, on the card before lists that read it are recorded or run.
  void sync_tables() { tables_to_card(); }

  // --- what a request keeps ----------------------------------------------------------------------------------
  // Host work only: the model's words for the keeps, the positions and pending ids. What it must run rides in front
  // of the card's next submission.
  void keep(std::span<const Keep> keeps);
  // What waits in front of the next submission, for a call that has no list of its own (before a state is read):
  // the Keep lists that may ride, the drafters' lists, and `request`'s Settle list where its state is not settled.
  // Empty: nothing to run.
  Work settle(uint32_t request);
  // The Keep lists that wait, for a call of another component's lists over the last step's rows or states: they ride
  // in front of those.
  void keeps(Work& work);
  // For what waits at the gate behind the step that has begun: the model's Keep lists that put a kept branch of it in
  // order, in front of the draft that reads its rows (model::FamilyCard::path_lists), appended to `held`. paths_held():
  // they wait there, and a keep of that step names them no more. gate_opens(): right before the gate does.
  void hold_paths(std::vector<ze_command_list_handle_t>& held);
  bool paths_held() const { return !held_paths_.empty(); }
  void gate_opens();
  // After a failed call, once every list has ended: these requests' steps are dropped and their state is lost.
  void forget(std::span<const uint32_t> requests);

  // --- a chat -------------------------------------------------------------------------------------------------
  uint32_t pos(uint32_t request) const { return reqs_.at(request).pos; }
  uint32_t pending(uint32_t request) const { return reqs_.at(request).pending; }
  void set_pending(uint32_t request, uint32_t id);
  void reset(uint32_t request);
  void media(uint32_t request, std::shared_ptr<const media_tower::Placed> rows);
  const media_tower::Placed* media(uint32_t request) const { return media_.at(request).get(); }
  // A prompt left the request at `pos` with `pending` next.
  void prompted(uint32_t request, uint32_t pos, uint32_t pending);
  bool take_pages(uint32_t request, uint32_t upto);
  // What the model's share on this card lends the pool: the most pages in all, a loan, and its return.
  uint32_t lends() const { return share_.lends().pages; }
  uint32_t lend_pages(uint32_t pages) { return share_.lend_pages(pages); }
  void take_back(uint32_t pages) { share_.take_back(pages); }
  // The pages of the `ahead` positions from the request's own on, for a call `what`; throws where the pool has none.
  void need_pages(uint32_t request, uint32_t ahead, const char* what);
  void keep_pages(uint32_t request, uint32_t upto);
  bool share_page(uint32_t request, uint32_t index, uint32_t from);
  size_t state_bytes() const { return share_.state_bytes(); }
  size_t kv_bytes(uint32_t positions) const { return share_.kv_row_bytes() * positions; }
  // `pos`: where the request stands in the image (a save: its position; a restore: the image's). `snapshot`: the
  // state as the last prompt call kept it at its snapshot point `pos`.
  void state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot, std::vector<mnemosyne::CopyPiece>& out);
  void kv_pieces(uint32_t request, uint32_t begin, uint32_t end, bool load, std::vector<mnemosyne::CopyPiece>& out);
  // The host half once a save's copies of the request's state have ended, and once a restore's have: the restore
  // leaves the request at `pos`.
  void saved(uint32_t request, uint32_t pos, std::span<uint8_t> image);
  // A restore's copies start: the request stands at `pos`, and its pages are asked for as from there; restored()
  // once they have ended.
  void restoring(uint32_t request, uint32_t pos);
  void restored(uint32_t request, uint32_t pos, std::span<const uint8_t> image);

  // Rows [row0, row0 + n) of the last step's list as this card holds them: `host` is n whole logits rows of
  // `width` floats and the card writes its columns of each (a card that holds the head whole writes them all,
  // as card 0 alone).
  void read_rows(uint32_t row0, uint32_t n, float* host, size_t width);
  // Logits as a sampler sees them, in place (model::FamilyCard::shape_logits): read_rows() gives them so.
  void shape_logits(std::span<float> logits) const { share_.shape_logits(logits); }

  // A submission waits at the gate, and the compute engine with it: what the pool asks of this card's pages is put
  // off until engine_free(), which runs it in its order. Held lists read none of it.
  void engine_waits() { engine_waits_ = true; }
  void engine_free();
  // Host work of the model's that needs the copy's cards idle, a held draft ended first.
  bool wants_idle() const { return share_.wants_idle(); }
  void idle() { share_.idle(); }

  uint32_t requests() const { return uint32_t(reqs_.size()); }
  l0::Context& context() { return ctx_; }

 private:
  struct Recorded {
    model::ListKey key;
    std::unique_ptr<l0::Launches> launches;   // a profile's; it goes after the list
    std::optional<l0::CmdList> list;
    bool held = false;    // for the gate: a recording of its own, as the same list may ride in front of that step
    uint32_t reach = 0;   // the position its recording holds for
    bool ran = false;     // since ran() was asked
    uint64_t used = 0;
  };
  struct Request {
    uint32_t pos = 0, pending = 0;
    // its last step: `stepped` until its next step begins or its state is replaced; `kept` once it kept rows of it
    // (a second keep of the same step replaces the first); `base`: its position before the step
    bool stepped = false, kept = false;
    uint64_t step = 0;   // its number (steps_)
    model::ListKey list;
    uint32_t row0 = 0, had = 0, base = 0;
    std::vector<uint32_t> ids;
  };
  // A Keep list that waits to ride. `whole` (its key names no request): it covers every run of step number `step`, and rides once
  // each of them is kept or dropped. Else it is one request's, and that request's next keep of the same step
  // replaces it.
  struct Waiting {
    model::ListKey key;
    uint64_t step = 0;
    bool whole = false;
  };
  // The step between begin() and end().
  struct Began {
    bool on = false;
    model::ListKey key;
    std::vector<model::StepRun> runs;
    std::vector<model::StepRows> found;   // a run's answers (a bound list), or the list's
    std::vector<Candidates> chain;
  };

  model::ListKey key_of(uint32_t list, std::span<const Run> runs) const;
  model::ListKey head_key(uint32_t request) const;
  uint32_t place(const model::ListKey& key, uint32_t request) const;
  Recorded& take(const model::ListKey& key, uint32_t reach, bool held = false);
  void record(Recorded& r, uint32_t reach);
  void front(Work& work);
  void push(Work& work, ze_command_list_handle_t list) const;
  void tables_to_card();
  void on_pages(std::function<void()> work);
  void told(std::span<const model::Kept> kept);
  bool open(uint32_t request) const { return reqs_[request].stepped && !reqs_[request].kept; }
  // Where row `row` of the last step's list lies: its block of answers and the row's index there.
  std::pair<const model::StepRows*, uint32_t> locate(uint32_t row) const;
  uint32_t find(model::ListRole role, uint32_t rows, uint32_t kept = 0) const;
  std::span<const uint32_t> pages_from(uint32_t request, uint32_t pos) const;

  l0::Context& ctx_;
  model::FamilyCard& share_;
  model::CardSeat seat_;
  model::CopyAsk ask_;
  speculation::SpeculationEngine* drafts_ = nullptr;
  std::vector<model::ListRow> table_;
  model::PageTable pages_;
  bool pages_dirty_ = false;
  l0::CmdList now_;   // immediate, on the compute engine: the card's own copies while nothing waits at the gate
  bool engine_waits_ = false;
  std::vector<std::function<void()>> put_off_;   // the pool's zeros and copies meanwhile
  std::optional<l0::CmdList> beside_;   // on the copy engine: a step's rows read while a held submission waits
  std::optional<l0::CmdList> head_row_;   // on the compute engine: a prompt's last row beside the copies of its states
  std::unique_ptr<l0::Mem> slices_{};   // what rows past a strided copy's reach pass through
  std::vector<std::unique_ptr<Recorded>> lists_;
  uint64_t clock_ = 0;
  bool profile_ = false;
  std::vector<Request> reqs_;
  std::vector<std::shared_ptr<const media_tower::Placed>> media_;   // by request
  std::vector<Waiting> waiting_;
  std::vector<model::ListKey> held_paths_;   // the Keep lists at the gate, for step number held_step_
  uint64_t held_step_ = 0;
  uint64_t steps_ = 0;   // the steps that ended so far
  mnemosyne::MQBMnemosyne* pool_ = nullptr;
  Began began_;
  std::optional<model::ListKey> settling_;   // the Settle list between settle() and end()
  std::optional<model::ListKey> best_;       // the last step's Best list
  bool best_based_ = false;                  // its ids count from the copy's first column already
  std::vector<l0::CmdList*> drafts_lists_;
  std::vector<uint32_t> drafts_also_;
  std::vector<model::ListKey> keys_;
};

}  // namespace mqb::engine::card
