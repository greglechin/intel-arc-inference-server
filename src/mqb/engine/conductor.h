#pragma once
// The conductor of one copy of a model on its cards: every submission, wait, join and failure, written once. It
// drives one card engine a card (mqb/engine/card/card.h) and knows no model. A call is: every card's host half,
// every card's lists as one submission (card 0 on the calling thread, each further card on a thread of its own),
// one bounded wait a card, the crossings' failure words, the join of the cards' ids, every card's host half behind.
// A call that fails takes its requests' state; the others go on once the cards are idle and the crossings start
// from zero.
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/fence.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "mqb/engine/call.h"
#include "mqb/engine/card/card.h"
#include "mqb/engine/copy_seats.h"
#include "mqb/engine/side_thread.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace mqb::engine {

class Conductor {
 public:
  static constexpr uint32_t kMostCards = 8;
  // The copy's memory: the K/V pages of its requests.
  struct Memory {
    uint32_t requests = 1, pages = 0, max_pages = 0;
    uint32_t loan = 8;    // the pages of one loan from the model
  };
  // `seats`: the decode crossings between the cards, which outlive the conductor.
  Conductor(std::span<l0::Context* const> ctx, std::vector<std::unique_ptr<card::Card>> cards, CopySeats& seats,
            const Memory& memory);
  ~Conductor();
  Conductor(const Conductor&) = delete("owns the cards' queues");
  Conductor& operator=(const Conductor&) = delete("owns the cards' queues");

  uint32_t cards() const { return uint32_t(cards_.size()); }
  uint32_t requests() const { return requests_; }
  card::Card& card(uint32_t r) { return *cards_.at(r)->engine; }
  mnemosyne::MQBMnemosyne& pool() { return *pool_; }
  mnemosyne::MQBCopier& copier() { return *copier_; }
  CopySeats& seats() { return seats_; }
  // The copy's drafters (null: none), once they exist: told of every step, of what its requests keep, of a reset,
  // and asked for their part of a chat's bytes.
  void drafters(speculation::SpeculationEngine* drafters);

  // One step in the list `list` of the model's table over the runs' rows: the id the model writes behind every row,
  // run after run, valid until the next step. `best`: the rows' best ids are read with it.
  std::span<const uint32_t> step(uint32_t list, std::span<const Run> runs, bool best = false);
  // Card memory that is written once, compared with what was written (l0/written_once.h), where the program asks for it:
  // at the start, when the copy goes, and behind every n-th prompt call where it says so. A difference ends the process
  // (common/card_fault.h) with a line that names the memory and the prompt calls it was damaged between
  void memory_check();
  void prompt_call(std::string said);   // behind each one, while the check is on: its rows in words
  // What each request keeps of its last step. What the model and the drafters must run for it rides in front of
  // the next submission, the model's lists first. A second keep of the same step with fewer rows replaces the
  // first as long as nothing was submitted in between.
  void keep(std::span<const Keep> keeps);
  // Before a request's state is read (a save, a prompt call): what waits in front of the next submission runs now.
  // Nothing is submitted where nothing waits and the request was settled since the last call that could change it.
  void settle(uint32_t request);
  // Rows [row0, row0 + n) of the last step, whole: `host` is n rows of `width` floats.
  void read_rows(uint32_t row0, uint32_t n, float* host, size_t width);

  uint32_t pos(uint32_t request) const { return cards_[0]->engine->pos(request); }
  uint32_t pending(uint32_t request) const { return cards_[0]->engine->pending(request); }
  void set_pending(uint32_t request, uint32_t id);
  // A request whose state a failed call took, until it is reset or restored.
  bool lost(uint32_t request) const { return request < lost_.size() && lost_[request]; }
  void reset(uint32_t request);
  // A request's pages up to `upto`; false, and nothing changed, where the pool cannot cover them (with
  // borrows_itself(): not even with every loan the model gives).
  bool take_pages(uint32_t request, uint32_t upto);
  void keep_pages(uint32_t request, uint32_t upto) { cards_[0]->engine->keep_pages(request, upto); }
  bool share_page(uint32_t request, uint32_t index, uint32_t from) {
    return cards_[0]->engine->share_page(request, index, from);
  }

  // The pool grows into card memory the model can do without (FamilyCard::lend_pages) and gives it back: a loan
  // is the same pages on every card, the least any card gave. borrow_pages(): one more loan of at most `loan`
  // pages while the model has some left; false: none. give_back_pages(): the last loan goes back where no request
  // holds a page of it; false: one does, or nothing is borrowed. pages_in_last(): the pages a request holds of the
  // last loan, which a server moves away before it gives back. Who borrows when is the caller's: a server's
  // scheduler, or with borrows_itself() the pool, which then takes a loan before it refuses a request its pages.
  bool borrow_pages();
  bool give_back_pages();
  uint32_t pages_in_last(uint32_t request) const;
  uint32_t loans() const { return uint32_t(borrowed_.size()); }
  void borrows_itself();

  // A chat's state and K/V rows to host memory and back: the copies run beside the next work (MQBCopier).
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t positions) const;
  void save_state(uint32_t request, void* host);
  // The state a prompt call kept at its snapshot point `at` (the model names that point's image or its rows as
  // they still lie): no step rewrites it, so no call of the request waits for the save.
  void save_snapshot(uint32_t request, uint32_t at, void* host);
  // The request's next snapshot point has no image (`in_place`): save_snapshot reads the state where it lives, and
  // the request's next call waits for that save as for a save of its state.
  void snapshot_in_place(uint32_t request, bool in_place) { in_place_.at(request) = in_place; }
  void load_state(uint32_t request, const void* host, uint32_t pos);
  void save_kv(uint32_t request, uint32_t begin, uint32_t end, void* host);
  void load_kv(uint32_t request, uint32_t begin, uint32_t end, const void* host);

  // One submission of every card's lists: `lists(card)` are appended in order, waited for within the step's bound,
  // the crossings' failure words read. A failure takes `takes`' state and throws. What the drafters and the prompt
  // pass submit goes through here too.
  using Lists = std::function<void(uint32_t card, std::vector<ze_command_list_handle_t>& lists)>;
  void submit(std::span<const uint32_t> takes, const Lists& lists, const char* what);
  // A whole call of another component's lists (a drafter's pass): the cards idle of a failed call, the requests
  // checked, then submit().
  // `found`: where each card left candidates, joined and written back to every card once the lists have ended.
  // `ahead`: the positions from each request's own on whose K/V rows the lists write; their pages are taken first.
  using Found = std::function<Candidates(uint32_t card)>;
  void call(std::span<const uint32_t> requests, const Lists& lists, const char* what, const Found& found = {},
            uint32_t ahead = 0);
  // A submission held behind the step that is submitted next: its lists are asked for when that step submits and
  // wait on each card at a gate behind the step's lists. held(): it is on the cards (a step whose cards took no
  // list of it leaves nothing there). open(): the gate opens. end_held(): waited for within the bound, the failure
  // words read; a failure takes `requests`' state. Any other call ends a held submission first.
  void hold(std::span<const uint32_t> requests, Lists lists, Found found = {});
  bool held() const { return held_at_ == Held::Shut || held_at_ == Held::Runs; }
  // Whether the gate is shut with the lists behind it that put a kept branch of that step in order.
  bool paths_held() const { return held_at_ == Held::Shut && cards_[0]->engine->paths_held(); }
  void open();
  void end_held();
  // An immediate list of a card, for copies and fills while none of its lists run.
  l0::CmdList& now(uint32_t card) { return cards_.at(card)->now; }
  // A request loses its state without a failed call of the conductor's own (a prompt call that failed).
  void lose(uint32_t request);
  // A prompt left the request at `pos`; set_pending() names its first id.
  void prompted(uint32_t request, uint32_t pos);
  // The last step's best ids, joined: `width` a row, row after row of the list, with their values.
  struct Best {
    uint32_t rows = 0, width = 0;
    const uint32_t* ids = nullptr;
    const float* values = nullptr;
  };
  Best best();
  // The first id of a request whose prompt's head has ended on every card, joined and made its pending id.
  uint32_t joined_head(uint32_t request);
  // The whole row of that head, for a request that samples its first id: `width` floats.
  void read_head(uint32_t request, float* host, size_t width);
  // The cards' candidates joined into the copy's, row by row, and written to every card: cards that hold them whole
  // must agree; shares are merged (a real id before none, the larger value, the lower id). `h`: one a card, with
  // their further blocks. The first id of every row is appended to `ids`.
  void join(std::span<Candidates> h, std::vector<uint32_t>& ids, const char* what);
  // The cards idle, a failed call put right: before work that may only be done so.
  void idle();
  // Every card's lists of the model's with an event a launch from their next use on (`on`), or without: between two
  // steps. What they took is card(r).ran()'s after each.
  void profile(bool on);
  // The bound of a call's wait on a card.
  void set_bounds_ms(uint32_t step_ms) { step_ns_ = uint64_t(step_ms) * 1000000ull; }
  uint64_t step_ns() const { return step_ns_; }
  [[noreturn]] void fail(const std::string& what);

 private:
  // memory_check()'s: the last prompt call, the steps since, the calls so far and those at the last check
  std::string last_prompt_ = "none";
  uint64_t steps_since_ = 0, prompt_calls_ = 0, checked_ = 0;
  bool memory_told_ = false;
  struct Seat {
    Seat(l0::Context& c, std::unique_ptr<card::Card> e)
        : engine(std::move(e)), queue(c), fence(queue), held_fence(queue), now(l0::CmdList::immediate(c)) {}
    std::unique_ptr<card::Card> engine;
    l0::Queue queue;
    l0::Fence fence, held_fence;
    l0::CmdList now;
    bool pending = false, held_pending = false;   // a submission nobody has waited for
    std::vector<ze_command_list_handle_t> lists, behind, held, paths;
  };
  template <class F>
  void each(F&& f);
  void mark_failed();
  void restart();
  void begin_call(std::span<const uint32_t> requests);

  std::vector<std::unique_ptr<Seat>> cards_;
  std::vector<std::unique_ptr<SideThread>> side_;   // card r's submit, r >= 1, runs on side_[r - 1]
  CopySeats& seats_;
  speculation::SpeculationEngine* drafters_ = nullptr;
  std::unique_ptr<mnemosyne::MQBMnemosyne> pool_;
  std::unique_ptr<mnemosyne::MQBCopier> copier_;
  uint32_t requests_ = 1;
  uint64_t step_ns_ = 30000000000ull;
  std::vector<uint32_t> ids_;       // the last step's joined ids
  std::vector<uint32_t> call_;      // the requests of the call that runs: they lose their state if it fails
  std::vector<uint32_t> failed_;    // those of the failed call, until the restart
  std::vector<uint8_t> lost_;       // by request
  std::vector<uint8_t> in_place_;   // by request: snapshot_in_place
  std::vector<uint32_t> settled_;   // the requests settled since the last call that could change a state
  bool broken_ = false;             // a call failed: the crossings are out of step until the restart
  std::vector<mnemosyne::CopyPiece> pieces_;
  uint32_t loan_ = 8;
  bool borrows_itself_ = false;
  std::vector<uint32_t> borrowed_;   // the loans, in the order they were taken
  enum class Held : uint8_t { None, Asked, Shut, Runs };
  Held held_at_ = Held::None;
  Lists held_lists_;
  Found held_found_;
  std::vector<uint32_t> held_requests_;
  std::unique_ptr<l0::Gate> gate_;
  std::vector<uint32_t> best_ids_;
  std::vector<float> best_values_;
};

}  // namespace mqb::engine
