#pragma once
// What differs from checkpoint to checkpoint in the block drafter: the launches of its layers on one card, and its
// values as data. Everything else is written once in drafter.cc: the passes, their stages and tables, the readbacks,
// the join of the cards' candidates and the walk over them, a chat's rings, the kept rows, the snapshot points, the
// recordings for sets of requests.
//
// The drafter: a few layers over a block of rows (the pending id's, then a row a draft) that read a ring of the
// model's tapped rows (its *context*: a projection of the taps, each layer's K and V of the window's newest
// positions); the model's own head over the block's draft rows; the 16 best ids of a row, scored after the id the row
// before took (the *walk*).
//
// A checkpoint's form (its weights' packing, its kernels) is a Form, entered with one line in forms.cc. It makes a
// Recorder a card. How the drafter lies on the cards is the form's: its layers shared among them, whole on each, or
// on one card with the head on another. A card that has nothing to do at a stage records nothing and says so.
//
// A recorder submits nothing, waits for nothing and copies nothing to or from host memory: what a list reads is on
// the card when its launches start, and what it leaves the flow brings to the host. A list is recorded once for the
// requests, the pass number and the step list it names and runs many times; all of them are bound when it is recorded.
//
// Which kernel takes which rows is asked of the kernels' tables, never of a model's name.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/speculation/kinds/dflash/dflash.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation::dflash {

inline constexpr uint32_t kWidth = 16;   // the candidates of a draft row

// A request's context on this card: K and V, each bf16 [layers][window][the card's kv heads][head dim]; position p
// lies in slot p % window.
struct Ring {
  void* k = nullptr;
  void* v = nullptr;
};

// A list of a draft pass: `rows` rows for the blocks of `blocks` requests, whose rings it binds. A block has at most
// `deepest` rows; it lies inside one row block of 8, or starts at one where it is deeper. `holds`: the most requests
// one pass on it drafts (at most `blocks`). `lone`: one request's block over all the list's rows, for kernels that
// read two control blocks; else the blocks are read from a row table.
struct DraftList {
  uint32_t rows = 8, blocks = 1, holds = 1, deepest = 8;
  bool lone = false;
  // The fewest requests of a copy it is for: one alone has its own list.
  constexpr uint32_t least() const { return lone ? 1 : 2; }
};
// A list that takes kept rows into the rings: `rows` tapped rows of a step, one behind the other, of up to `blocks`
// requests. `lone`: one request's, read from a control block; else from a row table, which is laid out for
// `table_rows` rows where the list's kernels are built for more than it has. `stride`: the rows that lie side by side
// in the projection its kernel stores from, where the recorder projects a step's rows ahead of the keep
// (Values::projects).
struct FollowList {
  uint32_t rows = 8, blocks = 1;
  bool lone = false;
  uint32_t stride = 0;
  uint32_t table_rows = 0;
  uint32_t table() const { return table_rows ? table_rows : rows; }
  constexpr uint32_t least() const { return lone ? 1 : 2; }   // as DraftList's
};

// The words a list reads. The flow writes them on the host and has them on the card before the list's launches run.
//   table  u32 [rows + 8 blocks] (a follow list: [table() + 8 blocks]): a row's block (0xFFFFFFFF: none), then eight words a block. A draft list: its first
//          row, its rows, the pending id's position, the drafts, the pending id, the temperature's bits, the seed
//          (low, high). A follow list: its first row, its rows, the first one's position. No rows: the block is idle.
//   ids    u32 [rows]: the id each row embeds: the pending id in a block's first row, the mask's in every other;
//          the pass's table lies before it, so a kernel may count its rows from up to 64 words ahead of it
//   ctrl   (lone) mqb::blocks::Control: pos, and the pending id in cur_token[0] and wide_cur[0]
//   dctl   (lone) mqb::speculation::dflash::DFlashCtl: a draft's k (0: idle), temperature and seed; a follow's proj_pos, proj_n
struct DraftBind {
  DraftList list{};
  uint32_t index = 0;                  // the pass's place among those on the cards at once, below places()
  const void* table = nullptr;
  const void* ids = nullptr;
  void* ctrl = nullptr;
  const void* dctl = nullptr;
  std::span<const Ring> rings{};       // [blocks], this card's; empty where it holds none
  // For a card that walks: a block's readback (mqb::speculation::dflash::DFlashDraftOut), and a mqb::blocks::Control its walk
  // writes the ids into, read by nobody (the lone list's is `ctrl`).
  std::span<void* const> out{};
  std::span<void* const> walked{};
};
struct FollowBind {
  FollowList list{};
  // The step list's taps on this card (Taps::step_taps), and the tap row that is the list's row 0. Where a tap row
  // lies: TapRows::block.
  const void* taps = nullptr;
  uint32_t row0 = 0;
  // 0: the list projects its rows itself. 1, 2: they lie projected (ProjectBind::turn), and it only stores them.
  uint32_t projected = 0;
  const void* table = nullptr;
  const void* dctl = nullptr;
  std::span<const Ring> rings{};       // [blocks]
};
// Rows [row0, row0 + rows) of a step list's taps through the context's projection, right behind the step and before
// anything of them is kept, into the recorder's memory of `turn` (1 or 2): the projections of two steps in a row, the
// second of which may be submitted while the first still runs.
struct ProjectBind {
  const void* taps = nullptr;
  uint32_t row0 = 0, rows = 0, turn = 1;
};
// A request's staged prompt rows: `n` (at most the window) at `taps`, a row's slots side by side, the first at `pos`.
// `scratch`: card memory nothing reads any more, for as many rows at a time as it holds.
struct PromptBind {
  const void* taps = nullptr;
  uint32_t pos = 0, n = 0;
  Ring ring{};
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
};

// What a draft list leaves in this card's memory once it has ended.
struct Left {
  bool any = false;       // the list has launches; false: this card has nothing to do at the stage
  bool walked = false;    // the blocks' readbacks are written (DraftBind::out)
  // This card's 16 candidates of the list's rows 1 .. rows - 1, u32 and fp32 [rows - 1][16], best first, ids of the
  // whole vocabulary; `base`: a value that travels with each (null: none). The flow joins the cards' and, where a
  // stage follows, has the joined ones back in this memory before its launches run.
  void* cand = nullptr;
  void* unary = nullptr;
  void* base = nullptr;
  // The selector's projection of the list's rows, fp32 [slices][rows][rank], a row's value the sum of its slices:
  // what scores a row after any sender. One card gives it, where the host walks and under Values::pairs.
  const void* hid = nullptr;
  uint32_t slices = 1;
};

// A drafter's values, the same from every card's recorder.
struct Values {
  std::string_view name{};             // as a user names it
  DFlashDesc desc{};            // the whole drafter's, whatever a card holds
  uint64_t key = 0;                    // names the drafter's weights; never 0
  // Its draft lists, ascending by rows and, at the same rows, by the requests held; its follow lists, ascending by
  // rows, a request's own before the ones over several at the same rows. A list is entered where the build holds its
  // kernels.
  std::vector<DraftList> drafts{};
  std::vector<FollowList> follows{};
  // The row counts of the lists that project a step's rows ahead of the keep, ascending: the draft behind the step then
  // starts on finished rows. Empty: the follow lists project what they store. The last of `follows` says how wide a
  // projection lies (FollowList::stride); rows that lie projected go to the lists of that stride alone.
  std::vector<uint32_t> projects{};
  uint32_t rows = 0;   // the rows the scratch of these lists holds: none of them is wider
  // The stages of a pass: 1, or 2 where the cards' launches go on over the joined candidates.
  uint32_t stages = 1;
  // Every card leaves a share of the candidates (Left::cand), which the host joins and, with one stage, walks. Else
  // the cards that walk leave the readbacks, each the same.
  bool shares = false;
  // Several passes ride one submission a stage: what a pass leaves for the host, another card or a later stage lies
  // apart by DraftBind::index, below places().
  bool together = false;
  // The whole block is drafted whatever depth is asked.
  bool whole_block = false;
  // The readback holds a row's scores after each candidate of the row before (DFlashDraftOut::pair, in units of
  // pair_rms); else `hid` and the codebooks give them.
  bool scored_all = false;
  bool pairs = false;                  // the scores after any sender are kept (Load::pairs)
  float cap = 0.0f;                    // the scores' soft cap, 0: none
};

// The heads of the rings on this card: kv heads [first, first + heads) of the drafter's; 0: it holds no ring.
struct Heads {
  uint32_t first = 0, heads = 0;
};
// The selector's codebooks in card memory, bf16 [vocab][rank]: a sender's row and a candidate's. Null: none here.
struct Codebooks {
  const void* pred = nullptr;
  const void* succ = nullptr;
};

// The drafter on one card.
class Recorder {
 public:
  virtual ~Recorder() = default;
  virtual const Values& values() const = 0;
  virtual Heads heads() const = 0;
  virtual Codebooks codebooks() const = 0;
  virtual size_t bytes() const = 0;    // card memory it holds: weights and scratch
  // The launches of a draft list at `stage`.
  virtual Left draft(const DraftBind& b, uint32_t stage, l0::CmdList& into) = 0;
  // The tapped rows [row0, row0 + rows) of a step through the context's projection, and each block's kept rows into
  // its ring at their positions. Not asked of a card without a ring.
  virtual void follow(const FollowBind& b, l0::CmdList& into) = 0;
  // Values::projects. Not asked of a card without a ring.
  virtual void project(const ProjectBind& b, l0::CmdList& into) { (void)b, (void)into; }
  // Staged prompt rows into a ring. Not asked of a card without one.
  virtual void prompt(const PromptBind& b, l0::CmdList& into) = 0;
};

// What a card needs for the drafter and what it will hold, before anything is loaded.
struct Plan {
  size_t bytes = 0;         // Recorder::bytes
  Heads heads{};
  uint32_t places = 0;      // places() of its draft lists
};

// One form of a checkpoint.
class Form {
 public:
  virtual ~Form() = default;
  // Whether a checkpoint of descriptor `d` is of this form and its kernels fit the model's taps on this many cards.
  // `why`: one line where the form is the checkpoint's but does not fit; left empty where it is another form's.
  virtual bool fits(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load,
                    std::string* why) const = 0;
  // Each card's part of it.
  virtual std::vector<Plan> plan(const DFlashDesc& d, std::span<Taps* const> cards, const Load& load) const = 0;
  virtual model::CrossingAsk crossings(const DFlashDesc& d, std::span<Taps* const> cards,
                                       const Load& load) const {
    (void)d, (void)cards, (void)load;
    return {};
  }
  // The recorders in rank order: weights read, scratch made. `own`: each card's ends of the crossings asked for.
  virtual std::vector<std::unique_ptr<Recorder>> make(std::span<l0::Context* const> ctx, std::span<Taps* const> cards,
                                                      std::span<const model::CardSeat> own,
                                                      const Load& load) const = 0;
};
// The build's forms, in the order they are asked.
std::span<const Form* const> forms();

// The passes of a round that can be on the cards at once, whatever the drafts asked: a place for each pass over
// several requests and one a request for its own list.
uint32_t places(std::span<const DraftList> lists, uint32_t requests);

}  // namespace mqb::speculation::dflash
