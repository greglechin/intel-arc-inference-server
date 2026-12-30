#pragma once
// SpeculationEngine: the drafters of one copy of a model, for every model and every kind of drafter.
//
// A drafter proposes the ids a request writes next; the model verifies them in one step and keeps the ones that
// stand. The component is written once and holds every flow of a drafter: its load and unload, a chat's memory in
// it, the passes of several requests, the stages of a pass on the cards, the draft that waits behind a step, how the
// rows a step kept reach the drafter, its part of a prompt call, and the odds of what it offers.
//
// Three things plug into it, each a plain abstract class:
//   Taps     a model's side, one a card (model::FamilyCard::taps): the rows a drafter reads of the model and where
//            they lie, its embedding and head, the landings between the cards;
//   Kind     a kind of drafter (a block drafter that proposes a block of drafts from the model's tapped rows, a step
//            drafter that chains one draft a step): its weights, its lists, what its readback says;
//   Cards    the copy's cards as the conductor runs them: one submission a card, the bounded wait, the join.
// It answers the rounds in one form: drafts with odds (mqb::draft_tree::DraftTree). How many drafts a request gets is not decided here.
//
// A drafter's part on card r of N is asked the same questions whether its layers are shared among the cards, whole
// on each, or whole on one: a card that has nothing to run at a stage gives no list, and says of the candidates
// whether it holds a share of them, holds them whole or takes the copy's (mqb::engine::Candidates).
//
// Words. A request's *block* is its anchor (its pending id) and the drafts behind it. A *pass* is one list a card
// over the blocks of some requests; a round's asks take one pass or several. A pass has *stages*: submissions with
// the host between them (the join of the cards' candidates, a pick, the stop). To *follow* is to bring the rows a
// step kept into the drafter's memory of that chat.
//
// Threads: one thread calls the component at a time, the thread that calls the conductor.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/model_family.h"
#include "mqb/draft_tree/draft_tree.h"
#include "mqb/engine/call.h"

namespace l0 {
class CmdList;
class Context;
}  // namespace l0
namespace mqb::speculation {

using Request = uint32_t;   // a request's place on the copy

// The kinds by number, as a model's description and a copy's ask name them (model::FamilyInfo::drafters,
// model::CopyAsk::drafter); 0: none. What a model records for one: the taps of its steps and prompt chunks for a
// kind that reads them, its own drafting layer for the step kind.
inline constexpr uint32_t kDFlash2 = 1, kDSpine = 2, kDSpark = 3, kMtp = 4;
constexpr bool wants_taps(uint32_t kind) { return kind == kDFlash2 || kind == kDSpine || kind == kDSpark; }
constexpr bool wants_head(uint32_t kind) { return kind == kMtp; }
// A kind that drafts with weights of the model's checkpoint; the others bring one of their own.
constexpr bool own_head(uint32_t kind) { return kind == kDSpark || kind == kMtp; }

// =====================================================================================================================
// What a model fills in: Taps, one a card of the copy.
// =====================================================================================================================

// The rows of the model a block drafter reads: after each of `layers` the model's hidden row of every row a step or
// a prompt chunk computes, side by side, `slots` of `hidden` bf16 values a row (a slot a tapped layer; a model may
// tap its last row behind the final norm as a slot). `block` says how a step's rows lie, as the model's tap launches
// write them: 0: row after row, a row's slots side by side; else in blocks of `block` rows, a block's slots one
// after the other, each `block` rows of `hidden`: row r's slot s at ((r / block * slots + s) * block + r % block)
// hidden rows.
struct TapRows {
  std::span<const uint32_t> layers{};
  uint32_t slots = 0, hidden = 0, block = 0;
  size_t row_bytes() const { return size_t(slots) * hidden * 2; }
  // Where row `row`'s slot `slot` lies, in bytes.
  size_t at(size_t row, size_t slot = 0) const {
    const size_t b = block != 0 ? block : 1;
    return ((row / b * slots + slot) * b + row % b) * hidden * 2;
  }
};

// A weight of the model as a drafter's launches bind it, wherever the model keeps it (an allocation of its own, a
// place in an arena): `K` inputs and `N` outputs at `bits` a value (16: bf16; 8: int8 with `scales`; 4 and below:
// packed codes, a value (code + offset) * scale for each group of `group` values). `layout`: the number the model's
// kernels know its layout by. A kind binds the pointers and reads none.
struct Weight {
  const void *data = nullptr, *scales = nullptr, *offsets = nullptr;
  uint32_t K = 0, N = 0, bits = 16, layout = 0, group = 0;
  explicit operator bool() const { return data != nullptr; }
};

// The model's embedding as a drafter's first launch reads it: `table` with a row an id (N rows of K values), on the
// card or in host memory the card reads (`host`). `scale`: what a row is multiplied by; `norm`: the weights of a
// norm behind it (null: none), `eps` that norm's.
struct Embedding {
  Weight table{};
  float scale = 1.0f;
  const void* norm = nullptr;
  float eps = 0.0f;
  bool host = false;
};

// The model's output head on this card: its rows [first, first + rows) of `vocab` (the card's share, or all), of
// which ids below `vocab_used` are tokens. `coarse`: a low-precision copy of the same rows that picks the candidates
// the exact head then ranks (none: its data is null).
struct Head {
  Weight exact{}, coarse{};
  uint32_t first = 0, rows = 0, vocab = 0, vocab_used = 0;
};

// A list of a model's own drafting layer: step `step` of a draft over `rows` rows. Where the layer's lists are bound
// to their requests' buffers (StepHead::bound), `requests` names them in rising order; else it is empty and the list
// takes any requests through its table.
struct StepList {
  uint32_t rows = 0, step = 0;
  std::span<const Request> requests{};
};

// A model's own layer that drafts a step each (a head trained with the model): the family records its launches, the
// step kind owns the flow and the lists. Step i of a draft reads, for each of its rows, the hidden row the step
// before left (step 0: the row the model kept for the request's last position) and the id drafted before it, and
// leaves the next hidden row, the row's best id with its value on this card's share of the head, and the two words
// its odds are made of (the largest logit and the normaliser of the softmax over the share).
class StepHead {
 public:
  virtual ~StepHead() = default;
  virtual uint32_t depth() const = 0;                 // the steps it is trained to chain
  // The numbers of rows its lists exist at (one row: a request's own), ascending.
  virtual std::span<const uint32_t> rows() const = 0;
  // Its lists are recorded a set of requests; the kind keeps up to kept_sets() recordings a row count and step, the
  // least used dropped, never one that is on the cards.
  virtual bool bound() const { return false; }
  virtual uint32_t kept_sets() const { return 0; }
  // Whether record() names the launches that run side by side (l0::CmdList::group): its lists then keep their order by
  // barriers.
  virtual bool grouped() const { return false; }
  // The launches of the list into `into`; the words they read and write are `words(list)`, which the kind copies
  // in at the list's head and out as its last command, range by range (a bound list has its requests' own words).
  // The kind holds what it returns as long as the list: what the launches need and only they (their kernels); null:
  // nothing.
  virtual std::shared_ptr<void> record(const StepList& list, l0::CmdList& into) = 0;
  virtual std::vector<model::ListWords> words(const StepList& list) = 0;
  // A row of a step, written before the list runs: the request, its position and the id the step reads.
  struct Row {
    Request request = 0;
    uint32_t pos = 0, id = 0;
  };
  virtual void set(const StepList& list, std::span<const Row> table) = 0;
  // Where the step's answers lie in the words' host copy: the rows' best ids and values, and a row's two odds words.
  virtual mqb::engine::Candidates found(const StepList& list) = 0;
  virtual const float* stat(const StepList& list) const = 0;   // [rows][2]: largest logit, normaliser
  // A drafted row's logits on the card, for a host that draws the draft itself: [vocab share] fp32, valid until the
  // next step of these rows.
  virtual const void* logits(const StepList& list, uint32_t row) const = 0;
  // Whether this card computes the layer (it may lie whole on one card while every card ranks its share of the
  // head; the other cards' lists then wait on the device for an event of the copy's, Taps::event).
  virtual bool layer_here() const = 0;
};

// A model's own block drafter (trained with the model, its weights and kernels the model's), on one card: the family
// records its launches and holds every request's memory in its share, the DSpark kind owns the flow, the lists and the
// memory's images. It drafts a whole block in one list, each draft read by the next inside it, and reads the projected
// taps of every position before the block: some layers the newest `window` of them, the others all.
class BlockHead {
 public:
  virtual ~BlockHead() = default;
  struct Shape {
    uint32_t depth = 0;                             // the drafts of a block; its rows are one more
    uint32_t window_layers = 0, window = 0;         // layers whose K and V lie in rings of `window` positions
    uint32_t full_layers = 0;                       // ... and by position
    uint32_t heads = 0, head_dim = 0;               // K/V heads on this card, an equal share of the copy's; bf16 rows
    size_t tap_bytes = 0;                           // the newest position's tap row, whole on every card
  };
  virtual Shape shape() const = 0;
  // A request's memory on this card, as every launch binds it: [layers][window or max_len][heads][head_dim]. Zeros
  // before its first use.
  struct Memory {
    void *window_k = nullptr, *window_v = nullptr, *full_k = nullptr, *full_v = nullptr, *tap = nullptr;
    size_t window_at = 0, full_at = 0;   // how far into their allocations the request's K, and V, begin
  };
  virtual Memory memory(Request r) const = 0;
  // The block behind the pending id. `ctrl`: a mqb::blocks::Control with the position and the pending id in cur_token[0],
  // into whose cur_token[1 .. depth] the drafts go; `dctl`: a mqb::speculation::dflash::DFlashCtl.
  virtual void draft(const Memory& m, void* ctrl, const void* dctl, l0::CmdList& into) = 0;
  // Up to `rows` tapped rows of a step into the memory: as many as `dctl` says (proj_n, at least one) from position
  // proj_pos on, the last of them as the tap row.
  virtual void follow(const Memory& m, const void* dctl, const void* taps, uint32_t rows, l0::CmdList& into) = 0;
  // `n` staged prompt rows from position `pos` on, at least one. `scratch`: card memory nothing reads any more.
  virtual void prompt(const Memory& m, const void* taps, uint32_t pos, uint32_t n, void* scratch, size_t scratch_bytes,
                      l0::CmdList& into) = 0;
};

// A model on one card, as its drafters see it. Asked when a drafter is loaded and when a list of the drafter is
// recorded; the answers hold until the copy ends.
class Taps {
 public:
  virtual ~Taps() = default;
  // The rows it gives a block drafter; `slots` 0: this model has none.
  virtual TapRows rows() const = 0;
  // Whether this card's lists write them (a model may tap on one card of its copy only).
  virtual bool here() const = 0;
  // Where the taps of the rows of step list `list` lie on this card once it has ended: row r of the list is tap row
  // r (TapRows::block says where that is), until the next step that takes the same list or one that shares its
  // place. Null: this list writes none. A request's kept rows are named by its first row in the list
  // (model::Kept::row0).
  virtual const void* step_taps(const model::ListKey& list) const = 0;
  // The most rows of taps one step leaves, over all its lists.
  virtual uint32_t most_step_rows() const = 0;
  virtual Embedding embedding() const = 0;
  virtual Head head() const = 0;
  // Where step list `list` reads the ids of a request's rows behind its pending id, in card memory, for a draft
  // list that rides in front of that step in one submission and leaves them there. Null: the list takes its ids from
  // the host alone.
  virtual void* step_ids(const model::ListKey& list, Request request) const {
    (void)list, (void)request;
    return nullptr;
  }
  // The landing between the cards a drafter's lists of `rows` rows cross through: the copy's narrowest that holds at
  // least `rows` rows (model::CardSeat); null on one card, or where the model has none that wide. A drafter's
  // crossings there count in the same counters as the model's own. Landing::own is the model's: a drafter keeps its
  // part of a sum in memory of its own.
  virtual const model::CardSeat::Landing* landing(uint32_t rows) const = 0;
  // Event `n` of the copy's between two cards' lists (model::CardSeat::events): one card's list signals it, another's
  // waits for it on the device; null: the copy has none. The conductor resets it before a submission and signals it
  // when a call fails.
  virtual void* event(uint32_t n) const {
    (void)n;
    return nullptr;
  }
  // The model's own drafting layer; null: none.
  virtual StepHead* step_head() { return nullptr; }
  // The model's own block drafter; null: none, or the copy was not asked for it (CopyAsk::drafter).
  virtual BlockHead* block_head() { return nullptr; }
  // A request's drafts are final: `ids` behind its pending id at position `pos`, the ids its next step verifies
  // first. For a part of the model that reads ahead of that step; it may start reads, never touch the cards.
  virtual void drafted(Request request, uint32_t pos, std::span<const uint32_t> ids) {
    (void)request, (void)pos, (void)ids;
  }
  // The positions a request may reach (a drafter's position tables) and the requests the copy holds.
  virtual uint32_t max_len() const = 0;
  // Those the K/V pool holds from the start; a request reaches more once the pool has grown. A drafter's table by position
  // that is longer than this lies in host memory, so that a length few requests reach takes no card memory.
  virtual uint32_t first_len() const { return max_len(); }
  virtual uint32_t requests() const = 0;
};

// =====================================================================================================================
// What a kind brings: Kind makes a Drafter for a copy; the Drafter has a Part a card.
// =====================================================================================================================

// A list a drafter has for its passes: `rows` rows (a multiple of the table's edge) over the requests
// [first, first + span) of the copy, of which one pass drafts at most `holds`. `deepest`: the most rows of one block
// on it (0: the table's): a list over several requests may take shorter blocks than a request's own.
struct PassList {
  uint32_t rows = 0, first = 0, span = 0, holds = 0, deepest = 0;
};
// A kind's lists in the order a pass is placed on them: narrower ranges before the ranges that hold them, a range's
// lists together and ascending by rows. `edge`: a block does not cross a multiple of it (the attention reads a block
// from the row block that holds its first row); `deepest`: the most rows of one block.
struct PassTable {
  uint32_t edge = 8, deepest = 8;
  std::vector<PassList> lists{};
};

// How the rows a step kept reach the drafter's memory; a kind may take several of these.
struct Follows {
  // Lists of its own over the kept rows' taps, one submission for all requests: Part::follow. They ride in front of
  // the next submission of the card, or behind the gate in front of a draft that waits.
  bool lists = false;
  // Lists over every row of a step, submitted right behind it, before the host knows what is kept: Part::behind.
  bool every_row = false;
  // Launches inside the model's own lists that keep rows: Part::record_keep. Such a follow cannot be put off.
  bool in_keep = false;
  // The rows of one step's taps its follow lists reach; a keep past them is followed request by request.
  uint32_t rows = 0;
};

// What a loaded drafter is, constant until it is unloaded.
struct Facts {
  std::string_view name;          // the kind's, as a user names it
  bool stepwise = false;          // a stage drafts one id a request, each stage reading the one before; it can stop
  uint32_t most = 0;              // drafts a request at most
  bool whole_block = false;       // a pass computes its whole block whatever depth is asked
  uint32_t width = 0;             // candidates a draft row in its readback, with scores; 0: ids only
  // Its scores are the logits of its own distribution over a row's candidates: a candidate's odds start as their
  // softmax, and learn from there. Else they start as the softmax of 0.7 x the scores through the curve measured
  // for a walk's realized scores, which state more than they hold.
  bool logits = false;
  bool pairs = false;             // a row's candidates can be scored after any sender: its offer may branch
  bool samples = false;           // it drafts for a sampled request (Ask::temperature, seed)
  uint32_t window = 0;            // the positions of history it reads back from the newest
  PassTable passes{};             // its lists; a step drafter's by their rows
  // The stages of a pass with the host between them: 1 (a list is the whole draft), 2 (the cards' candidates are
  // joined between the draft and its tail); a step drafter: the depth asked.
  uint32_t stages = 1;
  // A round's passes ride one submission a stage, kept apart by Pass::index. Else a pass runs to its end before the
  // next is filled: such passes share the place of their tables and of what a stage leaves on the cards.
  bool together = false;
  // The passes of one draft that may wait behind a step (0: its lists need the host before they start).
  uint32_t held_passes = 0;
  bool lands = false;             // one request's list leaves the drafts where its step reads them (Taps::step_ids)
  Follows follows{};
  uint64_t key = 0;               // names what a chat's memory in it means; never 0. In a stored chat's key
  size_t chat_bytes = 0;          // a chat's memory in a state's image, the copy's cards together
  size_t kv_row_bytes = 0;        // ... and what it keeps by position beside it, a position (0: none)
};

// One request's block in a pass: its rows [row0, row0 + depth + 1) of the pass's list.
struct Block {
  Request request = 0;
  uint32_t row0 = 0, depth = 0;
  uint32_t pos = 0, anchor = 0;
  float temperature = 0.0f;
  uint64_t seed = 0;
};
// A pass: the kind's list that takes it and its blocks. `index`: its number among the passes that are on the cards
// at once (a kind keeps tables and readbacks of two passes apart by it).
struct Pass {
  uint32_t list = 0, index = 0;
  std::span<const Block> blocks{};
};

// The rows a request kept of a step: `n` rows from row `row0` of step list `list`, the first at position `pos`; the
// rows are in order after the model's own moves of a kept path.
struct KeptRows {
  Request request = 0;
  model::ListKey list{};
  uint32_t row0 = 0, n = 0, pos = 0;
  // The kept path's rows do not lie one behind the other, or, of rows a request may keep at most, need not: the model's
  // Keep list moves them.
  bool moved = false;
};

// A request's prompt rows whose taps are staged: `n` rows at `rows` (TapRows::row_bytes a row), the first at
// position `pos`. `snap`: the chat's state is kept at the rows' end: the drafter's memory as it stands there stays
// readable for that state's pieces (Part::state_pieces with `snapshot`) while later rows are written.
struct PromptTaps {
  Request request = 0;
  const void* rows = nullptr;
  uint32_t pos = 0, n = 0;
  bool snap = false;
};

// A run of card memory.
struct Bytes {
  const void* base = nullptr;
  size_t bytes = 0;
};

// A drafter's part on one card of the copy. It records its lists on that card and names them; it submits nothing and
// waits for nothing. A call that does not apply to what this card holds gives no list.
class Part {
 public:
  virtual ~Part() = default;
  virtual size_t bytes() const = 0;   // card memory it holds: weights and buffers

  // ---- a chat's memory --------------------------------------------------------------------------------------------
  // The request's memory emptied, on an immediate list of the idle card.
  virtual void reset(Request r, l0::CmdList& now) = 0;
  // Where the memory of the request that stands at `pos` lies on this card and in the image, from byte `at` of it.
  // `snapshot`: the memory as it stood at the snapshot point `pos` of a prompt call (where rows ended,
  // PromptTaps::snap), not the memory now: several points of a request can wait at once, and one that is not kept is
  // refused. A piece of it that lies in the request's own memory says so (CopyPiece::rewritten). What it keeps by position: rows [begin, end).
  virtual void state_pieces(Request r, uint32_t pos, size_t at, bool load, bool snapshot,
                            std::vector<mnemosyne::CopyPiece>& out) = 0;
  virtual void kv_pieces(Request r, uint32_t begin, uint32_t end, size_t at, bool load,
                         std::vector<mnemosyne::CopyPiece>& out) {
    (void)r, (void)begin, (void)end, (void)at, (void)load, (void)out;
  }

  // ---- a pass -----------------------------------------------------------------------------------------------------
  // This card's list of stage `stage` of the pass; null: none here at this stage. The list copies its tables in
  // from host memory when it starts (Drafter::fill), so it may be submitted before they are written.
  virtual l0::CmdList* list(const Pass& pass, uint32_t stage) = 0;
  // Where the stage's candidates lie on this card once its lists have ended; rows 0: nothing to join.
  virtual mqb::engine::Candidates found(const Pass& pass, uint32_t stage) = 0;

  // ---- the rows a step kept (Follows) -----------------------------------------------------------------------------
  // Follows::lists: the lists that take keeps of at most `most`'s rows (appended to `out`, in the order they run);
  // their tables are Drafter::follow's. `turn`: 0 in the front of a submission, 1 behind the gate in front of a
  // draft that waits: one of each can be on the cards at once, so a kind keeps their recordings and tables apart.
  virtual void follow(std::span<const KeptRows> most, uint32_t turn, std::vector<l0::CmdList*>& out) {
    (void)most, (void)turn, (void)out;
  }
  // Follows::every_row: the lists over the first `rows` rows of step list `list`, submitted right behind it.
  virtual void behind(const model::ListKey& list, uint32_t rows, std::vector<l0::CmdList*>& out) {
    (void)list, (void)rows, (void)out;
  }
  // Follows::in_keep: its launches into the model's list `list` that keeps rows (a Keep list, or a step list that
  // keeps its own row), behind the model's own.
  virtual void record_keep(const model::ListKey& list, l0::CmdList& into) { (void)list, (void)into; }

  // ---- the prompt pass --------------------------------------------------------------------------------------------
  // The staged rows into the request's memory, recorded into `into` (a list of the prompt call on this card);
  // nothing is waited for. `scratch`: the chunk's dead scratch, `scratch_bytes` of it. Where the rows end at a
  // snapshot point the memory as it stands there is kept until its save starts (Load::aside).
  virtual void record_prompt(const PromptTaps& taps, l0::CmdList& into, void* scratch, size_t scratch_bytes) = 0;
  // The memory record_prompt(taps) writes over that a save of a chat's state may still read (the request's memory,
  // the image it takes), appended to `out`: the component has the conductor wait for such saves first.
  virtual void overwrites(const PromptTaps& taps, std::vector<Bytes>& out) { (void)taps, (void)out; }
  // The saves of the snapshot points taken so far have started, or never will: nothing is kept for them any more.
  virtual void points_over() {}
};

// What a request's last draft left, read on the host: `depth` draft rows, the ids the drafter's own walk took, and
// where Facts::width is not 0 each row's candidates, best first, with the scores the walk ranked them by.
struct Readback {
  uint32_t depth = 0, pos = 0, anchor = 0;
  std::span<const uint32_t> ids{};
  std::span<const uint32_t> chosen{};     // [depth]: the index of ids[j] among row j's candidates
  const uint32_t* cand = nullptr;         // [depth][width]
  const float* scores = nullptr;          // [depth][width]
  float unit = 1.0f;                      // the scores' unit: a score over it is a logit
};

// A loaded drafter of one copy: what exists once for the copy (facts, the host's tables, the readbacks, what the
// host computes between two stages) and its parts.
class Drafter {
 public:
  virtual ~Drafter() = default;
  virtual const Facts& facts() const = 0;
  virtual Part& part(uint32_t card) = 0;

  // The tables the pass's lists copy in when they start: each block's position, anchor, depth, temperature and seed.
  // `none`: tables of no block, for lists that were submitted and must draft nothing; it does not throw.
  virtual void fill(const Pass& pass, bool none) = 0;
  // After stage `stage` of the pass has ended on every card and its candidates are joined. A block drafter: true
  // when the drafts are made (the host walked the joined candidates itself, or the stage was the last); false: its
  // next stage runs. A step drafter: always false; the component reads stepped() and decides who goes on.
  virtual bool joined(const Pass& pass, uint32_t stage) = 0;
  virtual Readback readback(Request r) = 0;
  // Facts::pairs: draft row j's candidates scored after the id `sender` (row 0: the anchor), `out[width]`.
  virtual void scores_after(Request r, uint32_t j, uint32_t sender, float* out) {
    (void)r, (void)j, (void)sender, (void)out;
  }
  // A step drafter, once joined() of a stage has run: the id it drafted for the request at that stage (for a
  // sampled request the id it drew from the row itself, which its next stage reads) and that id's probability over
  // the whole head. Kept a request from its pass's joined() on: a later pass of the stage may reuse the words.
  struct Stepped {
    uint32_t id = 0;
    float p = 0.0f;
  };
  virtual Stepped stepped(Request r) {
    (void)r;
    return {};
  }

  // Follows::lists: the tables of the lists Part::follow(most, turn) named, for the rows `kept` of them; a request
  // of `most` that is not in `kept` stores nothing. Follows::every_row: the rows `kept` of the last step stored.
  virtual void follow(std::span<const KeptRows> most, std::span<const KeptRows> kept, uint32_t turn) {
    (void)most, (void)kept, (void)turn;
  }
};

// What a drafter is loaded with.
struct Load {
  std::string_view path;          // its checkpoint; empty: its weights are the model's own (StepHead, BlockHead)
  uint32_t most = 0;              // the deepest draft asked for; 0: the kind's
  bool pairs = false;             // keep what scores a draft after any sender
  // The snapshot points of a prompt call that wait at once for their saves to start, over all requests of the copy, and
  // the most rows that are written behind them before that (mqb::prefill::waiting): what a kind keeps of the chats' memory beside
  // the memory itself.
  struct Aside {
    uint32_t points = 1, rows = UINT32_MAX;
  } aside{};
};

// What a kind reads of the model, known from its checkpoint alone, before any share of the model is made: the
// model's layers it taps, in the order of the tap row's slots, the positions of history it reads back, and the drafts
// it gives. A model sizes its tap buffers and its prompt staging by it and picks its lists. A model's own drafter names
// no layers: the model knows them.
struct Wants {
  std::vector<uint32_t> layers{};
  uint32_t window = 0;
  uint32_t most = 0;   // the drafts a step verifies at most with it: the model builds its lists for them
};

// A kind of drafter. One object a kind, entered once; it makes a drafter for a copy from the model's Taps.
class Kind {
 public:
  virtual ~Kind() = default;
  virtual std::string_view name() const = 0;
  // Its number (kDFlash2 ...).
  virtual uint32_t number() const = 0;
  // What it reads of the model with this load; a kind that taps nothing says none.
  virtual Wants wants(const Load& load) const {
    (void)load;
    return {};
  }
  // Throws where the load's checkpoint is not the drafter `settings` describes (model::Settings::drafters), naming the
  // field. A kind without a checkpoint of its own holds nothing.
  virtual void check(const Load& load, const model::Settings& settings) const { (void)load, (void)settings; }
  // Whether the kind can draft for this model with this load: its checkpoint is of the kind and its shapes fit the
  // taps. `why`: one line where it cannot.
  virtual bool fits(std::span<Taps* const> cards, const Load& load, std::string* why) const = 0;
  // The card memory each card needs for it, before anything is loaded: what its parts then hold (Part::bytes). It reads
  // only what the taps say, no memory they name (planned_taps.h).
  virtual std::vector<size_t> plan(std::span<Taps* const> cards, const Load& load) const = 0;
  // The landings and events between the cards the kind needs beside the model's own (the cards' candidates sent to
  // the card that chooses among them); none on one card. The copy lays them out and hands them to make().
  virtual model::CrossingAsk crossings(std::span<Taps* const> cards, const Load& load) const {
    (void)cards, (void)load;
    return {};
  }
  // The drafter on the copy's cards (`ctx` and `taps` in rank order): weights read, buffers made, lists recorded.
  // `own`: each card's ends of the crossings the kind asked for, in that order (empty: it asked for none).
  virtual std::unique_ptr<Drafter> make(std::span<l0::Context* const> ctx, std::span<Taps* const> taps,
                                        std::span<const model::CardSeat> own, const Load& load) const = 0;
};

// =====================================================================================================================
// What the component asks of the conductor: Cards.
// =====================================================================================================================

// One call of the copy: every card's lists as one submission a card, the wait within a step's bound, the cards'
// failure words, the join of what the cards found, written back to each. A failure takes `requests`' state.
struct Submission {
  std::span<const Request> requests{};
  std::function_ref<void(uint32_t card, std::vector<l0::CmdList*>& lists)> lists;
  std::function_ref<mqb::engine::Candidates(uint32_t card)> found;
  // The positions from each request's own on whose K/V rows of the model the lists write (a model's own drafting
  // layer): the requests hold their pages before the lists run.
  uint32_t ahead = 0;
};

class Cards {
 public:
  virtual ~Cards() = default;
  virtual uint32_t count() const = 0;
  virtual void run(const Submission& s) = 0;
  // The same behind the step that is submitted next, held at a gate. held(): it is on the cards and waits (a step
  // that could not take it leaves nothing there). open(): it runs. end(): waited for, its failure words read and
  // its candidates joined. Between hold() and open() the submission's functions are asked when that step submits.
  virtual void hold(const Submission& s) = 0;
  virtual bool held() const = 0;
  // Whether what waits at the gate begins with the model's lists that put the rows of a kept branch in order: a held
  // draft then follows a branch as it follows a chain.
  virtual bool orders_paths() const { return false; }
  virtual void open() = 0;
  virtual void end() = 0;
  // An immediate list of a card, for copies and fills while none of its lists run.
  virtual l0::CmdList& now(uint32_t card) = 0;
  // Returns once no save of a chat's state reads these bytes of card `card` any more.
  virtual void saved(uint32_t card, const void* base, size_t bytes) = 0;
  // The rows the model taps have changed (a drafter was loaded or unloaded): the model's lists that write taps are
  // recorded again before they run next.
  virtual void retap() = 0;
  // The crossings a kind asked for (Kind::crossings), laid out between the copy's cards: each card's ends. They
  // live until the copy ends.
  virtual std::vector<model::CardSeat> crossings(const model::CrossingAsk& ask) = 0;
};

// =====================================================================================================================
// What it answers: drafts with odds.
// =====================================================================================================================

// What a drafter is asked for one request: `depth` drafts after `anchor`, its pending id, at position `pos`. A
// stepwise drafter stops before a draft whose chain odds are below `stop_below`. A sampled request names its
// temperature and seed.
struct Ask {
  Request request = 0;
  uint32_t pos = 0, anchor = 0, depth = 0;
  double stop_below = 0;
  float temperature = 0.0f;
  uint64_t seed = 0;
};

// A pass a draft of some asks takes: its rows, its requests and the drafts of its deepest one, for the rounds' prices. A
// step drafter has a pass a stage, of one draft each.
struct PassRows {
  uint32_t rows = 0, requests = 0, depth = 0;
};

// The build's kind of a number; null: the build has none. The kinds enter themselves in kinds/kinds.cc.
const Kind* kind_of(uint32_t number);

class SpeculationEngine {
 public:
  // `taps`: the model on each card of the copy, in rank order.
  SpeculationEngine(Cards& cards, std::span<l0::Context* const> ctx, std::span<Taps* const> taps);
  ~SpeculationEngine();

  // ---- load and unload ----------------------------------------------------------------------------------------------
  // A drafter of `kind` loaded while no list of the copy runs; the answer is its source number. Sources keep their
  // numbers. unload(): its card memory is free again; chats stored with its key no longer fit the copy.
  uint32_t load(const Kind& kind, const Load& load);
  void unload(uint32_t source);
  uint32_t sources() const;                    // one past the highest source number given
  bool loaded(uint32_t source) const;
  const Facts& facts(uint32_t source) const;
  uint32_t kind(uint32_t source) const;        // its kind's number
  size_t bytes(uint32_t card) const;
  // Whether a loaded drafter follows kept rows from the model's taps: a step list whose taps the model does not give
  // (Taps::step_taps null, a tree whose kept path it does not put in order) is then not taken for a request.
  bool reads_taps() const;

  // ---- the rounds: drafts with odds -----------------------------------------------------------------------------------
  // The passes a draft of the asks takes, in the order they run.
  std::span<const PassRows> passes(uint32_t source, std::span<const Ask> asks);
  // The odds a source expects for a request's drafts 0..most-1 before any pass, from what the request kept lately.
  std::span<const double> expect(uint32_t source, Request r);
  // One draft of the asks: every pass and stage it takes.
  void draft(uint32_t source, std::span<const Ask> asks);
  // The next round's draft submitted behind the step that runs next and held there. False: this source cannot wait
  // there with these asks, and nothing is done. go(): it runs for these asks, the same requests and depths, their
  // positions and anchors as the step left them; where a chat saved, reset or restored since has ended the draft that
  // waited, they are drafted now. drop(): it runs with nothing in it.
  bool draft_behind(uint32_t source, std::span<const Ask> asks);
  void go(std::span<const Ask> asks);
  void drop();
  // The cards are to be idle for another call: a draft that waits at the gate runs with nothing in its words, one that
  // runs is waited for. go() then drafts anew.
  void ends_waiting();
  // A request's drafts of the last draft: the drafter's own chain, or, of a drafter with pairs asked for `nodes`, the
  // tree of its `nodes` likeliest nodes with its trunk (mqb::draft_tree::Growing). Valid until the request's next offer or draft.
  draft_tree::DraftTree offer(uint32_t source, Request r, uint32_t nodes = 0);
  // That tree with each node made when it is asked for: an offer like the other, of which take() names what is verified.
  // Null: the drafter has no pairs, or none for this draft.
  draft_tree::Growing* grows(uint32_t source, Request r, uint32_t nodes);
  // What the model made of the last offer, for the odds: its nodes `verified` were read, each behind its parent, and
  // those of `stood` are the model's ids, a path from the pending id on.
  void checked(uint32_t source, Request r, std::span<const uint8_t> verified, std::span<const uint8_t> stood);

  // ---- the card engine: around a step -----------------------------------------------------------------------------------
  // Before a step's lists are submitted: the rows each request may keep of it at most. A draft asked behind this
  // step (draft_behind) is handed to the conductor here, with the follow of these rows in front of it.
  void step(std::span<const KeptRows> most);
  // The lists that ride in front of card `card`'s next submission (follows put off), appended to `lists`; the
  // requests whose rows they store, appended to `also`: they lose their state with that call.
  void front(uint32_t card, std::vector<l0::CmdList*>& lists, std::vector<Request>& also);
  // Right behind the submit of a step whose list `list` computed `rows` rows on `card`: the lists to submit next.
  void behind(uint32_t card, const model::ListKey& list, uint32_t rows, std::vector<l0::CmdList*>& lists);
  // What the requests keep of the last step. `defer`: the follow rides in front of the next submission; else it is
  // run now. A second keep of the same rows of the same step with fewer of them (a commit shortened before anything
  // else of the copy ran) takes the first one's place while its follow is put off or waits at the gate; once the
  // follow runs the rows past the shorter keep stay in the drafter's memory, where they change a draft and never an
  // id.
  void kept(std::span<const KeptRows> keeps, bool defer);
  // Every follow put off is run now and a draft that waits is ended: before a chat's state is read or written.
  void settle();
  // A drafter's launches inside a list of the model that keeps rows (a Keep list, or a step list that keeps its own
  // row), behind the model's own.
  void record_keep(uint32_t card, const model::ListKey& list, l0::CmdList& into);

  // ---- a chat -----------------------------------------------------------------------------------------------------------
  void reset(Request r);
  // A stored chat is put into the request's place: the rows it kept before are followed no more, a draft that
  // waits is ended and its last offer is gone. The drafters' memory is written by the restore's pieces.
  void restoring(Request r);
  // A failed call took the request's state: the rows it kept are followed no more, so no call for the others names it.
  void lost(Request r);
  // The drafters' memory of a chat that stands at `pos` in a state's image, from byte `at` of it (`snapshot`: as
  // kept at the snapshot point `pos`), and by position.
  size_t state_bytes() const;
  size_t kv_row_bytes() const;
  void state_pieces(Request r, uint32_t card, uint32_t pos, size_t at, bool load, bool snapshot,
                    std::vector<mnemosyne::CopyPiece>& out);
  void kv_pieces(Request r, uint32_t card, uint32_t begin, uint32_t end, size_t at, bool load,
                 std::vector<mnemosyne::CopyPiece>& out);
  // What a stored chat must agree on with the copy that takes it up again; 0: no drafter keeps a memory.
  uint64_t key() const;

  // ---- the prompt pass ------------------------------------------------------------------------------------------------
  // The rows of a prompt call a drafter reads: of a request's rows [base, base + n) with snapshot point `snap` and
  // the position `reach` it goes on from, those inside the widest window, [from, from + rows). Where they start past
  // `base` the caller resets the request first: a slot of its memory holds the newest position staged there.
  struct Staged {
    uint32_t from = 0, rows = 0;
  };
  Staged staged(uint32_t base, uint32_t n, uint32_t snap, uint32_t reach) const;
  // The staged rows into the request's memory in every drafter, recorded into a prompt list of `card`.
  void record_prompt(uint32_t card, const PromptTaps& taps, l0::CmdList& into, void* scratch, size_t scratch_bytes);
  // The snapshot points among the rows recorded so far are saved, or will not be.
  void points_over();

 private:
  struct State;
  std::unique_ptr<State> s_;
};

}  // namespace mqb::speculation
