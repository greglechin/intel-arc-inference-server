#pragma once
// The one interface a model plugs into.
//
// A model is a folder, src/model/<family>/, with one ModelFamily in the registry (model/registry.h). It brings what
// is physically the model's and nothing else:
//   - what it is: names, sizes, limits, its settings, which drafters, prompt passes and K/V forms exist (FamilyInfo);
//   - its lists as data: which row counts, for which requests, from which position, how a list's rows are dealt
//     (ListRow);
//   - its recorder: the launches of its layers for given rows on card r of N, into a list it is handed
//     (FamilyCard::record);
//   - the words its lists read and write: where the host puts a step's ids and finds its answers
//     (FamilyCard::words, set_step, step_rows), and the table of a request's pages (page_table);
//   - its state as data: the pieces of a chat, where they lie and how large (state_pieces, kv_pieces, page_pieces);
//   - a part of its own where the hardware asks for one, behind the same calls (fed, lend_pages).
// Its prompt units are XMXCaesar's interface and its taps, embedding and head SpeculationEngine's; a family hands
// both out here (FamilyCard::prompt_units, taps) and holds no flow of either. The head of a prompt's last row is a
// prompt unit. A request's image rows are made by the server's image side; a family takes the rows (media).
//
// A family never holds a flow: no step, commit, draft, prompt walk, save, restore, pages, rounds or adapter. It
// submits nothing, waits for nothing and holds no queue. The card engine (mqb/engine/card/) is written once and
// asks a family these questions: data in, data out, a handful a round or a chunk. No call here is made a launch;
// that work is in the lists.
//
// Nothing here names a model, a card count or a class: a question only one model could answer is asked as the
// property behind it.
//
// Threads: the card engine calls a FamilyCard from one thread at a time. `fed` runs on the thread that submitted.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "model/chunk_width.h"
#include "model/routes.h"
#include "model/settings.h"
#include "mqb/media_tower/units.h"

namespace l0 {
class Context;
class CmdList;
}  // namespace l0
namespace mqb::mnemosyne {
struct CopyPiece;      // mqb/mnemosyne/mqb_copier.h: a run of a chat's bytes on a card
}  // namespace mqb::mnemosyne
namespace mqb::prefill {
class PromptUnits;     // mqb/prefill/: a family's layers as the steps of a prompt chunk, and the head of a row
struct Room;           // ... and what a chunk of it holds (mqb/prefill/cut.h)
}
namespace mqb::speculation {
class Taps;            // mqb/speculation/: the rows a drafter reads of the target, its embedding and head
}

namespace model {

// --- what a model is ---------------------------------------------------------------------------------------------

// The most requests a copy holds at once, on any number of cards.
inline constexpr uint32_t kMostRequests = 16;

// The prompt passes a model can have: the lossless one, and the int8 one.
enum class PromptPass : uint8_t { L0, L0Int8 };

// What a checkpoint says of itself, read once by the registry (config.json or params.json, and the folder's name).
struct CheckpointFacts {
  std::string_view dir{}, name{}, architecture{}, model_type{};
  uint32_t hidden = 0, layers = 0, vocab = 0;
};

// A landing a family's decode lists need between the cards: `turns` sets of rows of `row_bytes`, at most `rows` at
// once, the words its senders and readers count in, and a part of the card's own beside it (slots its kernels fill
// before they send).
struct LandingAsk {
  uint32_t rows = 0, turns = 1;
  size_t row_bytes = 0, counter_bytes = 0, own_bytes = 0;
};
// What a copy's decode lists cross the cards through: landings (memory a sender's kernel writes and the reader's
// polls), and events (a point where one card's list waits on the device for another card's: signalled inside the
// sender's list, reset before each submission and signalled when a call fails by the conductor).
struct CrossingAsk {
  std::vector<LandingAsk> landings;
  uint32_t events = 0;
};
// Where a card sits among the cards that share one copy, and how its lists reach the others: the landings and the
// events the family asked for (ModelFamily::crossings, in that order). UbersMeerFiber lays them out; a family binds
// what it is handed and names no other card. One card has none. A crossing's rounds are counted in the landing's
// counters alone, never on the host: after a failed call the conductor starts them from zero on every card.
// `spare_bytes`: card memory the plan leaves this share for copies it can do without (weights in a second form for
// long prompts); the one memory a share may take after cards() returned.
struct CardSeat {
  uint32_t rank = 0, cards = 1;
  struct Landing {
    std::span<void* const> out;   // the landings this card's sender writes, one in each other card, in rank order
    std::span<void* const> in;    // this card's landings, one a sending card, in rank order
    void* send_ctr = nullptr;
    void* take_ctr = nullptr;
    void* own = nullptr;
    void* state = nullptr;        // the card's failure words
    uint32_t rows = 0, limit = 0;
  };
  std::span<const Landing> landings{};
  std::span<void* const> events{};   // Level Zero event handles, the same on every card of the copy
  size_t spare_bytes = 0;
};

// What a copy is asked to hold. The same for every card of the copy.
struct CopyAsk {
  uint32_t max_len = 0;         // positions a request may reach
  uint32_t requests = 1;        // requests at once
  uint32_t pool_pages = 0;      // the copy's K/V pages
  KvForm kv = KvForm::Bf16;     // unread by a model with one form of its own
  PromptPass pass = PromptPass::L0;
  uint32_t drafter = 0;         // the drafter beside it, as the SpeculationEngine numbers its kinds; 0: none
  uint32_t chunk_rows = 0;      // a prompt chunk's most rows: as asked, up to FamilyInfo::limits', else as the start settles them; a family is handed no 0
  uint32_t draft_most = 0;      // the drafts a step verifies at most (a drafter's block less one, or its depth)
  bool draft_trees = false;     // the lists that verify draft trees are recorded (Choices::draft_trees)
  // What a drafter that taps the model reads of it, as its kind answers from its checkpoint: the model's layers
  // it taps, in slot order, and the positions it reads back. Empty without such a drafter. A share sizes its tap
  // rows and its prompt staging from them.
  struct Taps {
    std::span<const uint32_t> layers{};
    uint32_t window = 0;
  };
  Taps taps{};
  bool deterministic = true;    // a row's bits are the same in every list: only lists marked `exact` are recorded
  bool media = false;           // the builds that take image rows
  std::string_view weights_cache{};   // --weights-cache: the folder a load keeps its packed buffers in; empty: off
  // The model's own options as a user gave them (FamilyInfo::options names them); one it does not list is refused
  // by the program before a copy is made.
  struct Option {
    std::string_view name, value;
  };
  std::span<const Option> options{};
};

// Where a request's K/V rows lie in the copy's pool, for the lists that read them.
enum class Pages : uint8_t {
  InOrder,   // on the pool's pages from the first on, one behind the other, for the pool's life: a list may read them
             // side by side, without the table
  Table,     // on any pages: a list finds a row through the request's table of pages
};
// A request that has the pool to itself keeps it in order (MQBMnemosyne::keeps_order); several take each other's pages.
constexpr Pages pages_of(uint32_t requests) { return requests == 1 ? Pages::InOrder : Pages::Table; }

// --- lists as data -----------------------------------------------------------------------------------------------

// What a list does.
enum class ListRole : uint8_t {
  Step,       // rows of requests: each run its pending id and the drafts behind it (one row: the plain step)
  Tree,       // the same rows as draft trees
  Best,       // each row's best ids of a step's rows: rides behind the step's list when a sampler reads them
  Settle,     // a request's kept rows into its state, before the state is read
  Keep,       // what keeping rows of a step moves or writes (a model whose kept rows need launches)
};

// One list a card records: a row of the family's table. The rounds pick a step's list from this table and the card
// engine takes exactly the list picked; no list is chosen from the runs' shape behind the planner's back.
//   rows       the rows it computes (Keep: the rows the step had; Best: the rows of the step it rides behind)
//   kept       Keep: the rows kept of them; kAny: any number, read from a table the host fills, one list for
//              every run of the step. Step: the rows the list keeps inside itself (a step of one row: 1), 0: none.
//              Behind the launches of every list that keeps rows the SpeculationEngine records its own
//   logits     its rows' logits are kept for a sampler; false: a form that leaves ids alone (a coarse head for a
//              step no sampler reads)
//   least, most  the requests whose rows it takes; 0, 0: it is one request's own, recorded once a request, its
//              rows in order
//   paged      a request's own list that finds the request's rows through its table of pages (Pages::Table): they may
//              lie in any order. False: it is taken only while the request's pages follow each other
//   deal       how its rows are dealt to the requests, in order ({8, 4, 4}); empty: any deal of `rows`
//   from, upto the positions (the keys a row reads) this form is taken at, where the model's kernels change with
//              the depth; upto 0: no end
//   exact      a row's bits are the plain step's; a list that is not is left out under CopyAsk::deterministic
//   at_start   recorded when the copy is made; false: at its first use
//   bound      its launches are bound to the buffers of the requests that step in it: one recording a set of
//              requests (ListKey::requests), kept by the card engine up to `kept_sets` of them, the least used
//              dropped. False with several requests: one recording takes any requests through a table of rows
//   variants   the forms the family may run it in, picked a step by a part of its own (set_step's answer); 1: one
//   grouped    its recorder marks launches that run side by side (l0::CmdList::group): the list is recorded as one
//              that keeps its order but for those groups
//   whole      a step brings exactly `rows` rows: the table then has a list for every number of them
// A run occupies its share of the deal, and a step may bring fewer rows than a list that is not `whole` has: the
// family fills the rest itself in set_step, and the request's pages reach the rows occupied.
struct ListRow {
  static constexpr uint32_t kAny = UINT32_MAX;
  ListRole role = ListRole::Step;
  uint32_t rows = 1, kept = 0;
  uint32_t least = 0, most = 0;
  std::span<const uint8_t> deal{};
  uint32_t from = 0, upto = 0;
  bool exact = true, at_start = true, logits = true;
  bool bound = false;
  uint32_t kept_sets = 0, variants = 1;
  bool grouped = false, paged = false;
  uint32_t run = 0;   // the most rows of one run where no deal says it; 0: the list's
  bool whole = false;
  // Whether a copy that holds so many requests has a use for it: a table states every list with the requests it is for,
  // and leaves out those the copy cannot fill.
  constexpr bool held_by(uint32_t requests) const { return least <= requests; }
};
// The most rows of a table's lists that compute rows, chains and draft trees alike.
constexpr uint32_t most_rows(std::span<const ListRow> table) {
  uint32_t rows = 0;
  for (const ListRow& l : table)
    if (l.role == ListRole::Step || l.role == ListRole::Tree) rows = std::max(rows, l.rows);
  return rows;
}
// A list as it is named to the family: its row of the table (FamilyCard::lists) and the requests it is recorded
// for: one for a request's own list, none for a list that takes any requests through its table. A bound list is
// named with as many requests as its deal has places, in rising order: the ones that step and, where they are
// fewer, the lowest others, so that a copy's requests share one recording; a run has its request's place.
struct ListKey {
  uint32_t list = 0, variant = 0;
  uint8_t n = 0;
  std::array<uint8_t, kMostRequests> requests{};
  constexpr bool operator==(const ListKey&) const = default;
};

// A block of words a list reads and writes (ids in, positions, tables of rows, ids out, the failure words): in
// card memory, with the host's copy of it. The card engine records the copies in at the list's head and the copies
// out as the list's last commands, around the family's launches: one way for every model, and never a list of its
// own. A list names exactly the ranges it reads and writes: a copy out must not carry words of a request that is
// not in the list.
struct ListWords {
  void* card = nullptr;
  void* host = nullptr;
  size_t bytes = 0;
};

// The table of the requests' pages in card memory, where a model's kernels read a row's page from it: `entries`
// u32 a request, request after request, with the host's copy. The card engine writes an entry when the pool
// changes it and copies the changed entries to the card before the next submission. Null: the model has no such
// table.
struct PageTable {
  void* card = nullptr;
  uint32_t* host = nullptr;
  uint32_t entries = 0;
};

// --- a step, as data ---------------------------------------------------------------------------------------------

// One request's rows of a step: its position, the ids its rows read (the pending id first), a tree's parents (empty:
// a chain), the first row it has in the list, and its pages: the whole of its table, from its first position's on.
// A page holds mqb::mnemosyne::kKvPage positions in every model: the pool's pages are one size.
struct StepRun {
  uint32_t request = 0, pos = 0;
  std::span<const uint32_t> ids{};
  std::span<const uint8_t> parent{};
  uint32_t row0 = 0;
  std::span<const uint32_t> pages{};
};
// Where a list's answers lie on this card once it has ended. In the host's copy of the words: each row's best ids,
// `width` a row and best first (one: the argmax). `values`: what the card ranks them by where it holds a share of
// the head; null: it holds the head whole and every such card gives the same id. `takes`: this card computes none
// and takes the copy's. The rows' logits lie in card memory, `logits_row` bytes a row (null: the list keeps none).
struct StepRows {
  uint32_t rows = 0, width = 1;
  uint32_t* ids = nullptr;       // [rows][width]: read by the copy, then overwritten with the copy's
  uint32_t* values = nullptr;    // [rows][width] fp32 bits
  bool takes = false;
  const void* logits = nullptr;
  size_t logits_row = 0;
  uint32_t real = UINT32_MAX;    // ids from here on stand for no candidate
  uint32_t first = 0;            // added to each id that stands for one (ids counted from the card's own columns)
  uint32_t logits_first = 0;     // the column of a logits row's first value: where this card's share starts
  const StepRows* more = nullptr;   // the list's further rows, where they lie in a second block
};
// What a request keeps of its last step: the list it ran in, its first row there, the rows it had, the rows kept
// (the row at each depth of `path` where the step was a tree), the position before the step and the id that is
// pending next. Every step is followed by a keep of at least its first row, or by a Kept of 0 rows: nothing of the
// step is kept, which arrives only where the request's state is replaced or lost next (a reset, a restore, a failed
// call). A model whose next step reads what a keep writes hears of the dropped run that way.
struct Kept {
  ListKey list;
  uint32_t request = 0, row0 = 0, had = 0, rows = 0, pos = 0, next = 0;
  std::span<const uint8_t> path{};
};

// --- the model on one card ---------------------------------------------------------------------------------------

// A family's share of a model on card r of N: its weights, its buffers, its requests' state and its lists'
// bindings. The card engine owns the lists, their order in a submission, the positions and pending ids, the pages
// and every flow. What an answer may not do, for every call: submit, wait, keep a pointer into an argument, or
// take card memory after cards() returned other than a list's own scratch in record() and CardSeat::spare_bytes.
class FamilyCard {
 public:
  virtual ~FamilyCard() = default;

  // Asked once, when the copy is made: the lists this card can record for the copy, the table. The same on every
  // card of the copy.
  virtual std::span<const ListRow> lists() const = 0;
  // Asked once a list, before record(): the words the list reads and writes, range by range.
  virtual std::vector<ListWords> words(const ListKey& key) = 0;
  // Asked once a list, when it is recorded (ListRow::at_start, or its first use), and again when a drafter is
  // loaded or unloaded (the lists that write taps): the launches of the list into `into`, bound to the request's
  // state or, where it takes several requests, to the copy's tables. The card engine has recorded the words' copy
  // in before it and records the copy out and closes the list behind it; behind a Keep list's launches it lets the
  // SpeculationEngine record its own. `reach`: the position the step that asks for the list reaches (at the
  // start: the copy's first). A recorder names its layers to the list (CmdList::layer), which a profile's labels
  // carry. A throw leaves the list unrecorded and the card as it was. The answer: the position up to which this recording holds (UINT32_MAX: any); a step past it
  // has the list recorded again first.
  virtual uint32_t record(const ListKey& key, uint32_t reach, l0::CmdList& into) = 0;
  // Asked once, when the copy is made: the table of the requests' pages (PageTable; null: none).
  virtual PageTable page_table() { return {}; }

  // Asked before a step's lists are submitted, once a list of the step (Step and Tree lists; a Settle list with one
  // run without ids; a Keep list has its words from keep(), a Best list reads the step's rows): write what the list reads into the host's
  // copy of its words and into the family's host tables (ids, positions, row tables). Nothing may be written that
  // a list in flight reads. A throw must leave the words as they were. `key.variant` is 0 on the way in; the
  // answer is the variant of the list that runs this step (ListRow::variants). A bound list may name requests
  // that have no run in this step: the family keeps their state out of the list's way here.
  virtual uint32_t set_step(const ListKey& key, std::span<const StepRun> runs) = 0;
  // Asked after record(): where a list's answers lie, the same memory at every step of that list. A bound list
  // leaves each request's rows in that request's words: `run` is the place of the request in the key. A list
  // that takes any requests answers once (run 0) for all its rows.
  virtual StepRows step_rows(const ListKey& key, uint32_t run) = 0;
  // Asked right behind the submit of a step, on the thread that made it, before any wait: a part of the model that
  // feeds a list while it runs (rows read from a drive into a staging the lists wait for). It may block on its own
  // reads, never on the cards. Most models have none; a part that exists once a copy acts on its first card's call.
  virtual void fed(const ListKey& key, std::span<const StepRun> runs) {
    (void)key;
    (void)runs;
  }
  // Asked once a list of a step when its lists have ended, or have failed (`ended` false): put back what set_step
  // changed for requests that had no run.
  virtual void stepped(const ListKey& key, bool ended) {
    (void)key;
    (void)ended;
  }
  // A row of logits as the host read it, before a sampler sees it: a model that shapes its logits behind the head
  // does it here (in place). Asked a row a sampled request reads.
  virtual void shape_logits(std::span<float> row) const { (void)row; }

  // Asked once a call that keeps or drops rows, with every request's keep of that call: write the family's words
  // for them (which rows of a recurrent state count from now on, a table of {first row, rows, kept} a run) and name
  // the Keep lists that must run before the requests' next lists, in order (none where keeping needs no launch: a
  // step of one row keeps inside its own list; a model may also leave kept rows to the request's next list or its
  // Settle list, and then holds them a request, since other requests' steps run in between). A kept path's rows are in order once its Keep list has run. The
  // card engine puts those lists in front of the next submission; until then nothing else of these requests runs,
  // and a save, a restore and a prompt call of a request count as its next list: its Keep lists ride first. A Keep
  // list for any number of kept rows (ListRow::kAny) covers a whole step: it does not ride before every run of
  // that step has been kept or dropped, and a later keep() of the same step fills the rest of its table. A second
  // Kept of the same request and step, before its Keep list has ridden, replaces the first (a commit shortened):
  // the Keep list it names takes the place of the one named before, and a list named at several calls for one
  // step runs once.
  virtual void keep(std::span<const Kept> kept, std::vector<ListKey>& run) = 0;
  // Asked before a step of draft trees is submitted with the next round's draft behind it, at a gate the host opens once
  // it has said what is kept: the Keep lists that put any path kept of that step in order, appended in the order they
  // run. The card engine submits them at that gate, in front of the draft that reads the rows, so that the draft goes on
  // from a kept branch too; a list copies its words in when it starts, and keep() has written them by then. None: a
  // branch that is kept has its list in front of the next submission, and the draft is made again behind it.
  virtual void path_lists(const ListKey& step, std::span<const StepRun> runs, std::vector<ListKey>& run) const {
    (void)step, (void)runs, (void)run;
  }
  // Asked of such a step once its lists have ended or have failed, before anything is kept of it: the words of the lists
  // path_lists() named say that no row moves. What keep() writes into them comes behind. Of the runs only the requests
  // are read: the ids of a step that failed may be gone.
  virtual void no_path(const ListKey& step, std::span<const StepRun> runs) { (void)step, (void)runs; }
  // Asked before a save or a prompt call reads a request's state, once its Keep lists have ridden: whether the
  // state on the card is the request's state. False: the card engine runs the request's Settle list first.
  virtual bool settled(uint32_t request) const {
    (void)request;
    return true;
  }

  // A chat's bytes on this card, as pieces. Pieces only: the copies, their order and their waits are the copier's.
  // state_pieces(): the state of a request that stands at `pos`; `load`: the pieces are written; `snapshot`: the
  // state as the last prompt call kept it at the request's snapshot point, not the state now (a model whose card
  // still holds the rows behind a point names them; one that staged an image names the image). A tensor every card
  // holds whole is one piece in the image: named by card 0 for a save, by every card at the same place for a load.
  // The image has one layout whatever the cards. A reset zeroes what state_pieces(request, 0, load) names.
  // kv_pieces(): the K/V rows of positions [begin, end) that lie on `pages` (the request's table from `begin`'s
  // page on). page_pieces(): rows [0, rows) of one page in every K/V tensor, for any page of the pool, held by a
  // request or not: what the pool zeroes and copies.
  virtual void state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot,
                            std::vector<mqb::mnemosyne::CopyPiece>& out) = 0;
  virtual void kv_pieces(uint32_t begin, uint32_t end, std::span<const uint32_t> pages, bool load,
                         std::vector<mqb::mnemosyne::CopyPiece>& out) = 0;
  virtual void page_pieces(uint32_t page, uint32_t rows, std::vector<mqb::mnemosyne::CopyPiece>& out) = 0;
  // Asked once a save's copies of a state have ended, with the image in host memory: a model whose image holds words
  // no card has patches them here. And once a restore's copies have ended: what the host keeps beside the card's
  // state (a history rebuilt from the restored image).
  virtual void saved(uint32_t request, uint32_t pos, std::span<uint8_t> image) {
    (void)request, (void)pos, (void)image;
  }
  virtual void restored(uint32_t request, uint32_t pos, std::span<const uint8_t> image) {
    (void)request, (void)pos, (void)image;
  }
  // The rows before a request's position that its step writes K/V of (a head that drafts reads one row back; most
  // models 0): its pages reach that far back.
  virtual uint32_t kv_behind() const { return 0; }
  // The bytes of a state's image and of one position's rows on pages, for the whole copy. Rows a model keeps
  // outside the pages (a ring a request) are its state's. kv_key(): what a stored chat's rows must agree on with
  // the copy that takes it up again (their form).
  virtual size_t state_bytes() const = 0;
  virtual size_t kv_row_bytes() const = 0;
  virtual uint64_t kv_key() const = 0;
  // Asked whenever a request's place changes outside a step: after a reset (0, 0), a restore, a prompt, a host's
  // choice of the pending id. The family writes its words that say where the request stands.
  virtual void placed(uint32_t request, uint32_t pos, uint32_t pending) = 0;
  // A request's image rows for its next prompt and steps (null: none). Refused by a share built without them, and
  // where the rows' width is not the model's.
  virtual void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) {
    (void)request;
    (void)rows;
  }

  // The copy's K/V pool may grow into card memory another part of the model holds (weight copies of the prompt
  // pass, a cache of experts): room for `pages` more pages; the answer is the pages given. take_back(): the part
  // has its memory again. Both are asked while no list of the copy runs; who borrows when is the pool owner's. A
  // model with nothing to lend gives 0. lends(): the most it could give in all, and what it takes them from, as the
  // server's lines name it.
  struct Lends {
    uint32_t pages = 0;
    std::string_view from{};
  };
  virtual Lends lends() const { return {}; }
  virtual uint32_t lend_pages(uint32_t pages) {
    (void)pages;
    return 0;
  }
  virtual void take_back(uint32_t pages) { (void)pages; }

  // A model with host work that may only be done while no list of the copy runs, a held draft included (a table
  // its lists read rewritten, a request's buffers taken back from another part): wants_idle() says there is some,
  // and the card engine then asks idle() before its next submission with the cards idle, and before a restore's
  // copies and a reset write a request's buffers.
  virtual bool wants_idle() const { return false; }
  virtual void idle() {}

  // The family's layers as prompt units, and the rows a drafter reads of it: the interfaces of the two components
  // that own those flows. Asked once, when the copy is made. A drafter's own landings, memory and chat pieces are
  // the SpeculationEngine's, asked through Taps. `prompt`: the lists the prompt pass records on for this card, for
  // a model with a part of its own that feeds a prompt (copies of its own between the crossings, on the card's copy
  // list); most models read nothing of it.
  struct PromptLists {
    l0::CmdList* compute = nullptr;   // the card's prompt list, as its prompt units' commands go to it
    void* copy = nullptr;      // the card's copy list as UbersMeerFiber's lists hand it out (null: the card has none)
  };
  virtual mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) = 0;
  // Its prompt units mark launches that run side by side (l0::CmdList::group): the card's prompt list keeps its
  // order but for those groups, a barrier ahead of every other command. Asked before prompt_units().
  virtual bool prompt_grouped() const { return false; }
  virtual mqb::speculation::Taps& taps() = 0;

  // The card memory this share holds, by what it is for (the startup's memory lines). plan() answers the least the
  // share runs with; `host`: the weights that plan leaves in host memory (0: none), which a longer card would hold.
  // `int8`: the groups of FamilyInfo::int8_products whose int8 weights are among it, which are the ones the prompt pass
  // multiplies in int8. `later`: host memory that prompt calls take as they first need it (the images of the states kept
  // at snapshot points), which a start leaves free; memory() alone says it.
  struct Memory {
    size_t weights = 0, kv = 0, state = 0, scratch = 0, host = 0, later = 0;
    std::vector<std::string_view> int8{};
  };
  virtual Memory memory() const = 0;
};

// --- the plug-in -------------------------------------------------------------------------------------------------

struct Limits;   // model/limits.h

// Products of a layer that the int8 prompt pass multiplies in int8; all others of that pass, and every one of the bf16
// pass, multiply in bf16. Int8 rounds a row otherwise than bf16 does, so nothing but the pass and the number of cards
// chooses between them: not the memory left, the context, the requests, the drafter or which card it is. What the room
// decides is which weights stay unpacked on a card, the same bytes a chunk unpacks where they do not.
struct Int8Products {
  std::string_view products;
  uint32_t from_cards = 1;   // on copies of so many cards and more
};

// What a model is, for the programs and the components that ask instead of naming it.
struct FamilyInfo {
  std::string_view name;            // as a user reads it
  const Settings* settings = nullptr;
  uint32_t vocab = 0, vocab_used = 0;
  uint32_t trained_context = 0;
  // A text in its tokenizer.json's pre-tokenizer that another model's file with as many ids has not (empty: none is known).
  std::string_view tokenizer_text{};
  // What exists for it (the numbers of cards a copy can be shared by are its settings'): the requests a card holds at
  // once at most, the drafters (the SpeculationEngine's kinds), the prompt passes, the K/V forms a user may choose between
  // (empty: one form of the model's own), image rows.
  uint32_t requests_a_card = 1;
  std::span<const uint32_t> drafters{};
  std::span<const PromptPass> passes{};
  const Limits* limits = nullptr;         // what its settings may ask of it, its widest prompt chunk among it
  std::span<const Int8Products> int8_products{};
  std::span<const KvForm> kv_forms{};
  bool media = false;
  // The model writes: its requests go on id by id behind their prompt. False: a request is answered by the rows
  // its prompt pass hands back (mqb::prefill::Run::reads) and leaves nothing on the cards: such a model has no decode
  // lists, no K/V pages, no state and no drafter, and every flag that only means something to a writing model is
  // refused for it by that reason.
  bool writes = true;
  // It answers the chat routes. False: its own routes alone (ModelFamily::routes).
  bool chat = true;
  // The names of the model's own options (where a part of it can lie, how a table of it is read).
  std::span<const std::string_view> options{};
};

// A table of rows that a model reads by a prompt's ids. All zero: the checkpoint has none.
struct HostTable {
  size_t bytes = 0;         // in host memory
  size_t on_drive = 0;      // what host memory holds of it where its rows are read from the drive
  bool from_drive = true;   // the drive and the files' form let its rows be read there
  size_t beside = 0;        // the start's other weights in host memory: experts on no card, the embedding
};

// The groups of products a copy on `cards` cards multiplies in int8 in this pass: what each card's share holds.
inline std::vector<std::string_view> int8_products(const FamilyInfo& info, PromptPass pass, uint32_t cards) {
  std::vector<std::string_view> out;
  if (pass == PromptPass::L0Int8)
    for (const Int8Products& p : info.int8_products)
      if (cards >= p.from_cards) out.push_back(p.products);
  return out;
}

// `ask` with the rows of a prompt chunk that a copy on `cards` cards is planned with first: as asked, else the settings'
// (Cut::width). A model that does not write reads a request whole in one chunk, so none is longer than the longest request.
inline CopyAsk settled(const FamilyInfo& info, CopyAsk ask, uint32_t cards) {
  const Cut* const cut = info.settings ? info.settings->prompt.cut.find(cards) : nullptr;
  if (ask.chunk_rows != 0 || cut == nullptr) return ask;   // (not a split of the model's: check_ask names it)
  ask.chunk_rows = cut->start_rows(ask.requests);
  if (!info.writes) ask.chunk_rows = std::min(ask.chunk_rows, ask.max_len);
  return ask;
}

class ModelFamily {
 public:
  virtual ~ModelFamily() = default;
  virtual const FamilyInfo& info() const = 0;
  // Whether a checkpoint is this model's.
  virtual bool takes(const CheckpointFacts& checkpoint) const = 0;
  // What a copy's decode lists cross the cards through on `cards` cards; nothing on one card.
  virtual CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const = 0;
  // The card memory the share of card `rank` of `cards` needs, before anything is loaded: the plan's input.
  virtual FamilyCard::Memory plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                                  uint32_t cards) const = 0;
  // What a drafter's plan asks of that share before there is one: the taps it will have, with no memory behind them
  // (mqb/speculation/planned_taps.h), and in `room` how the images of its prompt pass bound the rows behind a
  // snapshot point (Room::image .. images, requests). Null: a family that takes no drafter with memory of its own.
  virtual std::shared_ptr<mqb::speculation::Taps> beside(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                                                    uint32_t cards, mqb::prefill::Room& room) const {
    (void)checkpoint, (void)ask, (void)rank, (void)cards, (void)room;
    return {};
  }
  // What a start of `ask` holds with a prompt scratch of ask.chunk_rows rows (model/chunk_width.h), `spare` the bytes each
  // card has beside plan()'s: for a model that fills them with weights which may also lie in host memory.
  virtual AtWidth at_width(const CheckpointFacts& checkpoint, const CopyAsk& ask, std::span<const size_t> spare) const {
    (void)checkpoint, (void)ask, (void)spare;
    return {};
  }
  // The model's table of rows that may lie in host memory or be read from the drive, for a start of `ask` with `spare`
  // bytes a card beside plan()'s (mqb/serve/host_table.h).
  virtual HostTable host_table(const CheckpointFacts& checkpoint, const CopyAsk& ask, std::span<const size_t> spare) const {
    (void)checkpoint, (void)ask, (void)spare;
    return {};
  }
  // How a copy's K/V pool grows where the model keeps things it can do without in the card memory the pool's last
  // pages would take (FamilyCard::lends): `start` pages from the start (what CopyAsk::pool_pages is then asked with),
  // the others `step` at a time by lend_pages, on `cards` cards (a page is a card's share of its rows, so a loan
  // has other pages on two cards than on one). step 0: all the pages are there from the start. The program that
  // sizes the pool asks it with `start`; a copy's loans are `step` pages each.
  struct PoolGrowth {
    uint32_t start = 0, step = 0;
  };
  virtual PoolGrowth pool_growth(const CopyAsk& ask, uint32_t cards) const {
    (void)ask, (void)cards;
    return {};
  }
  // The model's shares on the cards of a copy, one a seat in rank order: the checkpoint read once and each card's
  // share streamed to it, buffers made, nothing recorded.
  virtual std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx,
                                                         const CheckpointFacts& checkpoint, const CopyAsk& ask,
                                                         std::span<const CardSeat> seats) const = 0;
  // The model's side of media input for files of `ask.kind` (mqb/media_tower/units.h): the checkpoint's tower and processor at
  // the bounds asked, nothing loaded. Null: the checkpoint has no tower for them, or the model takes none.
  virtual std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const {
    (void)ask;
    return nullptr;
  }
  // The model's own routes (model/routes.h), with the checkpoint's host files read (tokenizer, calibration);
  // `media`: its units, for the rows a file takes in a prompt. Null: none.
  virtual std::unique_ptr<Routes> routes(const CheckpointFacts& checkpoint,
                                         std::span<mqb::media_tower::Units* const> media) const {
    (void)checkpoint, (void)media;
    return nullptr;
  }
};

}  // namespace model
