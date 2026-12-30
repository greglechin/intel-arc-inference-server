#pragma once
// A model's settings: what the engine was measured to run best with, one file a model as its users name it
// (src/model/<model>/config.jsonc), read into `Settings` while the program is compiled (common/jsonc_reflect.h). A file
// that lacks a field, names one `Settings` does not have or holds a value of the wrong kind stops the build with the
// file, the line, the field and the reason.
//
// A value that depends on how many cards share one copy of the model stands by split (1, 2, 4 or 8 cards; a start is
// split x copies). A split a file names no value for has none: `at` refuses it, it never takes another split's.
// A measured choice names what it rests on (`Source`): the driver, the card and the day it was measured with, or that
// it is an estimate no pair was timed for.
//
// Two models of one engine have a file each. A value the checkpoint's own config.json holds, one a flag sets and one
// computed at the start are not settings.
//
// Every field names who holds its value (model/holders.h): its own rule, or a limit of the model's plug-in, which the
// family's build holds the file to (model/limits.h).
#include <array>
#include <cstdint>
#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common/enum_reflect.h"
#include "common/jsonc_reflect.h"
#include "embeds/model_settings.h"   // the files' hashes: a compiler cache does not see what #embed reads
#include "model/holders.h"
#include "mqb/chat/settings.h"
#include "mqb/experts/settings.h"
#include "mqb/media_tower/settings.h"

namespace model {

// The numbers of cards that share one copy of a model.
inline constexpr std::array<uint32_t, 4> kSplits{1, 2, 4, 8};

// A value for each split the file names: "1", "2", "4", "8" as the object's fields.
template <class T>
struct BySplit {
  static constexpr std::array<uint32_t, 4> kKeys = kSplits;
  std::array<std::optional<T>, 4> v{};
  constexpr const T* find(uint32_t split) const {
    for (size_t i = 0; i < kKeys.size(); ++i)
      if (kKeys[i] == split && v[i]) return &*v[i];
    return nullptr;
  }
  // The split's value; a split without one is refused (in a constant expression: does not build).
  constexpr const T& at(uint32_t split) const {
    if (const T* t = find(split)) return *t;
    throw std::runtime_error("the model's settings hold no value for " + std::to_string(split) +
                             " cards sharing one copy of it");
  }
};

// How a copy of the model lies on the number of cards it is split over.
struct Split {
  // under "2" alone: four cards become two pairs from so many requests on, each running half of them; 0: they do not
  [[=Rule{}, =common::jsonc::Range{0, 64}]] uint32_t pairs_from = 0;
};
// The splits the model runs on: a number of cards without an entry is not one a copy of it lies on.
struct Splits : BySplit<Split> {
  constexpr std::string_view refusal() const {
    bool any = false;
    for (size_t i = 0; i < kKeys.size(); ++i) {
      if (!v[i]) continue;
      any = true;
      if (v[i]->pairs_from != 0 && kKeys[i] != 2) return "has a pairs_from under a split other than 2";
    }
    return any ? "" : "names no split";
  }
};

enum class Basis {
  Measured [[=common::Name("measured")]],   // a timed pair decided it
  Estimate [[=common::Name("estimate")]],   // no pair was timed for this value
};

// What a value rests on. A measured one names the compute runtime's version, the card and the day.
struct Source {
  [[=Told{}]] Basis basis;
  [[=Told{}]] std::optional<std::string_view> driver{};
  [[=Told{}]] std::optional<std::string_view> card{};
  [[=Told{}]] std::optional<std::string_view> date{};
  constexpr std::string_view refusal() const {
    return basis == Basis::Measured && !(driver && card && date) ? "is measured and names no driver, card or date"
                                                                   : "";
  }
};

// Numbers of requests, both ends included.
struct Requests {
  [[=Rule{}, =common::jsonc::Range{1, 64}]] uint32_t least;
  [[=Takes{Limit::Requests}, =common::jsonc::Range{1, 64}]] uint32_t most;
  constexpr bool has(uint32_t n) const { return n >= least && n <= most; }
  constexpr std::string_view refusal() const { return least > most ? "has its least above its most" : ""; }
};

// A step has the next round's draft submitted behind its verify at these numbers of requests, one or several: where its
// texts are measured to be written faster than with the draft after the commits. At any other number a round drafts after
// them; null: at no number. A server that measures its own rounds starts with these answers. Each step asks with the
// requests that go on, so where their number leaves the range the draft made is still used and none is made behind that
// step. The ids are the same either way.
struct DraftBehind {
  std::optional<Requests> requests;
  Source source;
  constexpr bool has(uint32_t n) const { return requests && requests->has(n); }
};

// The share of its plain speed below which no request falls (mqb/berghain/planner.h): what it would write in rounds without
// drafts beside the same requests. 1: no request pays for the drafts of the others; lower: more text in total, and the
// requests whose drafts are seldom kept write that much slower; 0: nothing is held. The ids are the same either way.
struct PlainShare {
  [[=Rule{}]] double share;
  Source source;
  constexpr std::string_view refusal() const { return share >= 0 && share <= 1 ? "" : "has a share outside 0 to 1"; }
};

// The weights' card memory with the driver's compression or without. Quantised weights do not shrink, and a model whose
// step reads almost only weights writes faster from memory the driver does not compress; all other memory keeps the
// compression. The value is one for the process (l0::compress_weights): a program that opened two models would run both
// with the one set last.
struct Compression {
  [[=Free{}]] bool on;
  Source source;
};

struct Memory {
  BySplit<Compression> compression;
};

struct Choices {
  BySplit<DraftBehind> draft_behind_verify;
  BySplit<PlainShare> plain_share;
  // Whether a request's drafts may branch (mqb/draft_tree/draft_tree.h): the lists that verify trees are recorded, and a
  // round weighs a tree's likeliest nodes against its trunk by the measured step times. false: every draft is a tree
  // without branches, and nothing of trees is recorded or given memory. The ids are the same either way.
  [[=Takes{Limit::Trees}]] bool draft_trees;
};

// The prompt pass where several cards share a copy: the work between the big products (norms, residual adds, scales)
// reads whole rows, and a chunk long enough has each card do a run of the rows and send them on
// (mqb/fiber/ubers_meer_fiber.h). Whether that reads a prompt faster depends on the prompt pass, on the chunk's
// rows and on how many chunks the walk has in flight (a crossing of a lone chunk has no other chunk's work to run
// beside): each pass has the range of rows it is on for, or none - every chunk then crosses whole. The grid
// follows from the model's kernels and is the same for both passes.
struct RowRange {
  [[=Free{}]] uint32_t min_rows;                     // a chunk of fewer rows: every card computes every row
  [[=Rule{}]] std::optional<uint32_t> max_rows{};    // and one of more rows; none: no upper end
  [[=Free{}]] std::optional<uint32_t> max_chunks{};  // and a chunk of a walk of more chunks; none: any number
  Source source;
  constexpr bool has(uint32_t rows, uint32_t chunks) const {
    return rows >= min_rows && (!max_rows || rows <= *max_rows) && (!max_chunks || chunks <= *max_chunks);
  }
  constexpr std::string_view refusal() const {
    return max_rows && *max_rows < min_rows ? "has its max_rows below its min_rows" : "";
  }
};
struct RowSplit {
  [[=Takes{Limit::SplitL0}]] std::optional<RowRange> l0;            // the lossless pass's rows; null: none
  [[=Takes{Limit::SplitL0Int8}]] std::optional<RowRange> l0_int8;   // the int8 pass's
  [[=Rule{}]] uint32_t step = 1;                // a cut is a multiple of it
  [[=Takes{Limit::Tile}]] uint32_t tile = 0;    // from tile_rows rows on a cut is the multiple of tile nearest ...
  [[=Free{}]] uint32_t tile_rows = 0;           // ... the even share
  [[=Takes{Limit::Back}]] uint32_t back = 0;    // the rows before its own that a card's rows read, inside the same prompt
  [[=Takes{Limit::Last}]] uint32_t last = 0;    // each prompt's last rows that every card reads
  constexpr const RowRange* rows(bool int8_pass) const {
    const std::optional<RowRange>& r = int8_pass ? l0_int8 : l0;
    return r ? &*r : nullptr;
  }
  constexpr std::string_view refusal() const {
    return step == 0 ? "has a step of 0" : "";
  }
};

// The form in which the rows of a partial sum cross between cards: bf16 rows, or int8 rows with a scale a 64 columns.
enum class SumForm {
  Bf16 [[=common::Name("bf16")]],
  Int8 [[=common::Name("int8")]],
};

// How a card's compute list waits for rows that cross: on the copy's event, or on a word in the card's own memory
// that the copy list writes behind the copy (l0::SyncEventPool's arrivals).
enum class Wait {
  Event [[=common::Name("event")]],
  Word [[=common::Name("word")]],
};

// The prompt pass's exchange between the cards sharing a copy (mqb/fiber/ubers_meer_fiber.h): how many chunks
// are in flight, how a compute list waits for a crossing, and the form of the partial sums on each pass. In which order
// the chunks' units run follows from the units (mqb/prefill/order.h).
inline constexpr uint32_t kMostLanes = 8;
struct Exchange {
  // the chunks in flight, each with buffers of its own
  [[=Takes{Limit::Lanes}, =common::jsonc::Range{1, kMostLanes}]] uint32_t lanes;
  [[=Takes{Limit::Waits}]] Wait waits;
  [[=Takes{Limit::SumsL0}]] SumForm sums_l0;            // the lossless pass's
  [[=Takes{Limit::SumsL0Int8}]] SumForm sums_l0_int8;   // the int8 pass's
  Source source;
  constexpr SumForm sums(bool int8_pass) const { return int8_pass ? sums_l0_int8 : sums_l0; }
};

// How a prompt is cut into chunks and calls (mqb/prefill/cut.h's Cut, whose fields say what each does; `lanes` is
// the exchange's). A value a pass has for itself stands under the pass.
struct CutRows {
  // the rows a prompt had to read when its reading began, from this many on ...
  [[=Rule{}]] uint32_t from;
  // ... a chunk's most rows (the card's scratch may hold fewer): held to the limit of the list it stands in
  [[=Free{}]] uint32_t rows;
};
// `margin` 0: the pass keeps no state before a prompt's end, where a next turn would go on: a row's bits depend on the
// chunk it is read in, and a prompt cut there would round apart from one that is not.
struct CutPass {
  // a run that goes on in the next chunk is cut on one of it
  [[=Rule{}, =common::jsonc::Range{1, 65536}]] uint32_t multiple;
  // a run whose cut has at most so many rows goes whole to the next chunk; 0: any is cut
  [[=Free{}]] uint32_t whole = 0;
  [[=Free{}]] uint32_t least = 0;    // the fewest rows worth a call of their own, but for a prompt's end
  [[=Free{}]] uint32_t tail = 0;     // the snapshot points lie a block apart over the prompt's last `tail` rows
  [[=Free{}]] uint32_t margin = 0;   // the grid point before a prompt's end lies at least so many rows before it
  // the rows of a call that may follow snapshot points kept in an image; none: a point anywhere in a call is kept
  [[=Free{}]] uint32_t image_back = 0;
};
// The rows a start plans the prompt scratch for before it looks for room: the width of a chunk at these numbers of
// requests at once; none: at every number.
struct CutStart {
  [[=Free{}]] uint32_t rows;            // held to the limit of the list it stands in
  std::optional<Requests> requests{};
};
// A width past Cut::width that a start plans its scratch for in its place, where the cards have the room. The pool of K/V
// pages is settled first; then the widest entry is taken that every card holds with `room_mb` free beside it, and that costs
// the start no more than it says of what the model holds at the width `over` (ModelFamily::at_width). Weights that all
// lie on the cards at `over` stay there, unless the entry says `leaves`. Calls beside requests that write stay as short as the rounds cut them.
struct CutWidth {
  [[=Free{}]] uint32_t rows;            // held to the limit of the list it stands in
  [[=Rule{}]] uint32_t over = 0;        // none: the room alone decides
  [[=Free{}]] bool next = false;        // only where `over` itself is taken
  [[=Free{}]] uint32_t room_mb = 0;
  [[=Free{}]] bool leaves = false;      // weights that all lay on the cards at `over` may leave them for it, within step_pct
  [[=Free{}]] bool from_pool = false;   // the pool gives pages up for it, where one request still reaches as far
  [[=Free{}]] uint32_t most_len = 0;    // up to so many positions in the pages of the start; none: any
  [[=Free{}]] bool whole = false;       // only with every weight on the cards
  [[=Free{}]] bool held = false;        // and none of the weights kept in a second form given up
  [[=Free{}]] std::optional<double> step_pct{};   // a decode step may take so much longer; none: any
};
constexpr std::string_view wider_refusal(const common::jsonc::List<CutWidth, 4>& w) {
  for (size_t i = 0; i < w.size(); ++i)
    if ((i != 0 && w[i].rows <= w[i - 1].rows) || w[i].over >= w[i].rows || (w[i].next && w[i].over == 0))
      return "has wider widths that do not rise, or one weighed against none narrower";
  return "";
}
// A pass whose chunks read faster the wider they are (its weights are requantised once a chunk): its own table of a
// chunk's rows, and its own wider widths.
struct CutWide {
  [[=Takes{Limit::RowsInt8}]] common::jsonc::List<CutRows, 4> rows{};     // rising by `from`
  [[=Takes{Limit::RowsInt8}]] common::jsonc::List<CutWidth, 4> wider{};   // rising by `rows`
  constexpr std::string_view refusal() const {
    for (size_t i = 0; i < rows.size(); ++i)
      if (i == 0 ? rows[i].from != 0 : rows[i].from <= rows[i - 1].from) return "has rows that do not start at 0 and rise";
    return wider_refusal(wider);
  }
};
// Three things are said of a chunk's rows: `width`, the scratch a start plans first, by the requests at once; `wider`, the
// scratches it may take instead where there is room; `rows`, how much of the scratch a chunk uses, by the prompt's length.
struct Cut {
  // for every number of requests first, then those that differ: the last entry that has the number is taken
  [[=Takes{Limit::Rows}]] common::jsonc::List<CutStart, 4> width;
  [[=Takes{Limit::Rows}]] common::jsonc::List<CutWidth, 4> wider{};   // rising by `rows`; none: `width` alone
  [[=Takes{Limit::Rows}]] common::jsonc::List<CutRows, 4> rows{};   // rising by `from`; none: the scratch's rows
  std::optional<CutWide> wide_l0_int8{};    // the int8 pass's own; none: it reads and starts as `rows` and `wider` say
  [[=Free{}]] uint32_t slack = 0;
  [[=Takes{Limit::Joined}]] bool joined;
  [[=Free{}]] uint32_t even = 0;
  [[=Free{}]] uint32_t even_from = 0;
  [[=Takes{Limit::Runs}, =common::jsonc::Range{1, 64}]] uint32_t runs;
  [[=Rule{}]] uint32_t block;
  [[=Rule{}]] uint32_t grid;
  [[=Rule{}]] uint32_t stride = 0;       // none: the rows a call has in flight, in whole blocks
  CutPass l0;                               // the lossless pass's
  CutPass l0_int8;                          // the int8 pass's
  Source source;
  // Under --deterministic the int8 pass rounds a row alike in any chunk, as the lossless one does, and is cut as it is.
  constexpr const CutPass& pass(bool int8_pass, bool deterministic) const {
    return int8_pass && !deterministic ? l0_int8 : l0;
  }
  // The scratch's rows a start with so many requests at once plans first.
  constexpr uint32_t start_rows(uint32_t requests) const {
    uint32_t of = 0;
    for (const CutStart& w : width)
      if (!w.requests || w.requests->has(requests)) of = w.rows;
    return of;
  }
  constexpr std::string_view refusal() const {
    if (width.size() == 0 || width[0].requests) return "has no width for every number of requests";
    for (size_t i = 0; i < width.size(); ++i)
      if (width[i].rows == 0 || (i != 0 && !width[i].requests)) return "has a width of no rows, or a second one for every number of requests";
    for (size_t i = 0; i < rows.size(); ++i)
      if (rows[i].rows == 0 || (i == 0 ? rows[i].from != 0 : rows[i].from <= rows[i - 1].from))
        return "has rows that do not start at 0 and rise, or a chunk of none";
    if (grid == 0 || block == 0 || block % grid != 0 || stride % block != 0)
      return "has a block that is no multiple of its grid, or a stride that is none of its block";
    return wider_refusal(wider);
  }
};

// The form a chat's K/V rows on pages are kept in, where a model offers a choice.
enum class KvForm : uint8_t {
  Bf16 [[=common::Name("bf16")]],
  Int8 [[=common::Name("int8")]],
};

// The one K/V form a model's int8 prompt pass runs on, and why it runs on no other: a start with the pass takes it, and
// one that asks for another is refused by this reason.
struct Int8Cache {
  [[=Rule{}]] KvForm form;
  [[=Told{}]] std::string_view reason;
  constexpr std::string_view refusal() const { return reason.empty() ? "names no reason" : ""; }
};

// What the int8 prompt pass gains and gets wrong on this model, as the line at the start says it (docs/benchmarks.md).
struct Int8Line {
  [[=Told{}]] std::string_view faster;   // how much faster than the bf16 pass it reads a prompt
  [[=Told{}]] std::string_view copies;   // what it wrote wrong where the model copies exact text from a prompt
  std::optional<Int8Cache> cache{};      // none: it runs on every K/V form the model has
};

// Up to `rows` rows of a chunk the bf16 pass multiplies with the int4 weights directly; above, it unpacks them first.
struct DirectRows {
  [[=Rule{}, =common::jsonc::Range{1, 1024}]] uint32_t rows;
  Source source;
};
// The cards sharing a copy split the block selection of a chunk of at least `min_rows` rows that starts at position
// `from` or later.
struct Selection {
  [[=Free{}]] uint32_t min_rows;
  [[=Free{}]] uint32_t from;
  Source source;
};
// A prompt call over the cards sharing a copy takes the kernels' binaries for short calls where its first chunk has
// fewer than `rows` rows or starts at position `from` or later.
struct ShortCalls {
  [[=Free{}]] uint32_t rows;
  [[=Free{}]] uint32_t from;
  Source source;
};
// The rows of one call of the delta net in the prompt pass; the bits are the same at any number.
struct RecurrentCall {
  [[=Rule{}, =common::jsonc::Range{64, 16384}]] uint32_t rows;
  Source source;
};
// Up to `rows` rows of a chunk the int8 pass multiplies in bf16, as the bf16 pass does: it decides those rows' bits.
struct Int8Bf16 {
  [[=Free{}]] uint32_t rows;
  Source source;
};

struct Prompt {
  std::optional<Int8Line> int8{};   // none: what it changes is not measured
  std::optional<BySplit<DirectRows>> direct_rows;            // null: the model has one way at every size
  std::optional<BySplit<Selection>> selection;               // null: no block selection is shared
  std::optional<BySplit<ShortCalls>> short_calls;            // null: the kernels have one binary for both
  std::optional<BySplit<RecurrentCall>> recurrent_call_rows;   // null: no delta net
  std::optional<BySplit<Int8Bf16>> int8_bf16_rows;           // null: the int8 pass multiplies in int8 at every size
  BySplit<RowSplit> row_split;
  BySplit<Exchange> exchange;
  BySplit<Cut> cut;
};

// The drafters as a settings file names them; the values are the SpeculationEngine's numbers of its kinds.
enum class DrafterKind : uint32_t {
  DFlash2 [[=common::Name("dflash2")]] = 1,
  DSpine [[=common::Name("dspine")]] = 2,
  DSpark [[=common::Name("dspark")]] = 3,
  Mtp [[=common::Name("mtp")]] = 4,
};

// A release that a drafter was made from and that has a newer replacement: the start names what replaces it.
struct Outdated {
  [[=Told{}]] std::string_view source;   // the release's repo id
  [[=Told{}]] std::string_view newer;    // what replaces it
  [[=Told{}]] std::string_view repo;     // ... and the repo to download
};

// A block drafter the model runs, as its checkpoint's config.json must describe it (mqb/speculation/kinds/dflash/dflash.h,
// check_drafter): what its kernels are compiled for and which rows of the model it reads. A field with a value here is
// one most drafters share.
struct BlockDrafter {
  [[=Takes{Limit::Drafters}]] DrafterKind kind;
  [[=Rule{}]] uint32_t hidden;                         // its rows' width, the model's
  [[=Rule{}]] common::jsonc::List<uint32_t, 3> heads;  // of the queries, of the keys and values, the values a head
  [[=Rule{}]] uint32_t inter;                          // its MLP's width
  [[=Rule{}]] uint32_t layers = 5;
  [[=Rule{}]] common::jsonc::List<uint32_t, 8> taps;   // the model's layers whose outputs it reads, rising
  [[=Rule{}]] uint32_t block;                          // the rows it drafts at once, the newest id's among them
  [[=Rule{}]] uint32_t window;                         // the positions a row of a layer attends to
  [[=Rule{}]] uint32_t whole_layers = 0;               // the last layers, which attend to every position, without RoPE
  [[=Rule{}]] bool window_at_most = false;             // a smaller window is run too
  [[=Rule{}]] bool readout = false;                    // a tap is what the next layer reads, behind its norm; else the output
  [[=Rule{}]] uint32_t conv = 2;                       // the rows its convolutions reach over
  [[=Rule{}]] uint32_t picks = 16;                     // the candidates of a row its selector scores
  [[=Rule{}]] bool causal = false;                     // a row of the block attends to those before it alone
  [[=Rule{}]] uint32_t vocab;                          // the rows of the embedding it shares with the model
  [[=Rule{}]] uint32_t mask = 0;                       // the id of the rows to fill in; 0: any id below `live`
  [[=Rule{}]] uint32_t live = 0;
  [[=Rule{}]] uint32_t of_layers = 0;                  // the layers it was trained over, where it states them; 0: not held
  [[=Rule{}]] uint32_t rank = 256;                     // of its selector, or of its code bridge
  [[=Rule{}]] uint32_t code = 0;                       // the code bridge's width
  [[=Rule{}]] double softcap = 0;                      // of a pick's score, behind the correction; 0: none there
  [[=Rule{}]] double eps = 1e-6;                       // its norms'
  // the checkpoints of it a user can download, the preferred first; none: no release of it is named
  [[=Told{}]] common::jsonc::List<std::string_view, 4> repos{};
  [[=Told{}]] common::jsonc::List<Outdated, 4> outdated{};
  constexpr std::string_view refusal() const {
    if (kind != DrafterKind::DFlash2 && kind != DrafterKind::DSpine) return "is of a kind without a checkpoint of its own";
    if (heads.size() != 3) return "has heads that are not three numbers: the queries', the keys', the values a head";
    if (taps.size() == 0) return "reads no layer of the model";
    for (size_t i = 1; i < taps.size(); ++i)
      if (taps[i] <= taps[i - 1]) return "has taps that do not rise";
    if ((mask == 0) == (live == 0)) return "names its mask by neither an id nor the ids it is one of, or by both";
    if (whole_layers >= layers) return "has no layer with a window";
    return hidden != 0 && inter != 0 && layers != 0 && conv != 0 && picks != 0 && block > 1 && window != 0 && vocab != 0 && rank != 0 && eps > 0
               ? "" : "has a size that is not positive";
  }
};

// What the copy's lists take, in ms: the times a server's rounds are planned with until it has timed its own
// (mqb/berghain/book.h). Each entry holds a time for every one of Prices::depths, or one time for all of them; `basis`
// where an entry rests on something else than the block does.
using Times = common::jsonc::List<double, 4>;
// A step over `rows` rows of `requests` requests, for every list of that shape. A list of rows between two entries of
// as many requests takes the time on the line through them; a number of requests without entries takes the nearest that
// has some. `kv8`: with K/V rows of int8 where that differs.
struct StepPrice {
  [[=Free{}]] uint32_t rows;
  [[=Takes{Limit::Requests}]] uint32_t requests = 1;
  [[=Rule{}]] Times ms;
  [[=Rule{}]] Times kv8{};
  [[=Told{}]] std::optional<Basis> basis{};
};
// A drafter's pass of `rows` rows; for a drafter that drafts a step at a time, one of its steps.
struct PassPrice {
  [[=Takes{Limit::Drafters}]] DrafterKind kind;
  [[=Free{}]] uint32_t rows;
  [[=Takes{Limit::Requests}]] uint32_t requests = 1;
  [[=Rule{}]] Times ms;
  [[=Told{}]] std::optional<Basis> basis{};
};
// A prompt call of `rows` rows, its requests' together, whose deepest position is `depth`.
struct CallPrice {
  [[=Free{}]] uint32_t rows;
  [[=Free{}]] uint32_t depth = 0;
  [[=Free{}]] double ms;
};
struct Prices {
  [[=Free{}]] double rest = 0.4;    // the host between two rounds
  [[=Free{}]] double trees = 0.25;  // what a list of trees takes over the same list of chains
  [[=Rule{}]] common::jsonc::List<uint32_t, 4> depths;
  common::jsonc::List<StepPrice, 72> steps{};   // none: the model does not write
  common::jsonc::List<PassPrice, 24> passes{};
  common::jsonc::List<CallPrice, 24> calls_l0;        // the lossless prompt pass's
  common::jsonc::List<CallPrice, 24> calls_l0_int8;   // the int8 pass's
  std::optional<Source> calls_source{};   // of the prompt calls, where it is not the block's
  Source source;
  constexpr std::string_view refusal() const {
    for (size_t i = 1; i < depths.size(); ++i)
      if (depths[i] <= depths[i - 1]) return "has depths that do not rise";
    const auto fits = [&](const Times& t) { return t.size() == 1 || t.size() == depths.size(); };
    for (const StepPrice& s : steps)
      if (!fits(s.ms) || (s.kv8.size() != 0 && !fits(s.kv8))) return "has a step without a time for each depth";
    for (const PassPrice& p : passes)
      if (!fits(p.ms)) return "has a pass without a time for each depth";
    return calls_l0.size() == 0 ? "names no prompt call" : "";
  }
};

// The n-gram table read from the drive (--n-gram-location ssd).
struct Ngram {
  [[=Rule{}, =common::jsonc::Range{1, 1024}]] uint32_t reader_threads;   // reads in flight at the drive
  [[=Rule{}, =common::jsonc::Range{8, 1u << 30}]] uint32_t cache_rows;   // the table's rows kept in host memory
};

struct Settings {
  [[=Told{}]] std::string_view name;   // as the start's lines name the model
  // How its chats are written and its answers read: the name of a format the registry knows (model/registry.h);
  // none: it answers no chat route.
  [[=Told{}]] std::string_view chat_format{};
  Splits splits;
  // the requests at once a card
  [[=Takes{Limit::Requests}, =common::jsonc::Range{1, 64}]] uint32_t requests_a_card;
  Memory memory;
  Prompt prompt;
  Choices choices;
  BySplit<Prices> prices;
  mqb::media_tower::Towers media{};    // none: the model reads text alone
  common::jsonc::List<BlockDrafter, 4> drafters{};   // none: no drafter with a checkpoint of its own runs beside it
  std::optional<mqb::experts::Settings> experts;   // null: every expert lies on the cards, or it has none
  std::optional<Ngram> ngram;                     // null: it has no n-gram table
  mqb::chat::Sampling sampling{};

  // The numbers of cards a copy of the model can lie on, rising.
  constexpr common::jsonc::List<uint32_t, 4> cards() const {
    common::jsonc::List<uint32_t, 4> out{};
    for (const uint32_t n : kSplits)
      if (splits.find(n)) out.v[out.n++] = n;
    return out;
  }

  // The layers whose outputs the model's drafter of `kind` reads; empty: it describes none.
  constexpr std::span<const uint32_t> taps(DrafterKind kind) const {
    for (const BlockDrafter& d : drafters)
      if (d.kind == kind) return {d.taps.begin(), d.taps.size()};
    return {};
  }
};
inline constexpr Check kSettingsHeld = held<Settings>("src/model/settings.h");
static_assert(kSettingsHeld.ok, kSettingsHeld.error);

namespace settings_text {
inline constexpr char kMuse15[] = {
#embed "muse15/config.jsonc"
};
inline constexpr char kQwen38[] = {
#embed "qwen38/config.jsonc"
};
inline constexpr char kQwen4[] = {
#embed "qwen4/config.jsonc"
};
inline constexpr char kFlashNext[] = {
#embed "flash_next/config.jsonc"
};
inline constexpr char kInkling2[] = {
#embed "inkling2/config.jsonc"
};
inline constexpr char kMistral5[] = {
#embed "mistral5/config.jsonc"
};
inline constexpr char kD1[] = {
#embed "d1/config.jsonc"
};
}  // namespace settings_text

#define B70_MODEL_SETTINGS(id, dir)                                                                            \
  inline constexpr common::jsonc::Read<Settings> id##Read = common::jsonc::read<Settings>(                     \
      "src/model/" dir "/config.jsonc", {settings_text::id, sizeof settings_text::id});                        \
  static_assert(id##Read.ok, id##Read.error);                                                                  \
  inline constexpr const Settings& id = id##Read.value
B70_MODEL_SETTINGS(kMuse15, "muse15");
B70_MODEL_SETTINGS(kQwen38, "qwen38");
B70_MODEL_SETTINGS(kQwen4, "qwen4");
B70_MODEL_SETTINGS(kFlashNext, "flash_next");
B70_MODEL_SETTINGS(kInkling2, "inkling2");
B70_MODEL_SETTINGS(kMistral5, "mistral5");
B70_MODEL_SETTINGS(kD1, "d1");
#undef B70_MODEL_SETTINGS

// Every model's settings, for a walk over all of them.
inline constexpr std::array<const Settings*, 7> kAllSettings{&kMuse15,   &kQwen38,   &kQwen4, &kFlashNext,
                                                                   &kInkling2, &kMistral5, &kD1};

}  // namespace model
