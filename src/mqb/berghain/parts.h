#pragma once
// What Berghain asks of the parts below it: the cards of a copy, the drafters, the prompt pass and a clock. Plain
// interfaces, data in and data out, a handful of calls a round. Berghain decides what a round holds (whose prompt
// rows, which drafts, which list, what each request keeps); these parts run it and say what came back. None of them
// decides about a request, and none names a model: what differs between models are the facts they state at the load.
//
// A request is named by its place on the copy. Positions are the request's own. Times are ms on the clock handed in.
// A call that fails throws; the requests whose state it took are lost (Cards::lost), every other one stands as it did.
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/draft_tree/draft_tree.h"

namespace mqb::prefill {
struct Reads;     // mqb/prefill/call.h: the rows of a prompt its request asks for, and
struct RunRead;   // those rows as they come back; handed through
}  // namespace mqb::prefill

namespace mqb::berghain {

using Request = uint32_t;   // a request's place on the copy

// ---- facts: constant after the load --------------------------------------------------------------------------------

// A shipped time: `ms` of a list, a draft pass or a prompt call of `rows` rows that serves `requests` requests at
// context depth `depth`. Between two depths the time is on the line through them; a number of requests without points
// takes the nearest that has some.
struct Timed {
  uint32_t rows = 0, requests = 1, depth = 0;
  double ms = 0;
};

// A verify list the build has: `rows` rows in one submission.
struct ListFacts {
  uint32_t rows = 0;
  bool trees = false;                 // its runs are trees (Run::parent; a chain is one too), else chains
  uint32_t least = 1, most = 64;      // the numbers of requests it serves
  // How its rows are dealt: the i-th request of the round, in the order of their numbers, takes at most deal[i] rows,
  // and there are at most deal.size() requests: fewer only where the shares are alike. A build that can give the wide
  // share to any request has a list for each place of it. Empty: any deal of `rows` rows.
  std::vector<uint32_t> deal{};
  uint32_t run = 0;                   // the most rows of one request where no deal says it (0: all of them)
  bool whole = false;                 // it takes exactly `rows` rows, no step of fewer
  bool one_request = false;           // for one request whose rows lie in order on the cards (Cards::in_order)
  // A request's run takes its whole share of the deal: the rows behind its drafts are computed too, and its pages
  // must hold them (Cards::room is held against the share, not the drafts).
  bool padded = false;
  // The positions it may be taken at: a round whose deepest request stands, before the step, at [from, until). Two
  // lists of the same rows with other ranges are two forms of one list (a deep form from some position on). A list for
  // several requests computes the rows of those that stand before `from` too, so it must be right for them.
  uint32_t from = 0, until = UINT32_MAX;
  std::vector<Timed> ms{};            // its shipped times, by requests and depth
};

struct CardFacts {
  std::vector<ListFacts> lists{};
  double rest_ms = 0;                 // the host between two rounds
  uint32_t requests = 1;              // the copy's places
  uint32_t vocab = 0;                 // the logits of a row (Cards::read_row)
  // Whether a row's bits are the same in every list at every position. False: Berghain plans from shipped times
  // alone, so a round's plan is a function of its drafts and not of the machine's timing.
  bool rows_free = true;
};

// One drafter that is loaded, with what the settings measured of it.
struct SourceFacts {
  std::string_view name;              // for the lines a server prints
  uint32_t most = 0;                  // drafts a request at most
  bool whole_block = false;           // a pass costs the same whatever depth is asked
  bool stepwise = false;              // a draft costs a step each: a pass can stop early (DraftAsk::stop_below)
  bool samples = false;               // it drafts for a sampled request
  uint32_t window = 0;                // the positions of history it reads
  uint32_t passes = 0;                // the passes a round may hold (0: as many as the asks need)
  // Its passes' shipped times, by the pass's rows, its requests and the context depth (Drafters::passes names a
  // draft's passes). A stepwise drafter's are the time of one draft of the pass's depth.
  std::vector<Timed> pass_ms{};
  // The draft behind the verify: the passes of one draft that may wait there (0: none), and the numbers of requests
  // at which the next round's draft is submitted behind the step that runs (0, 0: never). Its ids are the same
  // either way.
  uint32_t held_passes = 0;
  uint32_t behind_least = 0, behind_most = 0;
};

struct PromptFacts {
  // A call's time by all its rows and the deepest position it reads, several measured points of each; the number of
  // requests that share it changes nothing.
  std::vector<Timed> call_ms{};
  uint32_t most_rows = 0;             // the rows one call takes, its requests' together
  uint32_t least_rows = 0;            // the fewest rows worth a call of their own, but for a prompt's end
  uint32_t grid = 1;                  // a cut lies on a multiple of it
  uint32_t requests = 1;              // the requests one call reads
  // A call's chunks run on over its points with no wait between them: a call that no answer waits for then reads its
  // prompts to their ends, and `stop` ends it early.
  bool reads_on = false;
};

// ---- a round's data ------------------------------------------------------------------------------------------------

// The rows of one request in a step: its pending id, then its drafts. `parent[r]` is the row of the run that row r
// follows (parent[0] is 0 and says nothing; empty: each follows the one before).
struct Run {
  Request request = 0;
  std::span<const uint32_t> ids{};
  std::span<const uint8_t> parent{};
};

// What a request keeps of its run: `rows` rows after its pending id (the row at each depth in `path` where the run
// was a tree), then `next` as its pending id.
struct Keep {
  Request request = 0;
  uint32_t rows = 0, next = 0;
  std::span<const uint8_t> path{};
};

// A request's next prompt rows. `last`: they end its prompt. The cuts of a prompt are fixed points of it, whatever a
// call takes: a run holds whole cuts, with `snaps` the points among its positions where its state is kept for the
// prefix cache (rising), or it lies inside one cut and names it, [cut_from, cut_end) (0, 0: whole cuts), so that a
// model whose arithmetic depends on a cut's length computes the part as the whole would.
struct PromptRun {
  Request request = 0;
  std::span<const uint32_t> ids{};
  bool last = false;
  std::span<const uint32_t> snaps{};
  uint32_t reach = 0;                 // the position its prompt ends at
  uint32_t to_read = 0;               // the rows its prompt had to read when its reading began
  uint32_t cut_from = 0, cut_end = 0;
  std::span<const uint32_t> ahead{};  // the ids behind them, which its next call reads
  // A prompt that is answered by rows of itself: each row's set, the rows asked, and where they go. Such a run is
  // the whole prompt, and it has no head.
  std::span<const int32_t> sets{};
  const prefill::Reads* reads = nullptr;
  prefill::RunRead* into = nullptr;
};

// What a drafter is asked for one request: `depth` drafts after `anchor`, its pending id, at position `pos`. A
// stepwise drafter stops before a draft whose odds are below `stop_below`, so an offer may be shorter than the depth.
// A sampled request names its temperature and seed.
struct DraftAsk {
  Request request = 0;
  uint32_t pos = 0, anchor = 0, depth = 0;
  double stop_below = 0;
  float temperature = 0.f;
  uint64_t seed = 0;
};

// A pass that a draft of some asks takes: its rows, its requests and the drafts of its deepest request.
struct PassRows {
  uint32_t rows = 0, requests = 0, depth = 0;
};

// One row as a request's sampler reads it: the best candidates with their logits, best first. Where they do not
// decide a draw, Cards::read_row gives the whole row.
struct Row {
  std::span<const uint32_t> ids{};
  std::span<const float> logits{};
};

// ---- the parts -----------------------------------------------------------------------------------------------------

// The cards of one copy of the model, whatever their number.
class Cards {
 public:
  virtual ~Cards() = default;
  virtual const CardFacts& facts() const = 0;
  // A request's standing: its position (its pending id's), its pending id, the rows its next step may write (its
  // limit and its pages, the pending id's among them), and whether its rows lie in order on the cards, so that a list
  // for one request can read them.
  virtual uint32_t pos(Request r) const = 0;
  virtual uint32_t pending(Request r) const = 0;
  virtual uint32_t room(Request r) const = 0;
  virtual bool in_order(Request r) const = 0;
  // One step over the runs' rows in list `list` of CardFacts::lists, the runs in the order of their requests' numbers:
  // the id the model writes behind every id of the runs, run after run (what a padded share holds besides is not
  // among them). Valid until the next call. `rows_of`: the requests whose rows are read afterwards (row()), because
  // they sample.
  virtual std::span<const uint32_t> verify(uint32_t list, std::span<const Run> runs,
                                           std::span<const Request> rows_of) = 0;
  // A row of the last verify, counted as its ids are.
  virtual Row row(uint32_t index) = 0;
  virtual void read_row(uint32_t index, std::span<float> logits) = 0;
  // What each request keeps of its last verify. A second one before the request's next step takes the first one's
  // place: a run shortened where the text ended inside it. A commit that fails takes every request it names: what they
  // wrote has been drawn by then.
  virtual void commit(std::span<const Keep> keeps) = 0;
  // The head of a request whose prompt ended in the last call, run now: its first id, which is its pending one.
  // read_head() gives the whole row behind it until the next head or step of any request. set_pending: the caller's
  // choice in its place, for a request that samples.
  virtual uint32_t head(Request r) = 0;
  virtual void read_head(Request r, std::span<float> logits) = 0;
  virtual void set_pending(Request r, uint32_t id) = 0;
  // A request whose state a failed call took: it is computed again from its prompt.
  virtual bool lost(Request r) const = 0;
};

// The drafters. `source` counts the loaded ones, in the order of sources().
class Drafters {
 public:
  virtual ~Drafters() = default;
  virtual std::span<const SourceFacts> sources() const = 0;
  // The odds a source expects for a request's drafts 0..most-1 before any pass, from what the request kept lately.
  // Valid until the next call.
  virtual std::span<const double> expect(uint32_t source, Request r) = 0;
  // The passes a draft of the asks takes, in the order they run; the price book prices each. Valid until the next call.
  virtual std::span<const PassRows> passes(uint32_t source, std::span<const DraftAsk> asks) = 0;
  // One draft of the asks, every pass it takes.
  virtual void draft(uint32_t source, std::span<const DraftAsk> asks) = 0;
  // The next round's draft submitted behind the verify that runs next and held there. False: these asks cannot wait
  // there, and nothing is done. go(): it runs for these asks, the same requests and depths, their positions and
  // anchors as the step left them. drop(): it is given up.
  virtual bool draft_behind(uint32_t source, std::span<const DraftAsk> asks) = 0;
  virtual void go(std::span<const DraftAsk> asks) = 0;
  virtual void drop() = 0;
  // A request's drafts of the last draft, with their odds. `nodes`: where a list verifies branches, the likeliest nodes
  // worth having (the trunk lies whole behind them); 0: a tree without branches. Valid until the request's next offer
  // or draft.
  virtual draft_tree::DraftTree offer(uint32_t source, Request r, uint32_t nodes) = 0;
  // The same with branches as a tree that makes a node when it is asked for, `nodes` at most; null: the source has none for
  // the request, and offer() gives its drafts. Valid as an offer is. What the round verifies it names by take().
  virtual draft_tree::Growing* grows(uint32_t source, Request r, uint32_t nodes) {
    (void)source, (void)r, (void)nodes;
    return nullptr;
  }
  // What the model made of a request's last offer, from which the source learns its odds: the nodes `verified` were
  // read, each behind its parent, and those of `stood` are the model's ids, a path from the pending id on.
  virtual void checked(uint32_t source, Request r, std::span<const uint8_t> verified,
                       std::span<const uint8_t> stood) = 0;
};

// A prompt call that is refused before it touches a request, for one of them: each stands where it stood.
struct Refused : std::runtime_error {
  enum class By : uint8_t { Request, Pool, Cards };   // what the request asks, no pages for it now, or neither
  By by;
  Request request;
  Refused(By by, Request request, const std::string& why) : std::runtime_error(why), by(by), request(request) {}
};

// The prompt pass.
class Prompts {
 public:
  virtual ~Prompts() = default;
  virtual const PromptFacts& facts() const = 0;
  // One call over the runs' rows: how many each run has read. `stop` is asked while it runs (empty: never): true ends
  // it early, every run at one of its points or at its end. A prompt read to its end has its head (Cards::head), in a
  // call that was stopped too. It throws Refused where one run is at fault; any other failure says nothing of whose it
  // is, and Cards::lost which requests it took.
  virtual std::span<const uint32_t> read(std::span<const PromptRun> runs, const std::function<bool()>& stop) = 0;
};

class Clock {
 public:
  virtual ~Clock() = default;
  virtual double ms() = 0;
};

}  // namespace mqb::berghain
