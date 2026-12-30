#pragma once
// What a prompt call names, as the rounds hand it to XMXCaesar and read it back.
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mqb::prefill {

// The prompt pass a server runs: the lossless one, or the int8 one (--prefill-backend l0-int8).
enum class Pass : uint8_t { L0, L0Int8 };

// Rows of a run the host reads once the run is read whole: the final hidden of `hidden` (rows of the run, counted
// from its first id of the call), the head's logits of `head` at each row's `head_ids` (a row without any: the whole
// vocabulary), and the hidden of the rows [0, prefix).
struct Reads {
  std::span<const uint32_t> hidden{}, head{};
  std::span<const std::span<const uint32_t>> head_ids{};
  uint32_t prefix = 0;
  bool any() const { return !hidden.empty() || !head.empty() || prefix != 0; }
};
// ... as they come back: bf16, [hidden][width], each head row's logits in the order of its ids, [prefix][width].
struct RunRead {
  std::vector<uint16_t> hidden, logits, prefix;
};

// A request's next prompt rows. `last`: they end its prompt. `snaps`: positions among them, rising, where its state is
// kept: the points next_point() names (a block end, the grid point before the prompt's end) and the end of the system
// prompt, which the caller places. `reach`: the prompt's end where the caller knows it (0: the rows' end): the
// request's pages are taken up to it and a block drafter's window is counted back from it, so a call in the middle of
// a prompt stages no rows the drafter never reads.
struct Run {
  uint32_t request = 0;
  std::span<const uint32_t> ids{};
  bool last = false;
  std::span<const uint32_t> snaps{};
  uint32_t reach = 0;
  // The rows between two cuts of the prompt that these rows are a part of, where the caller reads them in several
  // calls: [cut_from, cut_end) (0, 0: these rows are the whole of it). A model whose arithmetic depends on a cut's
  // length computes a part as the whole would.
  uint32_t cut_from = 0, cut_end = 0;
  // The rows the prompt had to read when its reading began, behind a prefix cache hit's end (0: these rows up to the
  // reach): a chunk's rows follow it, so they do not change from call to call of one prompt.
  uint32_t to_read = 0;
  // The ids the request's next call reads, where the caller knows them: a model whose rows come from the drive reads
  // them while the cards run this call.
  std::span<const uint32_t> ahead{};
  // Each row's set, for a model that reads several continuations of one state in one pass (Facts::sets): -1 a row
  // of the state, which every row sees; n >= 0 a row of continuation n, which sees the state and its own
  // continuation alone. The state's rows come first, and a set's rows are one run of rows. Empty: every row is the
  // state.
  std::span<const int32_t> sets{};
  // What the call hands back of the run beside its head. Asked of one card or several alike.
  Reads reads{};
  // A run with sets or reads lies in one chunk (at most Facts::whole_rows rows) and has no snapshot points.
  bool whole() const { return !sets.empty() || reads.any(); }
};

// One call: the runs, each request at most once.
struct Call {
  std::span<const Run> runs{};
  // The most rows the call has in flight at once (0: the copy's own): what a request that steps may wait for.
  uint32_t rows = 0;
  // `request` stands at its snapshot point `at`: its state and K/V read as they are there (the copier's saves), while
  // the call's later chunks run. Not called for a run's own end.
  std::function<void(uint32_t request, uint32_t at)> stored{};
  // Asked before each further chunk starts: true ends the call behind the chunks already started; Read::rows says
  // where each run stands. A run that was read whole and ends its prompt has its head, in a stopped call too.
  std::function<bool()> stop{};
};

// A call that is refused for one of its runs before it touches any request's state: its ids are no prompt's of this
// model, or the copy has no pages for it now.
struct Refused : std::runtime_error {
  enum class By : uint8_t { Ids, Pages };
  By by;
  uint32_t request;
  Refused(By by, uint32_t request, const std::string& why) : std::runtime_error(why), by(by), request(request) {}
};

// What a call left. `rows[k]`: how many of run k's ids were read (all of them unless Call::stop ended it). `lost`:
// the call failed inside a walk and its requests' state is gone: each is reset and read again from its prompt.
struct Read {
  bool lost = false;
  std::vector<uint32_t> rows{};
  std::vector<RunRead> reads{};   // one a run (empty: it asked none, or a stopped call did not reach it)
};

// What the rounds plan a call with: values of the model's settings file for this number of cards and this pass.
struct Facts {
  uint32_t most_rows = 0;    // the rows one call takes: its chunks in flight times a chunk's rows
  uint32_t least_rows = 0;   // the fewest rows worth a call of their own, but for a prompt's end
  uint32_t grid = 1;         // a cut between two calls lies on a multiple of it
  uint32_t block = 0;        // a block end is a snapshot point
  uint32_t stride = 0;       // the snapshot points of a prompt longer than a block lie so far apart (whole blocks)
  uint32_t tail = 0;         // ... and a block apart over the prompt's last `tail` rows
  uint32_t margin = 0;       // the grid point before a prompt's end lies at least so many rows before it (0: none)
  uint32_t requests = 1;     // the requests one call reads
  // A call's end costs a wait of every card (false) or nothing, its chunks running into each other (true): then one
  // call reads a whole prompt over its snapshot points and Call::stop ends it early.
  bool reads_on = false;
  // The model reads rows in sets (Run::sets) and hands rows back (Run::reads): Room's; and the most rows of a run
  // with either.
  bool sets = false, reads = false;
  uint32_t whole_rows = 0;
};
// The next snapshot point after `pos` of a prompt that ends at `end`; `end` where none lies before it.
uint32_t next_point(const Facts& facts, uint32_t pos, uint32_t end);

}  // namespace mqb::prefill
