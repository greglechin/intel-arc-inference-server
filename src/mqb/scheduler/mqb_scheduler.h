#pragma once
// The scheduler: which request holds a place on which copy of the model, and what its callbacks are told. A request is
// queued, granted a place (what of its prompt the prefix cache or the place's last chat holds is asked then, not at its
// arrival), read, and written until it ends. What a step holds - whose prompt rows, which drafts, which list, what
// each request keeps - is Berghain's (mqb/berghain/round.h); the scheduler hands it the requests of a copy and gives each
// what it wrote.
//
// One tick (MQBScheduler::tick):
//   1. the steps that have ended: every request's ids, first ids, snapshots, ends
//   2. cancellations: a cancelled request leaves the queue or frees its place (a client that hangs up never stalls the
//      others: it is simply not in the next step)
//   3. grants, in arrival order; an idle server holds them while requests it has received are still being rendered
//      (kGatherS), so requests sent together start together. A short restore from the prefix cache is waited for
//   4. a step of every copy that has requests and runs none
//
// The per-id rules run in the step itself, between its verify and what its requests keep (mqb::berghain::Text): an EOS (unless
// ignore_eos, or min_tokens not reached) ends the request without being emitted, a stop string or the length ends it,
// and the server writes ids of its own there (SchedRequest::force_due). The place then holds exactly the prompt and the
// ids the request wrote, whatever was drafted.
//
// Several copies (replicas): each steps on a thread of its own, so none waits for another's step, and a copy whose step
// runs is asked nothing. Each has its queue: a new request goes to the one with a free place beyond its queue holding
// the longest start of it, else to the fewest running and queued requests; where all are full, to the one holding its
// start if that queue has room, else to the least loaded (queue_depth a copy). A copy with free places and no queue takes
// the oldest request waiting on one with none. Idle chats are evicted within their copy.
//
// Pages: a request reserves its prompt, a page of output and a step's rows at its grant and grows page by page. For more,
// idle chats leave the card least recently used first, then the pool borrows from its lender, then the newest request
// pauses, whether it writes or its prompt is still read.
//
// Threading: submit() and cancel() may be called from any thread. Engine calls and callbacks run on the thread calling
// tick() (the start() loop in the server, the test's own thread in tests) or, with several copies, on the thread of the
// request's copy while its step runs; never two at once for one request, and with no scheduler lock held.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "mqb/media_tower/media.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "mqb/prefill/call.h"
#include "mqb/serve/served_copy.h"
#include "mqb/speculation/sessions/session_store.h"
#include "server/deps.h"

namespace mqb::scheduler {

// The longest an idle server holds a waiting request for others still being rendered (MQBScheduler::holds).
inline constexpr double kGatherS = 0.25;
// The longest one unbroken wait of a request for the copies to host memory that read the place it would take: copies of
// other chats' ends may follow each other without a gap.
inline constexpr double kPlaceWaitS = 0.5;
// The longest a request the pool had no pages for is not asked again while no place, page or chat changes.
inline constexpr double kAskAgainS = 0.1;
// The longest a step waits for the restores of the requests granted before it. A short one ends within it, and its request's
// prompt is read in that step, a round of the others earlier; a longer one runs on beside the steps. It is the pause the
// answers of the others take for it, so it is one time for every model and link: a faster link brings longer chats within it.
inline constexpr double kRestoreWaitS = 0.005;

struct SchedulerOptions {
  size_t queue_depth = 4;        // requests waiting beyond the free places (a copy's); more get nullptr
  std::vector<uint32_t> eos_ids{};
  std::function<double()> clock{}; // seconds; empty = std::chrono::steady_clock
  // b70-serve --metrics: kv_usage() kept current after every tick.
  bool kv_usage = false;
  // b70-serve's /v1/status: pool_status() kept current after every tick.
  bool pool_status = false;
  // The places may hold an earlier scheduler's images (ServedCopy::set_media): each place's first request sets its own,
  // null for a text one. The server's restart after a control route, with a vision side.
  bool media_held = false;
};

// The KV page pools as of the last tick (pool_status()), a copy each: the pages in them now (the borrowed ones too),
// those free (an idle chat's pages are not), those borrowed, and the most they may grow to; the positions a page holds.
struct PoolStatus {
  uint32_t pages = 0, free = 0, borrowed = 0, ceiling = 0, page_positions = 0;
};

// A request's drafts taken from earlier sessions: how often a stretch of one began, the ids it offered as far as the
// text went, and those of them the text took.
struct SessionLookupCounts {
  uint64_t entries = 0, drafted = 0, accepted = 0;
};

// What a request's steps verified of one source's drafts.
struct DraftCounts {
  std::string source;                 // the drafter's name; empty: the request's own text
  uint32_t steps = 0, trees = 0;      // the steps that verified drafts of it, and those that verified a tree
  uint32_t drafts = 0, kept = 0;
  std::vector<uint32_t> depths{};     // the steps by the depth of what they verified: [1] one draft deep, ...
};

struct Finish {
  enum Reason { Stop, Length, Cancelled, Error } reason = Length;
  std::string error;             // Error only
  enum Fault : uint8_t { Server, Request, Pool } fault = Server;   // ... whose: what it asked, no KV pages for it now
  uint32_t prompt_tokens = 0;
  uint32_t completion_tokens = 0;   // ids passed to on_token
  uint32_t cached_tokens = 0;       // prompt positions the grant reused
  int slot = -1;                    // -1: never granted
  double granted = 0;               // the clock (SchedulerOptions::clock) at its first grant; 0: never granted
  double begun = 0;                 // ... when its prompt was in and its first id pending; 0: not reached
  double prefill_ms = 0;            // the prompt calls it had a part in
  uint32_t steps = 0;               // the steps that wrote its ids behind the first one
  std::vector<DraftCounts> drafts;  // ... and the drafts verified in them, by source
  SessionLookupCounts session_lookup;
};

struct SchedRequest {
  std::vector<uint32_t> prompt;     // non-empty, prompt.size() + 1 <= max_len
  // a prompt with files (mqb/media_tower/media.h): the ids the prefix cache matches in place of `prompt`'s (empty: the
  // prompt's), and the positions and rows the model takes for it (ServedCopy::set_media; null: none)
  std::vector<uint32_t> keys;
  std::shared_ptr<const media_tower::Placed> media;
  uint32_t max_tokens = UINT32_MAX; // clamped to max_len - prompt.size()
  uint32_t min_tokens = 0;
  bool ignore_eos = false;
  // --prefix-split-last (a chat request): the prompt is read to len - 1 and its last id goes in with the first step, so
  // the prompt-end snapshot lies at len - 1. Only with a cache.
  bool split_last = false;
  // the ids of the prompt's start that are the chat's system prompt and tools (mqb::chat::SystemEnd; 0: none): their end
  // is a snapshot point (SlotCacheIface::system_point)
  uint32_t system = 0;
  server::Sampling sampling;
  std::shared_ptr<speculation::SessionStore> session_store;
  // In order: every id the request keeps (an EOS that ends it is not passed). Return false to end the request with Stop
  // (a stop string found in the text).
  std::function<bool(uint32_t)> on_token;
  // Every id the request's place consumes, once the step that wrote the ids behind it is in. Ids the server writes
  // (take_forced) do not come here. Unset: none.
  std::function<void(uint32_t)> on_fed;
  // Before a step's ids go to on_token: the drafts verified and the ones kept.
  std::function<void(uint32_t drafted, uint32_t kept)> on_step;
  // The ids on_token took since the last call can go to the request's reader now. For a step's ids it comes while the
  // next step's lists run on the cards (one wake a request a step, beside them), for the first id at once; not after
  // on_done.
  std::function<void()> on_ready;
  // The loop guard / thinking budget (mqb/chat/loop_guard.h) and tool_choice's call (mqb/chat/format.h ToolOpener):
  // after an id on_token kept, force_due() true means the server writes ids here (the reasoning's close, the call). What
  // the step wrote behind that id is dropped, take_forced(room) names the ids to write - at most `room`, none when they
  // do not fit -, each passes on_token as a generated id, and the request writes on behind them. It is asked before the
  // first id too (the budget 0, a call with no reasoning before it). Unset: never.
  std::function<bool()> force_due;
  std::function<std::vector<uint32_t>(uint32_t room)> take_forced;
  std::function<void(const Finish&)> on_done;   // exactly once, after the last on_token
  // A prompt that is answered by rows of itself (mqb::prefill::Run::reads): it is read whole in one call, writes no id, leaves
  // nothing in the prefix cache and ends with Stop. on_read has the rows, before on_done. Unset: the request writes.
  struct Reads {
    std::vector<int32_t> sets;                     // each row's set (mqb::prefill::Run::sets); empty: the state alone
    std::vector<uint32_t> hidden, head;
    std::vector<std::vector<uint32_t>> head_ids;   // each head row's ids
    uint32_t prefix = 0;
  };
  std::optional<Reads> reads;
  std::function<void(mqb::prefill::RunRead&&)> on_read;
  // One more run of a request the scheduler has taken already: the queue's limit counts the request once.
  bool further = false;
};

// A submitted request. Held by the caller and the scheduler; finished() is safe anywhere.
class Job {
 public:
  bool finished() const { return finished_.load(); }

 protected:
  Job() = default;
  ~Job() = default;
  std::atomic<bool> finished_{false};
};

class MQBScheduler {
 public:
  // `places`: the copies the server has; `cache`: the chats' store over the same places (null: none).
  MQBScheduler(serve::Places& places, SchedulerOptions opts, mnemosyne::SlotCacheIface* cache = nullptr);
  ~MQBScheduler();
  MQBScheduler(const MQBScheduler&) = delete("its copies' threads hold a pointer to it");
  MQBScheduler& operator=(const MQBScheduler&) = delete("its copies' threads hold a pointer to it");

  // Thread-safe. nullptr when the queue is full (the server's 503: more than queue_depth requests would wait beyond the
  // free places). Throws std::invalid_argument for an empty prompt or one that leaves no room to generate.
  std::shared_ptr<Job> submit(SchedRequest r);
  // Thread-safe: a client disconnect. The request ends with Cancelled at the next tick; one never granted a place at
  // once, its on_done on the calling thread.
  void cancel(const std::shared_ptr<Job>& job);
  // Thread-safe: cancel() of every request queued or holding a place (the server stopping).
  void cancel_all();

  // One scheduling round on the calling thread. False when there was nothing to do.
  bool tick();
  // A thread that ticks while there is work and sleeps otherwise; stop() joins it.
  void start();
  void stop();

  size_t waiting() const;    // queued, not yet granted
  bool full() const;         // a submit now would get nullptr (GET /ready's 503)
  size_t active() const;     // holding a place
  // Thread-safe, with SchedulerOptions::kv_usage (else 0): the KV the running requests hold, 0..1 - their pages of
  // the KV page pools (an idle chat's pages count as free: they go to a request that needs them; a page several
  // requests share counts once), as of the last tick.
  double kv_usage() const;
  // Thread-safe, with SchedulerOptions::pool_status (else all 0).
  PoolStatus pool_status() const;
  // The seconds until the held requests are granted; < 0 when nothing is held.
  double hold_remaining() const;
  // The server's requests received and not yet submitted: +1 on receipt, -1 once submitted or refused. An idle server
  // holds its grants while any are, so requests sent together share the first prompt call.
  void incoming(int delta);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mqb::scheduler
