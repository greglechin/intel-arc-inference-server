#include "mqb/scheduler/mqb_scheduler.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <iterator>
#include <limits>
#include <mutex>
#include <print>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "common/beside_wait.h"
#include "common/card_fault.h"
#include "common/host_memory.h"
#include "common/round_parts.h"
#include "mqb/scheduler/row_sampler.h"
#include "mqb/scheduler/session_past.h"

namespace mqb::scheduler {
namespace {

// The unit a waiting prompt's rest is counted in when the prompts beside an answer take turns (Impl::turns).
constexpr uint32_t kTurnRows = 192;

// A request of the scheduler: a Job with everything about it.
struct Req final : Job, berghain::Text {
  // Restoring: it has its place, and what the prefix cache restores of its prompt is still on its way from host memory,
  // beside the other requests' steps; its place gets no call until that has ended (SlotCacheIface::filling). Where only
  // the disk holds it, its files are read first (from_disk), and its start goes on behind them (Impl::start).
  enum class State { Waiting, Restoring, Reading, Writing };
  SchedRequest req;
  std::atomic<bool> cancelled{false};
  double arrived = 0;
  uint64_t order = 0;        // arrival order
  std::function<double()> clock;
  const std::set<uint32_t>* eos = nullptr;

  State state = State::Waiting;
  int slot = -1;
  uint32_t max_tokens = 0;
  uint32_t burst = 0;        // the requests that waited together when the first of them was granted (0: not yet)
  Finish fin;
  // One unbroken wait for copies to the store: since when it has found the place `put_off_at` still read by them (-1:
  // it does not wait for copies). A refusal for another reason, another place and the grant end it.
  double put_off = -1;
  int put_off_at = -1;

  // ---- its prompt: `asked` ids of its own, and behind them in req.prompt what it had written before it was put back
  // in the queue. The prompt pass reads [0, pass_end); the ids behind go in with its first steps (`fed`).
  uint32_t asked = 0, pass_end = 0, prefilled = 0;
  std::vector<uint32_t> points;   // where its reading is cut, up to pass_end
  // What is read from the drive for its first prompt call while it waits (ServedCopy::expect); `awaited`: asked for in
  // the queue. Let go once rows of it are read, and at its end.
  std::shared_ptr<void> expected;
  bool awaited = false;
  uint32_t read_from = 0;
  bool from_disk = false;         // Restoring: its files are read into host memory (SlotCacheIface::reading)
  bool fresh = false;             // granted with its whole prompt restored: nothing has been drawn from its end
  uint64_t read = 0, passed = 0;  // the rows of its prompt read since its grant, and those read for others meanwhile

  // ---- its text. `kept`: every id passed to on_token since it was granted. `pending`: its last id, which its place is
  // to consume next; `told`: on_fed knows it (or never will). `fed`: ids that go in behind it whatever the model says,
  // `fed_at` of them have. `first`: the server's ids came before the first one the model wrote. `next`: the id the
  // place consumes next as the last step left it, which `pending` runs ahead of while a step is taken in.
  std::vector<uint32_t> kept, fed;
  size_t fed_at = 0;
  uint32_t pending = 0, next = 0;
  bool told = false, first = false;
  std::optional<RowSampler> sampler;
  std::unique_ptr<SessionPast> past;
  // what its text rules said in the step that ran
  std::optional<Finish::Reason> ends;
  std::string error;

  bool again = false;     // computed again after a failed call (Impl::lost)
  bool alone = false;     // ... which read its prompt: that shares no call then, so no other prompt fails it twice
  bool resumed = false;   // granted again after a pause or a failed call
  uint64_t parked = 0;    // its session in host memory until then (SlotCacheIface::park; 0: none), up to parked_at
  uint32_t parked_at = 0;
  // Its last grant found too few KV pages and put it back in the queue: the admission then gives it a place whose chat
  // it continues whole or that holds nothing, and one page more than its reservation; a second such grant in a row ends
  // it where nobody else runs on the copy. counted_shared: the admission counted pages its start maps from another chat
  // on the cards (SlotCacheIface::known) in place of free ones. A grant that then finds too few puts it back once without
  // counting towards its end, and from then on (`no_share`) its whole reservation is asked for.
  bool returned = false, counted_shared = false, no_share = false;
  uint8_t short_grants = 0;
  bool gave_way = false;   // it left a full pool, still reading, for the answer of a request that came after it

  // SchedRequest::reads as the prompt call takes them, and the rows it gave.
  std::vector<std::span<const uint32_t>> head_ids;
  mqb::prefill::Reads reads;
  mqb::prefill::RunRead rows;

  bool writing() const { return state == State::Writing && !finished_; }
  void finished(bool on) { finished_ = on; }
  using Job::finished;
  uint32_t room() const { return max_tokens - std::min(max_tokens, fin.completion_tokens); }

  // One generated id through its rules: false: nothing behind it is taken (it ends the request, or the server writes
  // on in its place).
  bool one(uint32_t id) {
    if (!req.ignore_eos && eos->contains(id) && fin.completion_tokens >= req.min_tokens) {
      ends = Finish::Stop;
      return false;
    }
    return given(id) && !(req.force_due && req.force_due());
  }
  bool given(uint32_t id) {
    ++fin.completion_tokens;
    kept.push_back(id);
    if (req.on_token && !req.on_token(id)) ends = Finish::Stop;
    else if (room() == 0) ends = Finish::Length;
    return !ends;
  }
  // The server's own ids, behind the pending one: they are written as they are named.
  void force() {
    for (const uint32_t id : req.take_forced(room())) {
      fed.push_back(id);
      if (!given(id)) return;
    }
  }
  uint32_t takes(std::span<const uint32_t> ids, uint32_t drafted) override {
    uint32_t n = 0;
    bool forced = false;
    try {
      if (state == State::Reading) {   // the first id
        n = 1;
        if (fin.begun == 0) fin.begun = clock();
        if (req.force_due && req.force_due()) force();   // the server writes first: the id drawn is dropped
        first = !fed.empty();
        if (first) {
          pending = fed[0];
          fed_at = 1;
          forced = true;
        } else {
          pending = ids[0];
          if (!one(pending) && !ends) {
            consumed(pending);
            force();
            forced = true;
          }
        }
        told = forced;
        if (req.on_ready && !kept.empty()) req.on_ready();
        return 1;
      }
      ++fin.steps;
      if (req.on_step) req.on_step(drafted, std::min(uint32_t(ids.size()) - 1, drafted));
      if (!told) consumed(pending);
      while (n < ids.size()) {
        pending = ids[n++];
        const bool on = one(pending);
        if (on && n < ids.size()) consumed(pending);
        if (on) continue;
        if (!ends) {
          consumed(pending);
          force();
          forced = true;
        }
        break;
      }
      told = forced;
    } catch (const std::exception& e) {   // a callback that throws ends its request, no other
      ends = Finish::Error;
      error = e.what();
    }
    return std::max(n, 1u);
  }
  void consumed(uint32_t id) {
    if (req.on_fed) req.on_fed(id);
  }
};
using ReqP = std::shared_ptr<Req>;

// A copy and its step.
struct Lane {
  serve::ServedCopy* copy = nullptr;
  uint32_t first = 0, places = 0;   // its places are [first, first + places)
  std::vector<ReqP> jobs;           // of the step: the answers, then the prompts
  size_t answers = 0;
  std::vector<berghain::Writing> writing;
  std::vector<berghain::Reading> reading;
  std::span<const berghain::Round::Outcome> out;
  std::exception_ptr error;
  double t0 = 0, ms = 0;
  double after = 0;                 // ms from the end of its last step to this one's start
  common::RoundParts parts;         // of the step, for the step log
  std::string took;
  bool stepped = false;             // it has requests' steps behind it, and has not been told that all have left
  // Several copies: its thread. on: a step runs there or has ended and waits to be taken in; ended: the latter.
  std::thread thread;
  std::mutex mu;
  std::condition_variable cv;
  bool go = false, quit = false;    // mu
  bool on = false;
  std::atomic<bool> ended{false};
};

}  // namespace

struct MQBScheduler::Impl {
  serve::Places& places;
  SchedulerOptions opts;
  mnemosyne::SlotCacheIface* chats;               // through cache()
  std::recursive_mutex chats_mu;       // a snapshot inside a prompt call is stored on its copy's thread
  std::set<uint32_t> eos;
  uint32_t n_slots = 0, max_len = 0;
  std::vector<std::unique_ptr<Lane>> lanes;
  bool step_log = false;               // B70_STEP_LOG=1: a line a step on stderr

  mutable std::mutex mu;
  std::condition_variable cv;
  // mu:
  std::deque<ReqP> arrived;                 // not yet on a copy's queue (several copies)
  std::vector<std::deque<ReqP>> queues;     // a copy each, in arrival order (a paused one first)
  size_t active = 0;                        // places held
  uint64_t next_order = 0;
  uint64_t wake = 0;                        // bumped by submit, cancel, incoming() and a step's end
  int incoming = 0;
  bool stopping = false;
  bool cancel_all = false;                  // the next tick cancels every request
  bool queue_left = false;                  // a waiting request was cancelled: borrowed pages may go back
  PoolStatus pool_status;
  std::thread thread;
  std::atomic<double> kv_usage{0};

  // The tick thread's.
  std::vector<ReqP> slots;
  std::vector<ReqP> granting;   // out of the queue and not yet all in a place: a tick that throws fails them
  std::vector<ReqP> ready;      // their on_ready is put off (ready_later)
  // The waiting requests a grant found no KV pages for: the place of that grant (its copy) and the requests that were
  // started past it since. From as many as the copy has places on, its places are kept for it.
  struct Refused {
    ReqP job;
    uint32_t slot = 0, passed = 0;
    uint64_t change = 0;   // `changes` and the time when it was last asked
    double at = 0;
  };
  std::vector<Refused> refused;
  uint64_t changes = 0;    // raised where places, pages or a chat on the cards change by the scheduler's hand
  uint32_t bursts = 0;
  std::vector<uint64_t> ended;   // when each place's last request ended: idle chats leave the least recently used first
  uint64_t ends = 0;
  std::vector<bool> media;       // the place holds its last request's images
  std::vector<bool> empty;       // the place was reset when its chat left the card, and no request ran there since
  // a request found the place it would take, or an idle chat it would evict, still read by copies to the store (that
  // place; -1: none): it waits for the next tick while the others step
  int vacating = -1;
  double pool_status_at = -1;

  Impl(serve::Places& p, SchedulerOptions o, mnemosyne::SlotCacheIface* c);
  ~Impl();

  // The chats' store, held for the expression it is used in.
  struct Chats {
    std::unique_lock<std::recursive_mutex> lock;
    mnemosyne::SlotCacheIface* c;
    mnemosyne::SlotCacheIface* operator->() const { return c; }
  };
  Chats cache() { return {std::unique_lock(chats_mu), chats}; }

  double now() const {
    if (opts.clock) return opts.clock();
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  uint32_t lane_of(uint32_t slot) const { return places.copy_of(slot); }
  serve::ServedCopy& copy(uint32_t slot) const { return places.of(slot); }
  uint32_t local(uint32_t slot) const { return places.request(slot); }
  bool busy(uint32_t lane) const { return lanes[lane]->on; }
  bool together(uint32_t a, uint32_t b) const { return lane_of(a) == lane_of(b); }
  static const std::vector<uint32_t>& ids_of(const Req& j) { return j.req.keys.empty() ? j.req.prompt : j.req.keys; }
  // The positions a request needs at least: its prompt, and one more where it writes.
  static size_t least_len(const Req& j) { return j.req.prompt.size() + (j.req.reads ? 0 : 1); }
  // The ids of its prompt the place's chat holds; a request that is answered by rows of its prompt reads all of them.
  uint32_t match(const Req& j, uint32_t slot) { return chats && !j.req.reads ? cache()->match(slot, ids_of(j)) : 0; }

  template <class F>
  void each_queue(F f) {   // mu
    f(arrived);
    for (auto& q : queues) f(q);
  }
  size_t queued() {   // mu
    size_t n = 0;
    each_queue([&](auto& q) { n += size_t(std::ranges::count_if(q, [](const ReqP& j) { return !j->req.further; })); });
    return n;
  }
  bool full() { return queued() >= n_slots - active + opts.queue_depth * queues.size(); }   // mu
  bool holds() const { return active == 0 && incoming > 0; }                                 // mu
  void bump() {
    {
      const std::lock_guard<std::mutex> lock(mu);
      ++wake;
    }
    cv.notify_all();
  }

  bool tick();
  bool cancels();
  bool grants();
  void grant(const ReqP& j, uint32_t slot);
  void start(const ReqP& j);
  void short_again(const ReqP& j, uint32_t slot);
  void begun(const ReqP& j);
  void whole(const ReqP& j);
  bool restored();
  void short_restores();
  int pick_slot(const Req& j, uint32_t lane, std::span<const uint8_t> but);
  int pick_lane(const Req& j, const std::vector<size_t>& waiting);
  void place_waiting();
  void steal(uint32_t lane, size_t n, std::vector<ReqP>& into);
  bool plan(Lane& l);
  void turns(std::vector<ReqP>& prompts, bool answers) const;
  void run(Lane& l);
  void take_in(Lane& l);
  void wrote(const ReqP& j, const berghain::Round::Outcome& o);
  void did_read(const ReqP& j, const berghain::Round::Outcome& o);
  void expects();
  bool somebody_waits();
  void finish(const ReqP& j, Finish::Reason reason, std::string error = {});
  void lost(const ReqP& j, const std::string& error);
  void requeue(const ReqP& j);
  ReqP who_leaves(uint32_t slot) const;
  bool pause(uint32_t slot);
  void ready_later(const ReqP& j);
  void ready_now() noexcept;
  bool fail_held(const std::string& error);

  uint32_t reserve_upto(const Req& j, uint32_t slot) const;
  uint32_t session_match(const Req& j, uint32_t slot);
  uint32_t held(uint32_t slot) { return chats ? cache()->held(slot) : 0; }
  uint32_t pages_held(uint32_t slot) const { return copy(slot).pages_held(local(slot)); }
  bool take_pages(uint32_t slot, uint32_t upto) const { return copy(slot).take_pages(local(slot), upto); }
  int oldest_idle(uint32_t keep, int spare = -1) const;
  mnemosyne::GivenAway give(uint32_t slot, uint32_t upto, bool grant = false, bool rows_stay = false);
  void evict(uint32_t slot, uint32_t upto = UINT32_MAX);
  void left_line(uint32_t slot, uint32_t upto, uint32_t ids, uint32_t pages, uint32_t held) const;
  bool put_off(const Req& j, uint32_t slot, uint32_t upto);
  bool make_room(uint32_t slot, uint32_t upto, uint32_t extra = 0, uint32_t shared = 0, int donor = -1,
                 const Req* waits = nullptr);
  bool borrow(uint32_t slot);
  void give_back(uint32_t lane);
  bool grow(const ReqP& j, uint32_t upto, bool end = true);
  void publish();
};

// ---- the scheduler's own calls ------------------------------------------------------------------------------------

MQBScheduler::MQBScheduler(serve::Places& places, SchedulerOptions opts, mnemosyne::SlotCacheIface* cache)
    : impl_(std::make_unique<Impl>(places, std::move(opts), cache)) {}

// Requests still queued or holding a place are dropped without on_done: the owner of the scheduler drains it (or
// cancels and ticks) before destroying it.
MQBScheduler::~MQBScheduler() { stop(); }

MQBScheduler::Impl::Impl(serve::Places& p, SchedulerOptions o, mnemosyne::SlotCacheIface* c)
    : places(p), opts(std::move(o)), chats(c), eos(opts.eos_ids.begin(), opts.eos_ids.end()), n_slots(p.slots()),
      queues(p.copies()), slots(n_slots), ended(n_slots, 0), media(n_slots, opts.media_held), empty(n_slots, false) {
  if (const char* v = std::getenv("B70_STEP_LOG")) {
    if (std::string(v) != "1") throw std::invalid_argument("B70_STEP_LOG: 1 or unset, got \"" + std::string(v) + "\"");
    step_log = true;
  }
  uint32_t first = 0;
  for (uint32_t i = 0; i < p.copies(); ++i) {
    Lane& l = *lanes.emplace_back(std::make_unique<Lane>());
    l.copy = &p.copy(i);
    l.first = first;
    l.places = l.copy->slots();
    first += l.places;
    max_len = std::max(max_len, l.copy->max_len());
    if (l.places == 0) throw std::invalid_argument("MQBScheduler: a copy without a place");
    if (chats)
      l.copy->on_stored([this, &l](uint32_t request, uint32_t at) {
        const uint32_t slot = l.first + request;
        try {
          cache()->passing(slot, at, slots[slot]->pass_end);
        } catch (const std::exception& e) {   // the prompt is read on; it is no restore point
          std::print(stderr, "scheduler: slot {:d}'s snapshot at {:d} ids was not stored: {}\n", slot, at, e.what());
        }
      });
  }
  if (lanes.size() > 1)
    for (auto& lane : lanes)
      lane->thread = std::thread([this, l = lane.get()] {
        for (;;) {
          {
            std::unique_lock<std::mutex> lock(l->mu);
            l->cv.wait(lock, [&] { return l->go || l->quit; });
            if (l->quit) return;
            l->go = false;
          }
          run(*l);
          l->ended = true;
          bump();
        }
      });
}

MQBScheduler::Impl::~Impl() {
  if (common::beside.arg == this) common::beside = {};   // a caller that ticked it on this thread
  for (auto& l : lanes) {
    if (l->thread.joinable()) {
      {
        const std::lock_guard<std::mutex> lock(l->mu);
        l->quit = true;
      }
      l->cv.notify_all();
      l->thread.join();
    }
    l->copy->on_stored({});
  }
}

std::shared_ptr<Job> MQBScheduler::submit(SchedRequest r) {
  Impl& s = *impl_;
  if (r.prompt.empty()) throw std::invalid_argument("prompt encodes to zero tokens");
  if (r.prompt.size() + (r.reads ? 0 : 1) > s.max_len)
    throw std::invalid_argument("prompt is " + std::to_string(r.prompt.size()) + " tokens; max_model_len is " +
                                std::to_string(s.max_len));
  if (const std::string why = s.places.copy(0).refused(r.prompt, r.media.get()); !why.empty())
    throw std::invalid_argument(why);
  auto j = std::make_shared<Req>();
  j->max_tokens = r.max_tokens;   // clamped to its room at the grant
  j->fin.prompt_tokens = uint32_t(r.prompt.size());
  j->asked = uint32_t(r.prompt.size());
  j->req = std::move(r);
  j->eos = &s.eos;
  j->clock = [&s] { return s.now(); };
  if (!j->req.sampling.greedy || j->req.sampling.banning())
    j->sampler.emplace(j->req.sampling, s.places.copy(0).vocab_used());
  if (j->req.reads) {
    const SchedRequest::Reads& asked = *j->req.reads;
    j->head_ids.assign(asked.head_ids.begin(), asked.head_ids.end());
    j->reads = {.hidden = asked.hidden, .head = asked.head, .head_ids = j->head_ids, .prefix = asked.prefix};
  }
  if (j->req.session_store) j->past = std::make_unique<SessionPast>(j->req.session_store->client());
  {
    const std::lock_guard<std::mutex> lock(s.mu);
    if (!j->req.further && s.full()) return nullptr;
    j->arrived = s.now();
    j->order = s.next_order++;
    (s.queues.size() > 1 ? s.arrived : s.queues[0]).push_back(j);
    ++s.wake;
  }
  s.cv.notify_all();
  return j;
}

void MQBScheduler::incoming(int delta) {
  {
    const std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->incoming += delta;
    ++impl_->wake;
  }
  impl_->cv.notify_all();
}

void MQBScheduler::cancel(const std::shared_ptr<Job>& job) {
  if (!job) return;
  const ReqP j = std::static_pointer_cast<Req>(job);
  j->cancelled = true;
  bool queued = false;   // never granted: nobody else holds it once it is out of the queue
  {
    const std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->each_queue([&](auto& q) {
      queued = queued || std::erase_if(q, [&](const auto& w) { return w == j && w->fin.granted == 0; }) != 0;
    });
    impl_->queue_left = impl_->queue_left || queued;
    ++impl_->wake;
  }
  impl_->cv.notify_all();
  if (queued) impl_->finish(j, Finish::Cancelled);
}

void MQBScheduler::cancel_all() {
  {
    const std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->cancel_all = true;
    ++impl_->wake;
  }
  impl_->cv.notify_all();
}

bool MQBScheduler::full() const {
  const std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->full();
}
size_t MQBScheduler::waiting() const {
  const std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->queued();
}
size_t MQBScheduler::active() const {
  const std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->active;
}
double MQBScheduler::kv_usage() const { return impl_->kv_usage.load(std::memory_order_relaxed); }
PoolStatus MQBScheduler::pool_status() const {
  const std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->pool_status;
}

// An idle server holds the first request while others it has received are still being rendered and tokenized
// (incoming(); 6k-id prompts reach submit 15-25 ms apart though sent within 3 ms), up to kGatherS: they are granted
// together and share the first prompt call. Granted alone, the first would read its whole prompt and then write alone
// while the others' prompts run. A request with none behind it, or beside running ones, is granted at once.
double MQBScheduler::hold_remaining() const {
  Impl& s = *impl_;
  const std::lock_guard<std::mutex> lock(s.mu);
  const size_t free = s.n_slots - s.active, queued = s.queued();
  if (!s.holds() || queued == 0 || free == 0 || queued >= free) return -1;
  double first = std::numeric_limits<double>::max();
  s.each_queue([&](auto& q) {
    if (!q.empty()) first = std::min(first, q.front()->arrived);
  });
  return std::max(0.0, kGatherS - (s.now() - first));
}

bool MQBScheduler::tick() { return impl_->tick(); }

void MQBScheduler::start() {
  Impl& s = *impl_;
  if (s.thread.joinable()) return;
  {
    const std::lock_guard<std::mutex> lock(s.mu);
    s.stopping = false;
  }
  s.thread = std::thread([this, &s] {
    for (;;) {
      uint64_t seen = 0;
      {
        const std::lock_guard<std::mutex> lock(s.mu);
        if (s.stopping || common::card_faulted()) return;   // the server answers a fault's requests
        seen = s.wake;
      }
      bool did = false;
      try {
        did = s.tick();
      } catch (const std::exception& error) {
        std::print(stderr, "scheduler: tick failed: {}\n", error.what());
        if (common::card_faulted()) return;
        did = s.fail_held(error.what());
      }
      if (did) continue;
      const double hold = hold_remaining();
      std::unique_lock<std::mutex> lock(s.mu);
      const auto woken = [&] { return s.stopping || s.wake != seen; };
      if (hold >= 0) s.cv.wait_for(lock, std::chrono::duration<double>(hold), woken);
      // an idle server gives memory back too, and asks again for a request that found no pages
      else if (s.chats || !s.refused.empty()) s.cv.wait_for(lock, std::chrono::seconds(1), woken);
      else s.cv.wait(lock, woken);
    }
  });
}

void MQBScheduler::stop() {
  if (!impl_ || !impl_->thread.joinable()) return;
  {
    const std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->stopping = true;
  }
  impl_->cv.notify_all();
  impl_->thread.join();
}

// ---- a tick -------------------------------------------------------------------------------------------------------

bool MQBScheduler::Impl::tick() {
  bool did = false;
  for (auto& l : lanes)
    if (l->on && l->ended.exchange(false)) {
      l->on = false;
      take_in(*l);
      did = true;
    }
  if (chats) cache()->ease();
  if (cancels()) did = true;
  if (grants()) {
    did = true;
    short_restores();
  }
  expects();

  bool stepped = false;
  for (auto& l : lanes) {
    if (l->on || !plan(*l)) continue;
    did = stepped = true;
    if (l->thread.joinable()) {
      l->on = true;
      {
        const std::lock_guard<std::mutex> lock(l->mu);
        l->go = true;
      }
      l->cv.notify_all();
    } else {
      run(*l);
      ready_now();   // a step that waited for no card
      take_in(*l);
    }
  }
  const bool several = lanes.size() > 1;
  if (several || !stepped) ready_now();   // the copies' own threads wait for the cards
  if (chats) {   // copies run on beside the next step, not beside an idle server's sleep
    const bool runs = did || std::ranges::any_of(lanes, [](const auto& l) { return l->on; });
    if (runs) cache()->settle_ended();
    else cache()->settle();
  }
  publish();
  return did;
}

bool MQBScheduler::Impl::cancels() {
  std::vector<ReqP> dropped;
  bool left = false;   // a waiting request left the queue, here or in cancel()
  {
    const std::lock_guard<std::mutex> lock(mu);
    left = std::exchange(queue_left, false);
    if (std::exchange(cancel_all, false)) {
      each_queue([](auto& q) {
        for (const auto& j : q) j->cancelled = true;
      });
      for (const auto& j : slots)
        if (j) j->cancelled = true;
    }
    each_queue([&](auto& q) {
      for (const auto& j : q)
        if (j->cancelled) dropped.push_back(j);
      std::erase_if(q, [](const auto& j) { return j->cancelled.load(); });
    });
  }
  for (const auto& j : dropped) finish(j, Finish::Cancelled);
  bool did = !dropped.empty();
  if (restored()) did = true;
  for (uint32_t s = 0; s < n_slots; ++s) {
    const ReqP j = slots[s];
    if (!j || !j->cancelled || busy(lane_of(s))) continue;   // its copy finishes the step first
    // its restore runs on beside the others' steps: restored() takes it when that has ended, and it ends here then.
    // Files that are read for it fill host memory alone: it ends at once
    if (j->state == Req::State::Restoring && !j->from_disk) continue;
    finish(j, Finish::Cancelled);
    did = true;
  }
  if (did || left)   // the last waiting request may be gone: the pages borrowed for it go back
    for (uint32_t l = 0; l < lanes.size(); ++l)
      if (!busy(l)) give_back(l);
  return did;
}

// The copies' steps are planned from here on: what each request of `l` is to do. False: nothing.
bool MQBScheduler::Impl::plan(Lane& l) {
  l.jobs.clear();
  l.writing.clear();
  l.reading.clear();
  l.out = {};
  l.error = nullptr;
  std::vector<ReqP> writes, prompts;
  for (uint32_t s = l.first; s < l.first + l.places; ++s) {
    const ReqP j = slots[s];
    if (!j || j->state == Req::State::Restoring) continue;
    if (j->state == Req::State::Reading) {
      prompts.push_back(j);
      continue;
    }
    // the pages its rows may lie on: with none for the drafts, a row alone
    const uint32_t pos = l.copy->pos(local(s));
    if (grow(j, pos + l.copy->step_rows(), /*end=*/false) || grow(j, pos + 1)) writes.push_back(j);
  }
  std::erase_if(writes, [](const ReqP& j) { return !j->writing(); });   // a later one's growth paused it, or ended it
  std::erase_if(prompts, [](const ReqP& j) { return j->finished() || j->state != Req::State::Reading; });
  turns(prompts, !writes.empty());
  for (const ReqP& j : writes) {
    const uint32_t r = local(uint32_t(j->slot));
    berghain::Writing w{.request = r, .burst = j->burst, .text = j.get()};
    if (j->fed_at == j->fed.size()) j->fed.clear(), j->fed_at = 0;
    w.fed = std::span<const uint32_t>(j->fed).subspan(j->fed_at);
    if (j->sampler) {
      const uint32_t fed = uint32_t(w.fed.size());
      j->sampler->at(l.copy->pos(r) + fed, j->told ? std::nullopt : std::optional(j->pending));
      w.sampler = &*j->sampler;
      w.temperature = j->sampler->temperature();
      w.seed = j->sampler->key();
    }
    l.writing.push_back(w);
    l.jobs.push_back(j);
  }
  l.answers = l.jobs.size();
  for (const ReqP& j : prompts) {
    const uint32_t s = uint32_t(j->slot);
    berghain::Reading r{.request = local(s), .from = j->read_from, .points = j->points, .burst = j->burst,
                        .alone = j->alone};
    r.ids = std::span<const uint32_t>(j->req.prompt).subspan(j->prefilled, j->pass_end - j->prefilled);
    if (j->req.reads) {
      r.sets = j->req.reads->sets;
      r.reads = &j->reads;
      r.into = &j->rows;
    } else if (j->pass_end == j->req.prompt.size() && j->room() != 0) {   // its end gives its first id
      r.text = j.get();
      if (j->sampler) {
        j->sampler->at(j->pass_end - 1, std::nullopt);
        r.sampler = &*j->sampler;
      }
      if (chats && !j->resumed) {
        const bool alone = std::ranges::count_if(slots, [](const ReqP& o) { return o != nullptr; }) == 1;
        if (void* const head = cache()->prompt_end(s, alone))
          r.head = {static_cast<float*>(head), l.copy->vocab()};
      }
    }
    l.reading.push_back(r);
    l.jobs.push_back(j);
  }
  if (!l.jobs.empty()) return l.stepped = true;
  return std::exchange(l.stepped, false);   // once more when the last request has left
}

// The order the waiting prompts take their turns in: the oldest first. Beside answers the next ones are a prompt that has
// seen as many rows of others read as its own prompt holds, then those with the fewest rows left, in steps of a power
// of two, so prompts of about one length go in the order they came.
void MQBScheduler::Impl::turns(std::vector<ReqP>& prompts, bool answers) const {
  std::ranges::sort(prompts, {}, &Req::order);
  if (!answers || prompts.size() < 3) return;
  const auto turn = [](const ReqP& j) {
    const uint32_t rest = j->pass_end - j->prefilled;
    if (j->passed >= j->read + rest) return -1;
    return rest <= kTurnRows ? 0 : int(std::bit_width((rest - 1) / kTurnRows));
  };
  std::ranges::stable_sort(prompts.begin() + 1, prompts.end(), {}, turn);
}

bool MQBScheduler::Impl::somebody_waits() {
  const std::lock_guard<std::mutex> lock(mu);
  return stopping || cancel_all || (active < n_slots && (queued() != 0 || incoming > 0));
}

// The step itself: on the tick's thread, or on the copy's.
void MQBScheduler::Impl::run(Lane& l) {
  const double last = l.t0 + l.ms / 1e3;
  l.t0 = now();
  l.after = last > 0 ? (l.t0 - last) * 1e3 : 0;
  const common::RoundTimed timed(step_log ? &l.parts : nullptr);
  if (step_log) l.parts.begin();
  // a prompt call that no answer waits for ends early for a request that could start and for a prompt that nobody waits for
  const auto stop = [&] {
    return somebody_waits() || std::ranges::any_of(l.jobs, [](const ReqP& j) { return j->cancelled.load(); });
  };
  try {
    l.out = l.copy->rounds().step(l.writing, l.reading, stop);
  } catch (...) {
    l.error = std::current_exception();
  }
  l.ms = (now() - l.t0) * 1e3;
  if (step_log) l.took = l.parts.line();
}

// What the step gave its requests.
void MQBScheduler::Impl::take_in(Lane& l) {
  if (l.jobs.empty()) return;
  const std::vector<ReqP> jobs = std::exchange(l.jobs, {});
  if (l.error) {   // it took no request's state: no copy can say what each of them has
    std::string why;
    try {
      std::rethrow_exception(l.error);
    } catch (const std::exception& e) {
      why = e.what();
    }
    for (const ReqP& j : jobs) finish(j, Finish::Error, why);
    return;
  }
  uint32_t rows = 0;
  for (size_t i = l.answers; i < jobs.size(); ++i) rows += l.out[i].read;
  if (step_log)
    std::print(stderr, "step log: {:.3f} {:.1f} ms, {:d} requests write, {:d} prompt rows of {:d} requests; "
               "{:.2f} ms after the last step; {}\n",
               l.t0, l.ms, l.answers, rows, jobs.size() - l.answers, l.after, l.took);
  const std::string failure(l.copy->rounds().failure());
  std::vector<ReqP> gone;
  for (size_t i = 0; i < jobs.size(); ++i) {
    const berghain::Round::Outcome& o = l.out[i];
    const ReqP& j = jobs[i];
    if (i >= l.answers) {
      j->fin.prefill_ms += o.read_ms;
      j->read += o.read;
      j->passed += rows - o.read;
    }
    try {
      if (o.lost) {
        gone.push_back(j);
        j->alone = i >= l.answers;
      } else if (o.refused) {
        using By = berghain::Refused::By;
        const By by = o.refused->by;
        j->ends = Finish::Error;
        j->error = o.refused->why;
        j->fin.fault = by == By::Request ? Finish::Request : by == By::Pool ? Finish::Pool : Finish::Server;
      } else if (i < l.answers) wrote(j, o);
      else did_read(j, o);
    } catch (const std::exception& e) {
      j->ends = Finish::Error;
      j->error = e.what();
    }
  }
  for (const ReqP& j : jobs) {   // every place stands where its request's ids end: now the ends, and their snapshots
    if (j->ends) finish(j, *j->ends, std::move(j->error));
    else ready_later(j);
  }
  for (const ReqP& j : gone)
    if (!j->finished()) lost(j, failure);
}

// The ids an answer's place has consumed, and the one it consumes next.
void MQBScheduler::Impl::wrote(const ReqP& j, const berghain::Round::Outcome& o) {
  if (o.ids.empty() && o.fed == 0) return;
  if (const auto& d = o.drafts; d.verified != 0) {
    auto at = std::ranges::find(j->fin.drafts, d.source, &DraftCounts::source);
    if (at == j->fin.drafts.end()) at = j->fin.drafts.insert(at, {.source = std::string(d.source)});
    ++at->steps;
    at->trees += d.tree;
    at->drafts += d.verified;
    at->kept += std::min(d.kept, uint32_t(o.ids.size()) - 1);
    at->depths.resize(std::max<size_t>(at->depths.size(), d.depth + 1));
    ++at->depths[d.depth];
  }
  std::vector<uint32_t> on{j->next};
  on.insert(on.end(), j->fed.begin() + std::ptrdiff_t(j->fed_at), j->fed.begin() + std::ptrdiff_t(j->fed_at + o.fed));
  on.insert(on.end(), o.ids.begin(), o.ids.end());
  j->fed_at += o.fed;
  j->next = j->pending = on.back();
  if (chats)
    for (size_t i = 0; i + 1 < on.size(); ++i) cache()->fed(uint32_t(j->slot), on[i]);
}

// The rows of a prompt that are in: a snapshot where they end, and with the prompt's end its first id.
void MQBScheduler::Impl::did_read(const ReqP& j, const berghain::Round::Outcome& o) {
  if (o.read == 0) return;
  j->expected.reset();
  j->prefilled += o.read;
  const bool end = j->prefilled == j->pass_end;
  if (j->req.reads) {
    if (!end) throw std::logic_error("scheduler: a run that hands rows back was read in part");
    j->fin.begun = now();
    j->ends = Finish::Stop;
    if (j->req.on_read) j->req.on_read(std::move(j->rows));
    return;
  }
  if (chats) cache()->prefilled(uint32_t(j->slot), j->prefilled, end, j->pass_end);
  if (end) begun(j);
}

// Its prompt is in, by the prompt pass or from the prefix cache. The ids behind the prompt pass go in first; ids the
// server wrote before the first one take that one's place.
void MQBScheduler::Impl::begun(const ReqP& j) {
  const uint32_t slot = uint32_t(j->slot), r = local(slot), at = j->prefilled;
  serve::ServedCopy& c = copy(slot);
  const std::vector<uint32_t>& prompt = j->req.prompt;
  if (at < prompt.size()) {
    j->pending = prompt[at];
    j->fed.assign(prompt.begin() + at + 1, prompt.end());
    j->fed_at = 0;
    j->told = true;
    c.rounds().pend(r, j->pending);
  } else {
    if (j->fresh && j->room() != 0) {   // the prefix cache held the prompt's end: its first id comes from the head image
      const std::span<const float> head = c.head(r);
      uint32_t id = 0;
      if (j->sampler) {
        j->sampler->at(at - 1, std::nullopt);
        id = j->sampler->draw_whole(head);
      } else {
        id = uint32_t(std::ranges::max_element(head.first(c.vocab_used())) - head.begin());
      }
      c.rounds().pend(r, id);
      (void)j->takes({&id, 1}, 0);
    }
    if (std::exchange(j->first, false)) c.rounds().pend(r, j->pending, true);   // the id drawn is dropped
  }
  j->next = j->pending;
  if (j->fin.begun == 0) j->fin.begun = now();
  if (!j->ends && j->room() == 0) j->ends = Finish::Length;
  j->state = Req::State::Writing;
}

void MQBScheduler::Impl::ready_later(const ReqP& j) {
  if (!j->req.on_ready || j->finished()) return;
  ready.push_back(j);
  common::beside = {[](void* s) noexcept { static_cast<Impl*>(s)->ready_now(); }, this};
}

void MQBScheduler::Impl::ready_now() noexcept {
  if (common::beside.arg == this) common::beside = {};
  for (const auto& j : std::exchange(ready, {}))
    if (!j->finished()) j->req.on_ready();
}

void MQBScheduler::Impl::publish() {
  if (opts.kv_usage) {
    double used = 0, total = 0, taken = 0;   // taken: the pages out of the free lists, each once whoever shares it
    for (const auto& l : lanes) {
      const serve::ServedCopy::Pages p = l->copy->pages();
      total += p.now;
      taken += p.now - std::min(p.now, p.free);
    }
    for (uint32_t s = 0; s < n_slots; ++s)
      if (slots[s]) used += copy(s).pages_held(local(s));
    kv_usage.store(total > 0 ? std::min(std::min(used, taken) / total, 1.0) : 0.0, std::memory_order_relaxed);
  }
  if (opts.pool_status && now() - pool_status_at >= 0.1) {
    PoolStatus st;
    for (const auto& l : lanes) {
      const serve::ServedCopy::Pages p = l->copy->pages();
      st.pages += p.now;
      st.free += p.free;
      st.borrowed += p.borrowed;
      st.ceiling += p.ceiling;
      st.page_positions = l->copy->block();
    }
    const std::lock_guard<std::mutex> lock(mu);
    pool_status = st;
    pool_status_at = now();
  }
}

// ---- grants -------------------------------------------------------------------------------------------------------

// The free place of copy `lane` whose resident chat matches the most of the prompt; among equal matches the one that
// holds least, so a new conversation does not evict a long one while another place holds nothing. The places marked in
// `but` are left out.
int MQBScheduler::Impl::pick_slot(const Req& j, uint32_t lane, std::span<const uint8_t> but) {
  const Lane& l = *lanes[lane];
  if (l.copy->max_len() < least_len(j)) return -1;
  int best = -1;
  uint32_t best_match = 0, best_held = 0;
  for (uint32_t s = l.first; s < l.first + l.places; ++s) {
    if (slots[s] || but[s]) continue;
    const uint32_t m = session_match(j, s), h = pages_held(s);
    if (best >= 0 && (m < best_match || (m == best_match && h >= best_held))) continue;
    best = int(s);
    best_match = m;
    best_held = h;
  }
  return best;
}

// Several copies: the one a new request queues on (-1: every queue is full), `waiting` the requests each queue holds. A
// copy with a free place beyond its queue starts the request now; among those the one holding the longest start of it,
// else the fewest running and queued requests, then the most free pages (a request granted this tick has taken no pages
// yet, so the count of requests comes first). With no such copy the request waits: on the one holding its start if that
// queue has room, else on the least loaded one.
int MQBScheduler::Impl::pick_lane(const Req& j, const std::vector<size_t>& waiting) {
  const uint32_t n = uint32_t(lanes.size());
  std::vector<uint32_t> match(n, 0), running(n, 0);
  std::vector<size_t> free(n, 0);
  for (uint32_t s = 0; s < n_slots; ++s) {
    const uint32_t l = lane_of(s);
    if (slots[s]) {
      ++running[l];
      continue;
    }
    ++free[l];
    match[l] = std::max(match[l], session_match(j, s));
  }
  int best = -1;
  const auto better = [&](uint32_t l) {
    if (best < 0) return true;
    const uint32_t b = uint32_t(best);
    if (match[l] != match[b]) return match[l] > match[b];
    if (running[l] + waiting[l] != running[b] + waiting[b]) return running[l] + waiting[l] < running[b] + waiting[b];
    return lanes[l]->copy->pages().free > lanes[b]->copy->pages().free;
  };
  for (const bool starts : {true, false}) {
    for (uint32_t l = 0; l < n; ++l) {
      if (lanes[l]->copy->max_len() < least_len(j)) continue;
      if ((starts ? free[l] > waiting[l] : waiting[l] < free[l] + opts.queue_depth) && better(l)) best = int(l);
    }
    if (best >= 0) break;
  }
  return best;
}

// The arrived requests, in order, each to a copy's queue; one every queue is full for stays at the head of the arrivals.
void MQBScheduler::Impl::place_waiting() {
  std::vector<ReqP> now_here;
  std::vector<size_t> waiting(lanes.size(), 0);
  {
    const std::lock_guard<std::mutex> lock(mu);
    now_here.assign(arrived.begin(), arrived.end());
    arrived.clear();
    for (size_t l = 0; l < lanes.size(); ++l) waiting[l] = queues[l].size();
  }
  std::vector<std::vector<ReqP>> placed(lanes.size());
  std::vector<ReqP> left;
  for (const ReqP& j : now_here) {
    const int l = pick_lane(*j, waiting);
    if (l < 0) {
      left.push_back(j);
      continue;
    }
    ++waiting[size_t(l)];
    placed[size_t(l)].push_back(j);
  }
  const std::lock_guard<std::mutex> lock(mu);
  for (size_t l = 0; l < lanes.size(); ++l) queues[l].insert(queues[l].end(), placed[l].begin(), placed[l].end());
  arrived.insert(arrived.begin(), left.begin(), left.end());
}

// Up to `n` requests from the queues of copies with no free place, for `lane`, which has some left behind its own queue:
// each would wait for a running request there, and starts now on this copy, cold.
void MQBScheduler::Impl::steal(uint32_t lane, size_t n, std::vector<ReqP>& into) {
  std::vector<uint32_t> free(lanes.size(), 0);
  for (uint32_t s = 0; s < n_slots; ++s) free[lane_of(s)] += !slots[s];
  const std::lock_guard<std::mutex> lock(mu);
  for (uint32_t o = 0; o < lanes.size() && n != 0; ++o) {
    if (o == lane || free[o] != 0) continue;
    for (auto& q = queues[o]; n != 0 && !q.empty(); --n) {
      into.push_back(q.front());
      q.pop_front();
    }
  }
}

// In arrival order. A request the pool has no pages for waits while those behind it take the free places, and counts
// them. Once as many have passed it as its copy has places, those are kept for it: nobody who came after it starts there
// until it has, so the running requests' pages come back to it (they go on, idle chats leave as ever). A paused request
// comes back before it. One the pool cannot hold with nothing else running there ends with an error.
bool MQBScheduler::Impl::grants() {
  bool did = false;
  if (lanes.size() > 1) place_waiting();
  std::erase_if(refused, [](const Refused& r) { return r.job->slot >= 0 || r.job->finished(); });
  const auto refusal = [&](const ReqP& j) {
    const auto r = std::ranges::find(refused, j, &Refused::job);
    return r != refused.end() ? &*r : nullptr;
  };
  const auto kept_at = [&](const Refused& r) { return r.passed >= lanes[lane_of(r.slot)]->places; };
  const auto kept_for = [&](const ReqP& j) {   // its copy's places are kept for it
    const Refused* r = refusal(j);
    return r != nullptr && kept_at(*r);
  };
  const auto kept_from = [&](const ReqP& j, uint32_t slot) {   // ... for one that came before `j`
    return !j->resumed && std::ranges::any_of(refused, [&](const Refused& r) {
      return r.job->order < j->order && r.job->slot < 0 && !r.job->finished() && together(r.slot, slot) && kept_at(r);
    });
  };
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    if (busy(lane)) continue;   // a copy whose step runs is asked nothing
    std::vector<ReqP> granted;
    size_t steals = 0;
    {
      const std::lock_guard<std::mutex> lock(mu);
      auto& q = queues[lane];
      size_t free = 0;
      for (uint32_t s = lanes[lane]->first; s < lanes[lane]->first + lanes[lane]->places; ++s) free += !slots[s];
      if (free != 0 && !q.empty()) {
        const bool go = !holds() || q.size() >= free || now() - q.front()->arrived >= kGatherS;
        if (go && std::ranges::any_of(q, kept_for))
          std::stable_partition(q.begin(), q.end(), [](const auto& w) { return w->resumed; });
        // the requests that wait together now are one burst
        if (go && std::ranges::any_of(q, [](const auto& w) { return w->burst == 0; })) {
          ++bursts;
          for (const auto& w : q)
            if (w->burst == 0) w->burst = bursts;
        }
        // a request the places are kept for is asked every tick, beside as many others as there are free places
        for (size_t others = 0; go && !q.empty() && (others < free || kept_for(q.front()));) {
          others += !kept_for(q.front());
          granted.push_back(q.front());
          q.pop_front();
        }
      }
      if (lanes.size() > 1 && granted.size() < free && q.empty()) steals = free - granted.size();
    }
    if (steals != 0) steal(lane, steals, granted);
    granting = granted;
    std::vector<ReqP> back;
    std::vector<uint8_t> waited(n_slots, 0);   // the places requests of this tick wait at, one each
    for (const ReqP& j : granted) {
      // One the pool had no pages for compares its prompt with every idle chat again only once a place, pages or a chat
      // have changed, or after kAskAgainS: a prompt that is read stores blocks it may share.
      bool unchanged = false;   // ... and nothing did in that time
      if (Refused* r = refusal(j); r && lane_of(r->slot) == lane) {
        if (r->change == changes && now() - r->at < kAskAgainS) {
          back.push_back(j);
          continue;
        }
        unchanged = r->change == changes;
        r->change = changes;
        r->at = now();
      }
      std::vector<uint8_t> tried = waited;
      int slot = pick_slot(*j, lane, tried);
      // The pool must cover the reservation: idle chats leave the card for it, else the request waits.
      const auto room = [&](uint32_t s) {
        if (kept_from(j, s)) return false;
        // make_room counts the place's pages as the request's. A chat the grant gives up whole (a paused request brings
        // its own rows, the store does not know the chat, or they have no id in common) leaves the card here, so that
        // only its pages that came back count: one shared with a running request stays with that one. A request a grant
        // put back gets a place whose chat it continues whole or that holds nothing and, where the pool can hold it, the
        // page a private copy takes: its grant then finds what was counted.
        const bool again = j->returned;
        // while other requests run, a place is taken once the copies that read its chat have ended (for kPlaceWaitS at
        // most): its rows go to the store beside the steps, and nobody waits for them
        const bool beside = chats && active != 0;
        if (pages_held(s) != 0) {
          const uint32_t m = match(*j, s), h = held(s);
          if (beside && put_off(*j, s, j->parked != 0 ? 0 : m)) return false;
          if (j->parked != 0 || h == 0 || m == 0 || (again && m < h)) evict(s, m);
        }
        const uint32_t upto = reserve_upto(*j, s), blk = copy(s).block();
        const bool more = again && (uint64_t(upto) + blk - 1) / blk < copy(s).pages().now;
        // The pages its start maps from a chat on the cards take no free page (once a request: Req::no_share). begin()'s
        // rule: a block the restore goes past is mapped where that chat also agrees on the id after it.
        uint32_t shared = 0;
        int donor = -1;
        if (chats && !j->req.reads && !again && !j->no_share && j->parked == 0) {
          const mnemosyne::SlotCacheIface::Known k = cache()->known(s, ids_of(*j));
          shared = (k.on_cards >= k.in_store ? k.in_store : k.on_cards - std::min(k.on_cards, 1u)) / blk;
          donor = k.donor;
        }
        j->counted_shared = shared != 0;
        return make_room(s, upto, more ? 1 : 0, shared, donor, beside ? j.get() : nullptr);
      };
      // A place whose chat is still on its way to the store: another free one takes the request at once, unless it goes on
      // with that chat. Where every one of them waits, the request waits for the first, and the next request for a place
      // of its own.
      bool ok = false;
      int first = -1;
      for (;;) {
        vacating = -1;
        ok = slot >= 0 && room(uint32_t(slot));
        if (ok || slot < 0 || vacating != slot) break;
        if (first < 0) first = slot;
        if (session_match(*j, uint32_t(slot)) != 0) break;
        tried[size_t(slot)] = 1;
        slot = pick_slot(*j, lane, tried);
      }
      if (!ok && first >= 0) vacating = slot = first;
      if (!ok && vacating >= 0) {   // nothing refused it: it asks again when the copies have ended
        if (j->put_off < 0 || j->put_off_at != vacating) {
          j->put_off = now();
          j->put_off_at = vacating;
        }
        waited[size_t(slot)] = 1;
        back.push_back(j);
        continue;
      }
      j->put_off = -1;   // a refusal for want of pages, or its place: the next wait for copies is a new one
      if (!ok) {
        if (slot >= 0 && !kept_from(j, uint32_t(slot))) {
          if (Refused* r = refusal(j)) r->slot = uint32_t(slot);   // it may wait on another copy by now (steal)
          else refused.push_back({j, uint32_t(slot), 0, changes, now()});
        }
        if ((kept_for(j) || (unchanged && refusal(j) != nullptr)) && slot >= 0) {
          const uint32_t at = refusal(j)->slot;
          bool running = false;
          for (uint32_t s = 0; s < n_slots; ++s) running = running || (slots[s] && together(s, at));
          if (!running && !kept_from(j, at)) {   // nothing is left to end and give it pages
            j->fin.fault = Finish::Pool;
            finish(j, Finish::Error, "scheduler: the KV pool cannot hold this request's start");
            did = true;
            continue;
          }
        }
        back.push_back(j);
        continue;
      }
      grant(j, uint32_t(slot));
      did = true;
      if (j->slot < 0 && !j->finished()) {   // the pool did not hold its start: it waits again
        short_again(j, uint32_t(slot));
        back.push_back(j);
        continue;
      }
      for (Refused& r : refused)   // the earlier ones of this copy
        if (r.job->order < j->order && r.job->slot < 0 && !r.job->finished() && together(r.slot, uint32_t(slot)) &&
            ++r.passed == lanes[lane]->places)
          std::print(stderr, "scheduler: a request has waited for KV pages while {:d} others started: no later request "
                             "starts on its card until it has\n", r.passed);
    }
    if (!back.empty()) {
      const std::lock_guard<std::mutex> lock(mu);
      for (auto it = back.rbegin(); it != back.rend(); ++it) queues[lane].push_front(*it);
    }
    granting.clear();
  }
  return did;
}

// The second grant in a row that the pool did not hold: the request waits for a change, as one refused before its grant
// does.
void MQBScheduler::Impl::short_again(const ReqP& j, uint32_t slot) {
  if (j->short_grants != 2) return;
  if (const auto r = std::ranges::find(refused, j, &Refused::job); r != refused.end())
    *r = {j, slot, r->passed, changes, now()};
  else refused.push_back({j, slot, 0, changes, now()});
}

// The requests that stay in the queue: what the first prompt call of each reads from the drive is read while it waits,
// from where the store restores its chat on. Once a request.
void MQBScheduler::Impl::expects() {
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    if (busy(lane)) continue;   // a copy whose step runs is asked nothing
    std::vector<ReqP> wait;
    {
      const std::lock_guard<std::mutex> lock(mu);
      std::ranges::copy_if(queues[lane], std::back_inserter(wait),
                           [](const ReqP& j) { return !j->awaited && !j->resumed && !j->req.reads; });
    }
    for (const ReqP& j : wait) {
      j->awaited = true;
      const uint32_t from = chats ? cache()->known(lanes[lane]->first, ids_of(*j)).in_store : 0;
      if (from >= j->asked) continue;
      std::shared_ptr<void> reads = lanes[lane]->copy->expect(j->req.prompt, from);
      const std::lock_guard<std::mutex> lock(mu);   // cancelled meanwhile: it has left the queue, and its reads go
      if (std::ranges::contains(queues[lane], j)) j->expected = std::move(reads);
    }
  }
}

void MQBScheduler::Impl::grant(const ReqP& j, uint32_t slot) {
  contract_assert(slot < n_slots && !slots[slot]);   // a free place
  {
    const std::lock_guard<std::mutex> lock(mu);
    ++active;
  }
  slots[slot] = j;
  ++changes;
  j->slot = int(slot);
  j->put_off = -1;   // a request that waits again later gets the whole time again
  j->fin.slot = j->slot;
  if (j->fin.granted == 0) j->fin.granted = now();   // a paused request's grant again: its first one stands
  j->read = j->passed = 0;
  j->max_tokens = std::min(j->max_tokens, copy(slot).max_len() - j->asked);
  if (!j->resumed) j->pass_end = j->asked - (j->req.split_last && chats ? 1 : 0);
  start(j);
}

// The start of a request on the place it holds: the chat before it leaves, what the store has of its prompt comes, its
// pages, its points. Where files are read for it the others step meanwhile, and restored() calls this again behind
// them.
void MQBScheduler::Impl::start(const ReqP& j) {
  const uint32_t slot = uint32_t(j->slot), r = local(slot);
  serve::ServedCopy& c = copy(slot);
  const bool again = std::exchange(j->from_disk, false);
  j->state = Req::State::Reading;
  std::vector<uint32_t>& prompt = j->req.prompt;
  bool taken = true;       // the request's pages
  bool unparked = false;   // a paused request's rows are on the card again
  try {
    uint32_t restart = 0;
    const double t0 = now();   // B70_STEP_LOG: the grant's parts
    // A place whose idle chat this request leaves after m ids keeps those ids' pages: begin() loads the state at a point
    // of them and reads from the prefix cache only what the card does not hold. A paused request brings its own rows;
    // without one id in common the chat is given up as an eviction does.
    if (!again && pages_held(slot) != 0) {
      const uint32_t m = match(*j, slot);
      const uint32_t pages = pages_held(slot), ids = held(slot);
      const mnemosyne::GivenAway g = give(slot, m, /*grant=*/true, /*rows_stay=*/j->parked == 0);
      if (g.left) left_line(slot, m, ids, pages, g.restorable);
      empty[slot] = g.left;
    }
    const bool was_empty = empty[slot];
    empty[slot] = false;
    const double t1 = now();
    uint32_t system_at = 0;
    if (j->parked != 0) {   // paused: every id it wrote but the pending ones is on the card again, as it was
      cache()->unpark(slot, std::exchange(j->parked, 0));
      unparked = true;
      restart = j->parked_at;
      if (restart < j->pass_end) system_at = cache()->system_point(slot, j->req.system, j->pass_end);
    } else if (j->req.reads) {
      if (chats) cache()->fail(slot);   // no chat is on the place from here on
      c.reset(r);
    } else if (chats) {
      const std::vector<uint32_t>& ids = ids_of(*j);
      const bool beside = active > 1;   // what it restores comes from host memory beside the others' steps
      // a request computed again restores of its own prompt alone; the whole of it only where no id goes in behind it
      restart = j->resumed ? cache()->begin(slot, {ids.begin(), ids.begin() + j->asked}, false, beside)
                           : cache()->begin(slot, ids, !j->req.split_last, beside);
      if (restart == mnemosyne::SlotCacheIface::kFromDisk) {
        // The pages the admission made room for are its own from here on. Where it counted on another chat's the pool
        // may have too few of them now: none are kept then, and its start behind the files asks as any does
        (void)take_pages(slot, reserve_upto(*j, slot));
        j->state = Req::State::Restoring;
        j->from_disk = true;
        return;
      }
      system_at = cache()->system_point(slot, j->req.system, j->pass_end);
    } else if (!was_empty) {
      c.reset(r);
    }
    const double t2 = now();
    // the request's positions and image rows - and plain positions again after a request with images on the place
    if (j->req.media || media[slot]) c.set_media(r, j->req.media);
    media[slot] = j->req.media != nullptr;
    // The reservation the admission made room for. Where the pool does not hold it after all (the chat cut above shared
    // pages with a running request: those stay with it), idle chats on the card make the rest, and then the one page
    // more a restore onto shared pages needs for its first write's private copy.
    const uint32_t upto = reserve_upto(*j, slot);
    taken = take_pages(slot, upto);
    for (uint32_t extra = 0; !taken && extra < 2; ++extra) taken = make_room(slot, upto, extra) && take_pages(slot, upto);
    if (taken) {
      if (step_log)
        std::print(stderr, "step log: grant slot {:d}: evict {:.1f} ms, prefix begin {:.1f} ms (restart {:d}), pages {:.1f} ms\n",
                   slot, (t1 - t0) * 1e3, (t2 - t1) * 1e3, restart, (now() - t2) * 1e3);
      j->prefilled = j->read_from = restart;
      j->fresh = restart == prompt.size();
      if (!j->resumed) j->fin.cached_tokens = restart;
      j->points.clear();
      if (j->req.reads) j->points.push_back(j->pass_end);
      for (uint32_t p = restart; p < j->pass_end && !j->req.reads;) {
        const uint32_t next = c.next_point(p, j->pass_end);
        p = system_at > p && system_at < next ? system_at : next;
        j->points.push_back(p);
      }
      // Each point parts the rows of a call. Of points that end the prompt no more than a step of the restore grid apart
      // the first stands: a later turn that restored at the other reads that step again.
      for (auto& at = j->points; at.size() > 2 && at[at.size() - 2] - at[at.size() - 3] <= c.restore_grid();)
        at.erase(at.end() - 2);
      if (!j->req.reads && restart < j->pass_end)
        j->expected = c.expect(std::span<const uint32_t>(prompt).first(j->pass_end), restart);
      j->fed.clear();
      j->fed_at = 0;
      j->kept.clear();
      c.rounds().begin(r, std::span<const uint32_t>(prompt).first(std::max(restart, j->pass_end)), j->past.get());
    }
  } catch (const std::exception& error) {
    // A restore that finds no page for its rows throws: the place's pages and the free ones are then fewer than the
    // reservation. Any other failure ends the request.
    const uint32_t blk = c.block();
    taken = pages_held(slot) + c.pages().free >= (uint64_t(reserve_upto(*j, slot)) + blk - 1) / blk;
    if (taken) {
      finish(j, Finish::Error, error.what());
      return;
    }
  }
  if (!taken) {
    // The pool did not hold the request's start: it waits again at the head of its queue, the grant undone. Its place is
    // empty; what it restored is held in the prefix cache for its next grant, a paused request's rows in host memory
    // again. A request this happens to twice in a row ends where nobody else runs on the copy, whose end would give it pages
    // (an admission that counted shared pages and found fewer is no such grant: the next asks for all of them).
    const bool counted = std::exchange(j->counted_shared, false);
    j->returned = j->no_share = true;
    j->short_grants = uint8_t(std::min(j->short_grants + !counted, 2));
    if (j->short_grants == 2 && std::ranges::none_of(slots, [&](const ReqP& o) {
          return o && o != j && together(uint32_t(o->slot), slot);
        })) {
      j->fin.fault = Finish::Pool;
      finish(j, Finish::Error, "scheduler: no KV pages left on the card for this request's start");
      return;
    }
    const uint32_t pages = pages_held(slot);
    try {
      if (unparked) j->parked = cache()->park(slot);
    } catch (const std::exception& e) {
      std::print(stderr, "scheduler: a paused request's session on slot {:d} was not saved: {}\n", slot, e.what());
    }
    try {
      (void)give(slot, UINT32_MAX);
      if (media[slot]) c.set_media(r, nullptr);
    } catch (const std::exception& e) {
      if (chats) cache()->fail(slot);
      finish(j, Finish::Error, e.what());
      return;
    }
    media[slot] = false;
    std::print(stderr, "scheduler: slot {:d}'s request waits again at the head of the queue: the kv pool did not hold "
                       "its start ({:d} KV pages back to the pool)\n", slot, pages);
    slots[slot] = nullptr;
    j->slot = -1;
    j->fin.slot = -1;
    if (!j->resumed) j->fin.granted = 0;
    j->state = Req::State::Waiting;
    const std::lock_guard<std::mutex> lock(mu);
    --active;
    return;
  }
  j->returned = false;
  j->short_grants = 0;
  j->counted_shared = false;
  if (chats && cache()->filling(slot)) {   // its restore runs on: restored() takes it from here
    j->state = Req::State::Restoring;
    return;
  }
  if (j->prefilled >= j->pass_end) whole(j);
}

// A request whose prompt the prefix cache held to its end: no pass.
void MQBScheduler::Impl::whole(const ReqP& j) {
  try {
    begun(j);
  } catch (const std::exception& e) {
    return finish(j, Finish::Error, e.what());
  }
  if (j->ends) finish(j, *j->ends, std::move(j->error));
  else ready_later(j);
}

// The requests whose restore has ended go on, and so do those whose files are in host memory. With nothing else to run
// the tick waits for a restore, and for files a few ms at a time: who arrives meanwhile starts beside them. True when
// one went on, or files were waited for.
bool MQBScheduler::Impl::restored() {
  bool runs = false, any = false;
  for (const auto& j : slots) {
    runs = runs || (j && j->state != Req::State::Restoring);
    any = any || (j && j->state == Req::State::Restoring);
  }
  if (!any) return false;
  bool went = false;
  for (uint32_t s = 0; s < n_slots; ++s) {
    const ReqP j = slots[s];
    if (!j || j->state != Req::State::Restoring || j->from_disk || busy(lane_of(s))) continue;
    try {
      if (cache()->filling(s, /*wait=*/!runs && !went)) continue;
    } catch (const std::exception& e) {   // a copy failed: the place is given back clean, the prompt read once more
      j->state = Req::State::Reading;
      went = true;
      try {
        if (std::exchange(j->again, true)) {
          finish(j, Finish::Error, std::string(e.what()) + " - a second time");
        } else {
          requeue(j);
          std::print(stderr, "scheduler: slot {:d}'s request is read again, its restore from the prefix cache failed: {}\n",
                     s, e.what());
        }
      } catch (const std::exception& again) {
        finish(j, Finish::Error, std::string(e.what()) + " - and its slot did not start again: " + again.what());
      }
      continue;
    }
    went = true;
    j->state = Req::State::Reading;
    if (j->prefilled >= j->pass_end) whole(j);
  }
  // Behind the restores that have ended, whose entries the store holds no longer: the files of the next one find room
  int files = -1;   // a place whose files are still read
  for (uint32_t s = 0; s < n_slots; ++s) {
    const ReqP j = slots[s];
    if (!j || !j->from_disk || j->cancelled || busy(lane_of(s))) continue;   // cancels() ends a cancelled one
    if (cache()->reading(s)) {
      files = int(s);
      continue;
    }
    went = true;
    granting = {j};
    start(j);
    granting.clear();
    if (j->slot < 0 && !j->finished()) {   // the pool did not hold its start: it waits again, where its arrival puts it
      short_again(j, s);
      const std::lock_guard<std::mutex> lock(mu);
      auto& q = queues[lane_of(s)];
      q.insert(std::ranges::find_if(q, [&](const auto& w) { return w->order > j->order; }), j);
    }
  }
  if (files < 0 || runs || went) return went;
  (void)cache()->reading(uint32_t(files), /*wait=*/true);
  return true;
}

// Behind the grants: the requests whose restore ends within kRestoreWaitS are read in the step that comes now.
void MQBScheduler::Impl::short_restores() {
  const auto from = std::chrono::steady_clock::now();
  const auto waits = [&] {
    return std::ranges::any_of(slots, [&](const ReqP& j) {
      return j && j->state == Req::State::Restoring && !j->from_disk && !busy(lane_of(uint32_t(j->slot)));
    });
  };
  const auto stepped = [](const auto& l) { return l->on && l->ended.load(); };   // another copy's: taken in first
  while (waits() && !std::ranges::any_of(lanes, stepped)) {
    if (restored()) continue;
    if (std::chrono::steady_clock::now() - from >= std::chrono::duration<double>(kRestoreWaitS)) return;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

// ---- a request leaves its place -----------------------------------------------------------------------------------

// Never throws: a request ends here whatever its callbacks or the cache do.
void MQBScheduler::Impl::finish(const ReqP& j, Finish::Reason reason, std::string error) {
  if (j->finished()) return;
  j->expected.reset();
  if (j->parked != 0) cache()->drop(std::exchange(j->parked, 0));   // it ends while it waits
  if (j->past) j->fin.session_lookup = {j->past->entries, j->past->drafted, j->past->accepted};
  j->fin.reason = reason;
  j->fin.error = std::move(error);
  if (j->slot >= 0) {
    const uint32_t slot = uint32_t(j->slot), most = copy(slot).max_len();
    if (reason == Finish::Length && j->asked + j->fin.completion_tokens >= most)   // by its length, not its max_tokens
      std::print(stderr, "scheduler: a request reached the longest a request may grow ({:d} positions): finished "
                         "with length\n", most);
    if (chats) {
      // the place's last state goes to the host store now, before the place can be granted again
      try {
        if (reason == Finish::Error || j->req.reads || j->from_disk) cache()->fail(slot);
        else cache()->end(slot);
        if (j->from_disk) {   // nothing of it is on the card: its pages go back
          copy(slot).reset(local(slot));
          empty[slot] = true;
        }
      } catch (const std::exception& e) {
        std::print(stderr, "scheduler: request-end snapshot on slot {:d} failed: {}\n", slot, e.what());
        cache()->fail(slot);
      }
    }
    if (media[slot]) {   // the request's images go with it: the next request on the place sets its own
      try {
        copy(slot).set_media(local(slot), nullptr);
      } catch (const std::exception& e) {
        std::print(stderr, "scheduler: slot {:d}'s images could not be dropped at the request's end: {}\n", slot,
                   e.what());
      }
      media[slot] = false;
    }
    slots[slot] = nullptr;
    ++changes;
    ended[slot] = ++ends;
    {
      const std::lock_guard<std::mutex> lock(mu);
      --active;
    }
    try {
      give_back(lane_of(slot));
    } catch (const std::exception& e) {   // the request still gets its end
      std::print(stderr, "scheduler: slot {:d}'s pages did not go back to {}: {}\n", slot, copy(slot).lender(), e.what());
    }
  }
  j->req.session_store.reset();
  j->req.media.reset();
  j->finished(true);
  if (j->req.on_done) {
    try {
      j->req.on_done(j->fin);
    } catch (const std::exception& e) {
      std::print(stderr, "scheduler: a request's on_done threw: {}\n", e.what());
    } catch (...) {
      std::print(stderr, "scheduler: a request's on_done threw\n");
    }
  }
}

// A granted request leaves its place and waits again, in arrival order: its prompt is then its own and every id it kept,
// of which the prompt pass reads its own only (Req::pass_end).
void MQBScheduler::Impl::requeue(const ReqP& j) {
  const uint32_t s = uint32_t(j->slot);
  if (chats) cache()->fail(s);
  copy(s).reset(local(s));
  if (j->state == Req::State::Writing && !j->told) j->consumed(j->pending);
  if (!j->req.keys.empty()) j->req.keys.insert(j->req.keys.end(), j->kept.begin(), j->kept.end());
  j->req.prompt.insert(j->req.prompt.end(), j->kept.begin(), j->kept.end());
  j->kept.clear();
  slots[s] = nullptr;
  ++changes;
  ended[s] = ++ends;
  j->state = Req::State::Waiting;
  j->slot = -1;
  j->expected.reset();
  j->prefilled = 0;
  j->first = false;
  // one whose files were still read has begun nothing: it is granted as a new request is
  if (!std::exchange(j->from_disk, false)) j->resumed = true;
  const std::lock_guard<std::mutex> lock(mu);
  --active;
  auto& q = queues[lane_of(s)];
  q.insert(std::ranges::find_if(q, [&](const auto& w) { return w->order > j->order; }), j);
}

// A failed call took the request's state. Where the cards are well (one card's part came too late), it is computed again
// once: its prompt from the prefix cache or the prompt pass, the ids it has sent behind it, so its text goes on where it
// stood.
void MQBScheduler::Impl::lost(const ReqP& j, const std::string& error) {
  try {
    if (!common::card_faulted()) {
      if (std::exchange(j->again, true))
        return finish(j, Finish::Error, error + " - a second time; " + common::late_advice(error));
      const int slot = j->slot;
      requeue(j);
      std::print(stderr, "scheduler: slot {:d}'s request is computed again, its {:d} ids so far kept: {} - {}\n", slot,
                 j->req.prompt.size() - j->asked, error, common::late_advice(error));
      return;
    }
  } catch (const std::exception& e) {
    return finish(j, Finish::Error, error + " - and its slot did not start again: " + e.what());
  }
  finish(j, Finish::Error, error);
}

// Who leaves a full pool with no idle chat left, for the page the writing request on `slot` needs: the newest on the copy,
// whether it writes or still reads its prompt. Where that is the only one that writes, the newest prompt leaves in its
// place, though it came first: it gives way so once, or ever new answers would keep it from reading. With none of these the
// writer itself, while anybody else is on the copy: who came first ends and gives it pages. Null: it is alone there.
ReqP MQBScheduler::Impl::who_leaves(uint32_t slot) const {
  const ReqP& asks = slots[slot];
  ReqP newest, reader;
  uint32_t writing = 0, others = 0;
  for (const auto& j : slots) {
    if (!j || !together(uint32_t(j->slot), slot)) continue;
    others += j != asks;
    writing += j->writing();
    if (!newest || j->order > newest->order) newest = j;
    if (!j->writing() && !j->gave_way && (!reader || j->order > reader->order)) reader = j;
  }
  if (newest != asks || writing > 1) return newest;
  if (reader) return reader;
  return others != 0 ? asks : nullptr;
}

// One request leaves a full pool (who_leaves): its state and rows go into host memory as the card holds them
// (SlotCacheIface::park), its pages back, itself into the queue at the place its arrival gives it. Its grant puts them back:
// an answer's last ids go in and its text is the one it writes without a pause, a prompt is read on where it stood. Where the
// host memory has no room, a prompt is read on from its last snapshot, which the prefix cache holds until then; a request that
// writes has its prompt read as at its first grant, and every id it kept goes in behind it. False: nobody is left to leave.
bool MQBScheduler::Impl::pause(uint32_t slot) {
  const ReqP j = who_leaves(slot);
  if (!j) return false;
  const uint32_t s = uint32_t(j->slot), pages = pages_held(s);
  const bool reads = !j->writing();
  if (reads && j->order < slots[slot]->order) j->gave_way = true;
  // a prompt none of whose rows are in, or whose restore is on its way, has nothing the store does not hold
  const bool rows = chats && !j->req.reads && j->state != Req::State::Restoring && copy(s).pos(local(s)) != 0;
  if (rows) {
    try {
      j->parked_at = copy(s).pos(local(s));
      j->parked = cache()->park(s);
    } catch (const std::exception& e) {
      std::print(stderr, "scheduler: a paused request's session on slot {:d} was not saved: {}\n", s, e.what());
    }
  }
  const uint32_t in = reads ? j->prefilled : uint32_t(j->req.prompt.size() + j->kept.size());
  uint32_t held = 0;   // of a prompt without room there: the positions it does not read again
  if (chats && reads && !j->req.reads && j->parked == 0 && in != 0) {
    try {
      cache()->settle();   // its last snapshot may still be on its way
      held = give(s, UINT32_MAX).restorable;
    } catch (const std::exception& e) {
      std::print(stderr, "scheduler: the snapshot of slot {:d}'s prompt is not held: {}\n", s, e.what());
    }
  }
  requeue(j);
  std::print(stderr, "scheduler: kv pool full with no idle session - slot {:d}'s request ({}) paused: {:d} KV pages back to the "
                     "pool, {:d} positions {}; it waits in the queue by its arrival\n",
             s, reads ? "the newest that reads its prompt" : "the newest", pages, in,
             j->parked != 0 ? "in host memory until it resumes"
             : held != 0    ? std::format("read again when it resumes, but for the first {:d}, which the prefix cache holds", held)
             : reads        ? "read again when it resumes"
                            : "computed again when it resumes, its answer behind its prompt (--prefix-cache-gb "
                              "holds no room for them)");
  return true;
}

// A tick threw outside every request's own calls: the requests it was about to start end with the error - or, with none,
// every running one whose copy is idle (a busy one's at a later tick), or the first waiting one. False: none ended.
bool MQBScheduler::Impl::fail_held(const std::string& error) {
  std::vector<ReqP> which;
  for (const auto& j : std::exchange(granting, {}))
    if (!j->finished()) which.push_back(j);
  bool running = false;
  if (which.empty())
    for (uint32_t s = 0; s < n_slots; ++s) {
      if (!slots[s]) continue;
      running = true;
      if (!busy(lane_of(s))) which.push_back(slots[s]);
    }
  if (which.empty() && !running) {
    const std::lock_guard<std::mutex> lock(mu);
    each_queue([&](auto& q) {
      if (!which.empty() || q.empty()) return;
      which.push_back(q.front());
      q.pop_front();
    });
  }
  for (const auto& j : which) finish(j, Finish::Error, error);
  return !which.empty();
}

// ---- pages --------------------------------------------------------------------------------------------------------

// What a request reserves at its grant on `slot`: its prompt, one page of output and a step's rows, within that copy's
// cap. Never all of max_tokens: agent clients ask for the whole context, and the pool would serve one at a time.
uint32_t MQBScheduler::Impl::reserve_upto(const Req& j, uint32_t slot) const {
  serve::ServedCopy& c = copy(slot);
  if (j.req.reads) return c.pages().ceiling != 0 ? uint32_t(j.req.prompt.size()) : 0;   // a copy without pages gives none
  return uint32_t(std::min<uint64_t>(uint64_t(j.req.prompt.size()) + c.block() + c.step_rows(), c.max_len()));
}

// The ids of the request's prompt the place's chat holds. Only a match that goes on with that chat counts: all of it, or
// all but its last answer (SlotCacheIface::turn_from). A shorter one (a shared system prompt) would drop the chat from
// the card for nothing, while a place holding no pages is free and maps the shared ones.
uint32_t MQBScheduler::Impl::session_match(const Req& j, uint32_t slot) {
  if (!chats || j.req.reads) return 0;
  const uint32_t m = match(j, slot);
  return m >= cache()->turn_from(slot) ? m : 0;
}

// The idle place of `keep`'s copy whose chat ended longest ago, holding pages, other than `keep` and `spare`; -1: none.
int MQBScheduler::Impl::oldest_idle(uint32_t keep, int spare) const {
  int best = -1;
  for (uint32_t s = 0; s < n_slots; ++s) {
    if (s == keep || int(s) == spare || slots[s] || !together(s, keep) || pages_held(s) == 0) continue;
    if (best < 0 || ended[s] < ended[uint32_t(best)]) best = int(s);
  }
  return best;
}

mnemosyne::GivenAway MQBScheduler::Impl::give(uint32_t slot, uint32_t upto, bool grant, bool rows_stay) {
  ++changes;
  const std::unique_lock lock(chats_mu);
  return mnemosyne::give_away(places, chats, slot, upto, grant, rows_stay);
}

// An idle chat leaves the card: its pages go back to the pool. Its blocks and its request-end snapshot are in the host
// store (stored when its request ended), so its next turn is a prefix cache hit. `upto`: the ids of it the new request
// continues.
void MQBScheduler::Impl::evict(uint32_t slot, uint32_t upto) {
  const uint32_t pages = pages_held(slot), ids = held(slot);
  left_line(slot, upto, ids, pages, give(slot, upto).restorable);
  empty[slot] = true;
}

void MQBScheduler::Impl::left_line(uint32_t slot, uint32_t upto, uint32_t ids, uint32_t pages, uint32_t held) const {
  if (upto < ids)
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card for a new request that continues {:d} of its "
                       "{:d} positions ({:d} KV pages back to the pool; the rest is not held in the prefix cache)\n",
               slot, upto, ids, pages);
  else if (held != 0)
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card for a new request ({:d} KV pages back to the "
                       "pool; its next turn restores {:d} positions from the prefix cache)\n", slot, pages, held);
  else
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card for a new request ({:d} KV pages back to the "
                       "pool; the prefix cache holds no snapshot of it, so its next turn prefills again)\n", slot, pages);
}

// `j` may wait for the copies that read the place's chat (SlotCacheIface::vacating says they still run): for kPlaceWaitS
// in one unbroken wait for that place.
bool MQBScheduler::Impl::put_off(const Req& j, uint32_t slot, uint32_t upto) {
  if (j.put_off >= 0 && j.put_off_at == int(slot) && now() - j.put_off >= kPlaceWaitS) return false;
  if (!cache()->vacating(slot, upto)) return false;
  vacating = int(slot);
  return true;
}

// Frees pages until `slot` can take its pages up to `upto` (its own pages count, and `shared`: the pages its start maps
// from the chat in place `donor`): idle chats leave least recently used first, and the pool borrows what they do not
// cover. The donor, where it is idle, leaves only after every other idle chat: its pages are the ones the request maps.
// False - and no chat evicted - when even every idle chat's pages and the pool at its ceiling would not cover it; false
// too, for a request that `waits`, at the first idle chat whose copies to the store still run, those before it evicted.
bool MQBScheduler::Impl::make_room(uint32_t slot, uint32_t upto, uint32_t extra, uint32_t shared, int donor,
                                   const Req* waits) {
  serve::ServedCopy& c = copy(slot);
  const uint32_t blk = c.block(), want = uint32_t((uint64_t(upto) + blk - 1) / blk) + extra, own = pages_held(slot);
  if (want <= own) return true;
  // `shared` of its pages are another chat's, mapped: no free page but the one its first write there copies into
  const uint32_t need = shared > own ? want - std::min(want, shared) + 1 : want - own;
  uint32_t idle = 0;
  for (uint32_t s = 0; s < n_slots; ++s)
    if (s != slot && !slots[s] && together(s, slot)) idle += pages_held(s);
  const serve::ServedCopy::Pages p = c.pages();
  if (p.free + idle + (p.ceiling - std::min(p.ceiling, p.now)) < need) return false;
  while (c.pages().free + idle < need)
    if (!borrow(slot)) return false;
  // A shared page an idle chat gives back stays with its other holder, so the count above may promise more.
  while (c.pages().free < need) {
    int s = oldest_idle(slot, donor);
    if (s < 0) s = oldest_idle(slot);
    if (s < 0) return false;
    if (waits && put_off(*waits, uint32_t(s), 0)) return false;
    evict(uint32_t(s));
  }
  return true;
}

bool MQBScheduler::Impl::borrow(uint32_t slot) {
  serve::ServedCopy& c = copy(slot);
  const double t0 = now();
  if (!c.borrow_pages()) return false;
  ++changes;
  const serve::ServedCopy::Pages p = c.pages();
  std::print(stderr, "scheduler: kv pool full with no idle session - it grew into {} in {:.1f} ms: {:d} pages, {:d} "
                     "of them borrowed, up to {:d}\n", c.lender(), (now() - t0) * 1e3, p.now, p.borrowed, p.ceiling);
  return true;
}

// A request on the copy ended: the pages borrowed go back while no request waits, the last ones first - an idle chat
// holding one of them leaves the card for it (its next turn restores from the prefix cache); a running request holding
// one keeps them all.
void MQBScheduler::Impl::give_back(uint32_t lane) {
  serve::ServedCopy& c = *lanes[lane]->copy;
  if (c.pages().borrowed == 0) return;
  {
    const std::lock_guard<std::mutex> lock(mu);
    if (queued() != 0) return;   // the pages go to the next request
  }
  while (c.pages().borrowed != 0) {
    const double t0 = now();
    if (c.give_back_pages()) {
      const serve::ServedCopy::Pages p = c.pages();
      std::print(stderr, "scheduler: a segment went back to {} in {:.1f} ms: {:d} KV pages, {:d} of them borrowed\n",
                 c.lender(), (now() - t0) * 1e3, p.now, p.borrowed);
      continue;
    }
    int idle = -1;
    for (uint32_t s = lanes[lane]->first; s < lanes[lane]->first + lanes[lane]->places; ++s) {
      if (c.pages_in_last(local(s)) == 0) continue;
      if (slots[s]) return;   // a running request holds a page of it
      idle = int(s);
    }
    if (idle < 0 || !chats) return;   // without a store the chat stays: its next turn needs its pages
    const uint32_t s = uint32_t(idle), pages = pages_held(s), restores = give(s, UINT32_MAX).restorable;
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card so a segment can go back to {} ({:d} KV "
                       "pages; its next turn {})\n", s, c.lender(), pages,
               restores != 0 ? std::format("restores {:d} positions from the prefix cache", restores) : "prefills again");
  }
}

// A running request's pages up to `upto` before a step writes there; idle chats leave the card for it. With none left and
// `end` (the step's own row, not its drafts) the pool borrows, then a request pauses (who_leaves). Only one that is alone
// with every page there is ends, with an error: its length is not reached. False when it does not get them.
bool MQBScheduler::Impl::grow(const ReqP& j, uint32_t upto, bool end) {
  if (!j->writing() || j->slot < 0) return false;
  const uint32_t slot = uint32_t(j->slot);
  upto = std::min(upto, copy(slot).max_len());
  while (!take_pages(slot, upto)) {
    const int idle = oldest_idle(slot);
    if (idle >= 0) {
      evict(uint32_t(idle));
      continue;
    }
    if (!end) return false;       // drafts past the free pages: fewer of them, nothing borrowed for them
    if (borrow(slot)) continue;   // before anyone pauses
    if (pause(slot)) {            // a request left the card - this one, or another for it
      if (j->slot < 0 || j->finished()) return false;
      continue;
    }
    const serve::ServedCopy::Pages p = copy(slot).pages();
    const std::string why = std::format("kv pool full: its {:d} pages{} hold no further position of this request, which is alone "
                                        "on them; --kv-cache int8 or a shorter --max-len", p.now,
                                        p.borrowed != 0 ? std::format(" ({} at its floor)", copy(slot).lender()) : "");
    std::print(stderr, "{}\n", why);
    j->fin.fault = Finish::Pool;
    finish(j, Finish::Error, why);
    return false;
  }
  return true;
}

}  // namespace mqb::scheduler
