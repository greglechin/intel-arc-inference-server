// The flow of media input in this process (mqb/media_tower/engine.h).
#include "mqb/media_tower/engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <print>
#include <utility>

#include "common/card_fault.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "server/sha256.h"

namespace mqb::media_tower {
namespace {

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }

constexpr std::chrono::milliseconds kAsk{200};   // how often a request that waits is asked whether it is gone

// What a file's rows are kept by: its bytes, what is said of them, and the bounds.
Digest key_of(const File& file, const Bounds& bounds) {
  const std::span<const uint8_t> samples{reinterpret_cast<const uint8_t*>(file.samples.data()), file.samples.size_bytes()};
  std::vector<uint8_t> all;
  const auto put = [&](const void* p, size_t n) {
    all.insert(all.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
  };
  for (const std::span<const uint8_t> part : {file.bytes, samples}) {
    const Digest d = server::sha256(part.data(), part.size());
    put(d.data(), d.size());
  }
  const uint64_t words[] = {uint64_t(file.kind), file.rate, file.channels, bounds.least, bounds.most};
  put(words, sizeof words);
  put(file.format.data(), file.format.size());
  return server::sha256(all.data(), all.size());
}

// Rows with their share of the live bytes: the count falls when their last holder lets them go, wherever that is.
struct Charged {
  Charged(std::shared_ptr<std::atomic<uint64_t>> of, uint64_t n) : live(std::move(of)), bytes(n) { *live += bytes; }
  ~Charged() { *live -= bytes; }
  Charged(const Charged&) = delete("the count is given back once");
  std::shared_ptr<std::atomic<uint64_t>> live;
  uint64_t bytes;
  std::vector<uint16_t> values;
};

// A file on its way through the tower. Shared: a run that passed its bound still reads and writes it.
struct Job {
  Input input;
  std::shared_ptr<std::vector<uint16_t>> out;
  bool taken = false, done = false;
  std::exception_ptr failed;
  double tower_s = 0;
};

// The one encode of a file that several requests wait for.
struct Flight {
  bool done = false;
  Rows rows;                   // none: the request that encoded it is gone, or `failed`
  std::exception_ptr failed;
};

}  // namespace

uint32_t tower_card(const Units& units, std::span<const size_t> free) {
  const Tower::Memory m = units.memory();
  const size_t bytes = m.weights + m.scratch;
  const auto most = std::ranges::max_element(free);
  if (most == free.end() || *most < bytes)
    throw std::runtime_error(std::format("the {} does not fit: it takes {:.2f} GB, and beside the model the cards have {:.2f} "
                                         "GB at most - a smaller largest file or a smaller --max-len takes less",
                                         units.info().name, bytes / 1e9, (most == free.end() ? 0 : *most) / 1e9));
  return uint32_t(most - free.begin());
}

// The host memory of the files being prepared, first come, first served.
struct Engine::Room {
  explicit Room(uint64_t most_) : most(most_) {}
  std::mutex mu;
  std::condition_variable cv;
  const uint64_t most;
  uint64_t held = 0;
  std::deque<uint64_t> queue;   // the files waiting for room, in the order they came
  uint64_t next = 0;

  class Part {
   public:
    // Waits for its turn, then for `bytes` beside what is held; a file larger than the whole room goes alone.
    Part(Room& room, uint64_t bytes, const std::function<bool()>& gone) : room_(room), bytes_(bytes) {
      std::unique_lock lock(room_.mu);
      const uint64_t ticket = room_.next++;
      room_.queue.push_back(ticket);
      while (room_.queue.front() != ticket || (room_.held != 0 && room_.held + bytes > room_.most)) {
        if (gone()) {
          room_.queue.erase(std::ranges::find(room_.queue, ticket));
          room_.cv.notify_all();
          throw Cancelled("the request was cancelled while its file waited to be decoded");
        }
        room_.cv.wait_for(lock, kAsk);
      }
      room_.queue.pop_front();
      room_.held += bytes;
      room_.cv.notify_all();   // the next one may fit beside it
    }
    ~Part() { keep(0); }
    Part(const Part&) = delete("it gives its bytes back once");
    // From here on it holds `bytes`, fewer than before.
    void keep(uint64_t bytes) {
      const std::lock_guard lock(room_.mu);
      room_.held -= bytes_ - std::min(bytes_, bytes);
      bytes_ = std::min(bytes_, bytes);
      room_.cv.notify_all();
    }

   private:
    Room& room_;
    uint64_t bytes_;
  };
};

struct Engine::Side {
  Side(const Seat& seat, const Budget& budget)
      : units(*seat.units), info(seat.units->info()), bound(uint64_t(budget.run_ms) * 1'000'000),
        kept_most(uint64_t(budget.kept_files) * file_bytes(info.usual_rows)),
        live_most(uint64_t(budget.live_files) * file_bytes(info.usual_rows)), elsewhere(seat.elsewhere) {
    if (elsewhere) return;
    tower = units.tower(*seat.card);
    list.emplace(l0::CmdList::immediate_async(*seat.card));
  }
  ~Side() {
    // the driver would wait for a run that never ends without a bound
    if (!stuck.empty() && !list->host_synchronize(bound)) l0::end_process("a tower's run", ZE_RESULT_NOT_READY);
  }

  uint64_t file_bytes(uint64_t rows) const { return rows * info.width * sizeof(uint16_t); }

  // The rows kept for `key`, used now. `mu` is held.
  const Rows* find(const Digest& key) {
    const auto it = std::ranges::find(kept, key, &std::pair<Digest, Rows>::first);
    if (it == kept.end()) return nullptr;
    kept.splice(kept.begin(), kept, it);
    return &it->second;
  }
  void keep(const Digest& key, const Rows& rows) {   // `mu` is held
    kept.emplace_front(key, rows);
    kept_bytes += file_bytes(rows.grid.rows());
    while (kept_bytes > kept_most && kept.size() > 1) kept.pop_back(), recount();
  }
  void recount() {
    kept_bytes = 0;
    for (const auto& [_, r] : kept) kept_bytes += file_bytes(r.grid.rows());
  }

  // Memory for a file's rows. Past the live bytes the kept rows nobody else holds go, the least recently used first.
  std::shared_ptr<std::vector<uint16_t>> memory(uint32_t rows) {
    const uint64_t bytes = file_bytes(rows);
    std::shared_ptr<Charged> charged;
    {
      const std::lock_guard lock(mu);
      for (auto it = kept.end(); *live + bytes > live_most && it != kept.begin();)
        if (--it; it->second.bf16.use_count() == 1) it = kept.erase(it);
      recount();
      if (*live + bytes > live_most) throw std::bad_alloc();
      charged = std::make_shared<Charged>(live, bytes);
    }
    charged->values.resize(bytes / sizeof(uint16_t));
    std::vector<uint16_t>* const values = &charged->values;
    return {std::move(charged), values};
  }

  // The job through the tower: the request whose file waits longest runs it, with the files behind it the run has room
  // for, and wakes their requests.
  void run(const std::shared_ptr<Job>& job, const std::function<bool()>& gone) {
    std::unique_lock lock(mu);
    waiting.push_back(job);
    while (!job->done) {
      if (!job->taken && gone()) {
        std::erase(waiting, job);
        cv.notify_all();
        throw Cancelled("the request was cancelled before its file's tower run");
      }
      if (!job->taken && !running && waiting.front() == job) lead(lock);
      else cv.wait_for(lock, kAsk);
    }
    if (job->failed) std::rethrow_exception(job->failed);
  }
  void lead(std::unique_lock<std::mutex>& lock) {
    const std::vector<std::shared_ptr<Job>> jobs(
        waiting.begin(), waiting.begin() + std::ptrdiff_t(std::min<size_t>(waiting.size(), std::max(1u, info.run_files))));
    waiting.erase(waiting.begin(), waiting.begin() + std::ptrdiff_t(jobs.size()));
    for (const auto& j : jobs) j->taken = true;
    running = true;
    lock.unlock();
    const auto t0 = Clock::now();
    std::exception_ptr failed;
    try {
      launch(jobs);
    } catch (const common::CardFault&) {
      failed = std::current_exception();
    } catch (const std::exception& e) {
      failed = std::make_exception_ptr(Failed(std::format("the {} failed: {}", info.name, e.what())));
    }
    const double s = seconds(t0);
    lock.lock();
    running = false;
    ++counts.runs;
    counts.tower_s += s;
    for (const auto& j : jobs) j->done = true, j->failed = failed, j->tower_s = s;
    cv.notify_all();
  }
  // One submission. Only the thread that set `running` is here.
  void launch(const std::vector<std::shared_ptr<Job>>& jobs) {
    // a run that passed its bound may have ended since: until then the card uses its files and the tower's scratch
    if (!stuck.empty() && !list->host_synchronize(bound)) throw std::runtime_error("an earlier run of it has not ended");
    stuck = jobs;
    std::vector<const Input*> inputs;
    std::vector<uint16_t*> out;
    for (const auto& j : jobs) inputs.push_back(&j->input), out.push_back(j->out->data());
    try {
      tower->record(inputs, out, *list);
    } catch (...) {
      if (list->host_synchronize(bound)) stuck.clear();   // what it had recorded before it failed
      throw;
    }
    if (!list->host_synchronize(bound)) throw std::runtime_error(std::format("a run has not ended in {} ms", bound / 1'000'000));
    stuck.clear();
  }

  const Units& units;
  const Info info;
  const uint64_t bound;   // ns
  const uint64_t kept_most, live_most;
  Elsewhere* const elsewhere;   // or the tower here:
  std::unique_ptr<Tower> tower;
  std::optional<l0::CmdList> list;
  std::vector<std::shared_ptr<Job>> stuck;   // the run the list may still hold
  std::shared_ptr<std::atomic<uint64_t>> live = std::make_shared<std::atomic<uint64_t>>(0);

  mutable std::mutex mu;   // of everything below
  std::condition_variable cv;
  std::list<std::pair<Digest, Rows>> kept;   // most recently used first
  uint64_t kept_bytes = 0;
  std::map<Digest, std::shared_ptr<Flight>> flights;
  std::deque<std::shared_ptr<Job>> waiting;   // in the order they came
  bool running = false;
  Counts counts;
};

Engine::Engine(std::span<const Seat> seats, const Budget& budget) : room_(std::make_unique<Room>(budget.preparing)) {
  for (const Seat& seat : seats) {
    const Info& i = seat.units->info();
    if (i.width == 0 || i.most_rows == 0 || i.usual_rows == 0 || i.layout.pad == 0 || side(i.kind))
      throw std::logic_error(std::format("media: the {} does not say what its files are, or is the kind's second", i.name));
    const auto t0 = Clock::now();
    sides_.push_back(std::make_unique<Side>(seat, budget));
    if (seat.elsewhere) {
      std::print(stderr, "media: the {} in a process of its own, up to {:d} tokens a file\n", i.name, i.most_rows);
      continue;
    }
    const Tower::Memory m = sides_.back()->tower->memory();
    std::print(stderr, "media: the {} on card {:d} ({:.2f} GB) in {:.0f} ms, up to {:d} tokens a file\n", i.name, seat.number,
               double(m.weights + m.scratch) / 1e9, 1e3 * seconds(t0), i.most_rows);
  }
}
Engine::~Engine() = default;

Engine::Side* Engine::side(Kind kind) const {
  const auto it = std::ranges::find_if(sides_, [&](const auto& s) { return s->info.kind == kind; });
  return it == sides_.end() ? nullptr : it->get();
}
Engine::Side& Engine::of(Kind kind) const {
  if (Side* const s = side(kind)) return *s;
  throw std::invalid_argument(std::format("this model takes no {} files", word(kind)));
}

const Info* Engine::info(Kind kind) const {
  const Side* const s = side(kind);
  return s ? &s->info : nullptr;
}
Tower::Memory Engine::memory(Kind kind) const {
  const Side& s = of(kind);
  return s.tower ? s.tower->memory() : Tower::Memory{};
}
Engine::Counts Engine::counts(Kind kind) const {
  Side& s = of(kind);
  Counts now;
  {
    const std::lock_guard lock(s.mu);
    now = s.counts;
    now.waiting = uint32_t(s.waiting.size());
  }
  const std::lock_guard lock(room_->mu);
  now.unprepared = uint32_t(room_->queue.size());
  return now;
}

Probed Engine::probe(const File& file) {
  Side& s = of(file.kind);
  const Digest key = key_of(file, s.info.bounds);
  {
    const std::lock_guard lock(s.mu);
    if (const Rows* const rows = s.find(key)) return {.kind = file.kind, .key = key, .grid = rows->grid};
  }
  Probed p = s.units.probe(file);
  p.kind = file.kind;
  p.key = key;
  return p;
}

std::optional<Rows> Engine::kept(Kind kind, const Digest& key) {
  Side& s = of(kind);
  const std::lock_guard lock(s.mu);
  const Rows* const rows = s.find(key);
  if (!rows) return std::nullopt;
  ++s.counts.kept;
  return *rows;
}

Rows Engine::encode(const File& file, const Probed& probed, const std::function<bool()>& gone) {
  Side& s = of(file.kind);
  const auto flight = std::make_shared<Flight>();
  {
    std::unique_lock lock(s.mu);
    for (;;) {
      if (const Rows* const rows = s.find(probed.key)) return ++s.counts.kept, *rows;
      const auto [it, mine] = s.flights.try_emplace(probed.key, flight);
      if (mine) break;
      const std::shared_ptr<Flight> other = it->second;   // another request encodes the same file
      while (!other->done) {
        if (gone()) throw Cancelled("the request was cancelled while its file was encoded");
        s.cv.wait_for(lock, kAsk);
      }
      if (other->failed) std::rethrow_exception(other->failed);
      if (other->rows.bf16) return ++s.counts.kept, other->rows;
    }
  }
  const auto land = [&] {   // `mu` is held
    flight->done = true;
    s.flights.erase(probed.key);
    s.cv.notify_all();
  };
  try {
    Rows rows = fresh(s, file, probed, gone);
    const std::lock_guard lock(s.mu);
    flight->rows = rows;
    flight->rows.prepare_s = flight->rows.tower_s = 0;   // the other requests' share of them
    s.keep(probed.key, flight->rows);
    ++s.counts.files;
    s.counts.prepare_s += rows.prepare_s;
    land();
    return rows;
  } catch (const Cancelled&) {
    const std::lock_guard lock(s.mu);
    land();
    throw;
  } catch (...) {
    const std::lock_guard lock(s.mu);
    flight->failed = std::current_exception();
    land();
    throw;
  }
}

// A file nobody has rows of.
Rows Engine::fresh(Side& s, const File& file, const Probed& probed, const std::function<bool()>& gone) {
  if (s.elsewhere) {
    const auto out = s.memory(probed.grid.rows());
    try {
      const Elsewhere::Made made = s.elsewhere->encode(file, probed, *out);
      return {.kind = file.kind, .grid = probed.grid, .digest = made.digest, .bf16 = out, .prepare_s = made.prepare_s,
              .tower_s = made.tower_s};
    } catch (const std::invalid_argument&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& e) {
      throw Failed(std::format("the {} failed: {}", s.info.name, e.what()));
    }
  }
  Room::Part room(*room_, probed.host_bytes != 0 ? probed.host_bytes : s.units.probe(file).host_bytes, gone);   // 0: kept then, not now
  const auto job = std::make_shared<Job>();
  const auto t0 = Clock::now();
  job->input = s.units.prepare(file);
  const double prepare_s = seconds(t0);
  const Input& in = job->input;
  room.keep(in.values.size() * sizeof(uint16_t));
  if (in.out.rows() != probed.grid.rows() || in.out.rows() > s.info.most_rows ||
      in.values.size() != size_t(in.grid.rows()) * in.dim)
    throw std::logic_error(std::format("media: the {} prepared {} rows of a file whose header gave {}", s.info.name,
                                       in.out.rows(), probed.grid.rows()));
  job->out = s.memory(in.out.rows());
  s.run(job, gone);
  std::print(stderr, "media: the {} encoded {:d} tokens in {:.1f} ms\n", s.info.name, in.out.rows(), 1e3 * job->tower_s);
  return {.kind = file.kind, .grid = in.out, .digest = in.digest, .bf16 = job->out, .prepare_s = prepare_s, .tower_s = job->tower_s};
}

Layouts Encoder::layouts() const {
  Layouts all{};
  for (const Kind kind : {Kind::Image, Kind::Audio})
    if (const Info* const i = info(kind)) all[size_t(kind)] = i->layout;
  return all;
}

}  // namespace mqb::media_tower
