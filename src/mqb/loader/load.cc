#include "mqb/loader/load.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <print>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "common/copy_chunks.h"
#include "common/host_memory.h"
#include "common/word_sum.h"
#include "l0/cmdlist.h"
#include "l0/written_once.h"
#include "mqb/loader/cache.h"
#include "mqb/loader/encodings/gptq.h"
#include "mqb/loader/uploader.h"

namespace mqb::loader {
namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
constexpr size_t kLine = 64;                       // planes in a pinned buffer start on a cache line
constexpr size_t kChunk = size_t(64) << 20;        // what a reader brings at a time
constexpr size_t kGap = size_t(1) << 20;           // unread bytes between two tensors that are read along
constexpr unsigned kReaders = 4, kScanReaders = 16, kCacheReaders = 8;
constexpr double kEvery = 5;                       // seconds between two progress lines
size_t lined(size_t n) { return (n + kLine - 1) / kLine * kLine; }

// A stretch of a file, read into the mapping once and given back when the last task that reads it is done.
struct Chunk {
  FileRange range;
  uint32_t users = 0;
  std::vector<uint32_t> waits{};   // tasks that stand until it is there
  size_t bytes() const { return size_t(range.end - range.begin); }
};
// A stripe of one buffer: units [a, b) of its one item, or the items at [a, b) of a list of them.
struct Task {
  uint32_t card = 0;
  Fill* fill = nullptr;
  bool aside = false;            // the items in host memory
  uint32_t a = 0, b = 0;
  uint32_t pending = 0;          // chunks and buffers it waits for
  std::vector<uint32_t> chunks{};
};

class Process {
 public:
  Process(std::span<Table* const> cards, std::span<l0::Context* const> ctx, const Options& options)
      : cards_(cards), ctx_(ctx), options_(options), files_(cards[0]->checkpoint().files()), dir_(cards[0]->checkpoint().dir()),
        cache_(options.cache, cards) {}

  Loaded run() {
    const Clock::time_point t0 = Clock::now();
    if (!cache_.hit()) scan();
    checks_ = since(t0);
    for (uint32_t r = 0; r < cards_.size(); ++r) allocate(*cards_[r], *ctx_[r]);
    plan();
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency()), own = 4 + unsigned(cards_.size());
    packers_ = std::clamp(cores > own ? cores - own : 1u, 1u, 16u);
    if (cache_.hit()) packers_ = std::min(packers_, kCacheReaders);
    for (l0::Context* c : ctx_) up_.push_back(std::make_unique<Uploader>(*c, Uploader::kBuffer, packers_ + 2));
    const Clock::time_point t1 = Clock::now();
    {
      std::vector<std::jthread> pool;   // joined before anything they use goes
      for (unsigned i = 0; i < std::min<size_t>(kReaders, order_.size()); ++i) pool.emplace_back([this] { guarded([this] { read(); }); });
      for (unsigned i = 0; i < packers_; ++i) pool.emplace_back([this] { guarded([this] { pack(); }); });
      watch(t1);
    }
    if (error_) std::rethrow_exception(error_);
    for (const auto& u : up_) u->finish();
    fill_ = since(t1);
    cache_.finish();
    if (!cache_.hit()) files_.drop_cache();
    Loaded out{since(t0), {}};
    out.lines = report(out.seconds);
    std::print("{}", out.lines);
    if (const char* e = std::getenv("B70_LOAD_HASH"); e && std::string_view(e) == "1") sums();
    std::fflush(stdout);
    if (l0::written_once::on()) landed();
    return out;
  }

 private:
  // ---- before the threads --------------------------------------------------------------------------------------------

  // Every scale, zero point and group index of GPTQ words, brought in many reads at a time.
  void scan() {
    bool any = false;
    for (const Table* t : cards_)
      for (const Fill& f : t->fills()) any = any || (f.packer && f.way.in == Encoding::Gptq);
    if (!any) return;
    std::vector<const TensorInfo*> of;
    for (const auto& [name, t] : files_.tensors())
      if (name.ends_with(".scales") || name.ends_with(".qzeros") || name.ends_with(".g_idx")) of.push_back(&t);
    files_.read_ahead(files_.ranges(of), kScanReaders);
    assert_quant_invariants(files_);
  }

  // The stripes of every buffer, and the stretches of the files they wait for, in the files' order.
  void plan() {
    std::map<const TensorInfo*, std::pair<uint32_t, uint32_t>> lies;   // tensor -> its chunks
    if (!cache_.hit()) lies = chunks();
    const auto add = [&](Task t) {
      if (!cache_.hit()) {
        const auto takes = [&](const TensorInfo* x) {
          for (uint32_t c = lies.at(x).first; c < lies.at(x).second; ++c) t.chunks.push_back(c);
        };
        const Fill& f = *t.fill;
        for (const TensorInfo* x : f.reads) takes(x);
        const std::vector<uint32_t>& list = t.aside ? f.off_card : f.on_card;
        if (f.packer)
          for (uint32_t i = f.items == 1 ? 0 : t.a; i < (f.items == 1 ? 1 : t.b); ++i)
            for (const Fill::Part& p : f.of_item(list[i]))
              for (const TensorInfo* x : p.tensor)
                if (x) takes(x);
        std::ranges::sort(t.chunks);
        t.chunks.erase(std::ranges::unique(t.chunks).begin(), t.chunks.end());
      }
      tasks_.push_back(std::move(t));
    };
    for (uint32_t r = 0; r < cards_.size(); ++r)
      for (Fill& f : cards_[r]->fills()) {
        for (const bool aside : {false, true}) {
          const std::vector<uint32_t>& list = aside ? f.off_card : f.on_card;
          if (list.empty() || (aside ? f.aside : f.slot)->filled) continue;
          const uint32_t n = f.items == 1 ? units(f) : uint32_t(list.size());
          const uint32_t each = whole(f) ? n : uint32_t((Uploader::kBuffer - 3 * kLine) * n_of(f) / f.plane_bytes());
          for (uint32_t a = 0; a < n; a += each) add({.card = r, .fill = &f, .aside = aside, .a = a, .b = std::min(n, a + each)});
        }
      }
    std::ranges::stable_sort(tasks_, {}, [](const Task& t) { return t.chunks.empty() ? 0u : t.chunks[0]; });
    std::vector<bool> seen(chunks_.size());
    for (uint32_t i = 0; i < tasks_.size(); ++i) {
      Task& t = tasks_[i];
      ++left_[t.fill];
      t.pending = uint32_t(t.chunks.size());
      for (const uint32_t c : t.chunks) {
        ++chunks_[c].users;
        chunks_[c].waits.push_back(i);
        if (!seen[c]) seen[c] = true, order_.push_back(c);
      }
      if (t.fill->of && !cache_.hit()) ++t.pending, of_[t.fill->of].push_back(i);
      if (t.pending == 0) ready_.push_back(i);
    }
    for (const uint32_t c : order_) total_ += chunks_[c].bytes();
    if (cache_.hit()) total_ = cache_.bytes();
    const common::HostMemory memory = common::host_memory();
    bound_ = std::max(memory.known ? std::min(options_.host_bytes, size_t(memory.available / 4)) : options_.host_bytes, 2 * kChunk);
  }

  std::map<const TensorInfo*, std::pair<uint32_t, uint32_t>> chunks() {
    std::vector<const TensorInfo*> all;
    for (const Table* t : cards_)
      for (const Fill& f : t->fills()) {
        all.insert(all.end(), f.reads.begin(), f.reads.end());
        for (const Fill::Part& p : f.parts)
          for (const TensorInfo* x : p.tensor)
            if (x) all.push_back(x);
      }
    std::ranges::sort(all, {}, [](const TensorInfo* t) { return std::tuple(t->file, t->begin, t); });
    all.erase(std::ranges::unique(all).begin(), all.end());
    std::map<const TensorInfo*, std::pair<uint32_t, uint32_t>> lies;
    for (const TensorInfo* t : all) {
      tensors_ += 1;
      uint64_t at = files_.file_offset(*t);
      const uint64_t end = at + files_.bytes(*t);
      if (!chunks_.empty()) {   // along with the one before it, where the two lie close
        FileRange& last = chunks_.back().range;
        if (last.file == t->file && at <= last.end + kGap && std::max(end, last.end) - last.begin <= kChunk) {
          last.end = std::max(last.end, end);
          lies[t] = {uint32_t(chunks_.size() - 1), uint32_t(chunks_.size())};
          continue;
        }
      }
      const uint32_t first = uint32_t(chunks_.size());
      do {   // a long one in several, cut at whole pages
        const uint64_t to = std::min(end, (at + kChunk) / 4096 * 4096);
        chunks_.push_back({.range = {t->file, at, to}});
        at = to;
      } while (at < end);
      lies[t] = {first, uint32_t(chunks_.size())};
    }
    return lies;
  }

  static uint32_t units(const Fill& f) {
    if (f.made) return 1;
    return f.of ? f.N() / 16 : f.packer->units(f.K, f.N());
  }
  static size_t n_of(const Fill& f) { return f.items == 1 ? units(f) : 1; }   // what plane_bytes() are cut into
  // Packed at once into the host's memory, then sent: what is computed, what another buffer is made of, and a form whose
  // one unit is larger than a pinned buffer.
  bool whole(const Fill& f) const {
    if (f.made) return true;
    if (f.kept && !cache_.hit()) return true;
    return f.items == 1 && f.plane_bytes() / units(f) + 3 * kLine > Uploader::kBuffer;
  }

  // ---- the threads -------------------------------------------------------------------------------------------------------

  template <class F>
  void guarded(F&& f) {
    try {
      f();
    } catch (...) {
      const std::lock_guard lock(mu_);
      if (!error_) error_ = std::current_exception();
      cv_.notify_all();
    }
  }

  void read() {
    std::unique_lock lock(mu_);
    while (next_ < order_.size() && !error_) {
      Chunk& c = chunks_[order_[next_++]];
      // room, or nothing on its way that would make some
      cv_.wait(lock, [&] {
        return error_ || held_ + c.bytes() <= bound_ || (ready_.empty() && running_ == 0 && reading_ == 0);
      });
      if (error_) return;
      held_ += c.bytes();
      ++reading_;
      lock.unlock();
      const Clock::time_point t0 = Clock::now();
      files_.read_mapped({c.range}, 1);
      const double s = since(t0);
      lock.lock();
      --reading_;
      read_s_ += s / kReaders;
      read_bytes_ += c.bytes();
      for (const uint32_t t : c.waits)
        if (--tasks_[t].pending == 0) ready_.push_back(t);
      cv_.notify_all();
    }
  }

  void pack() {
    std::unique_lock lock(mu_);
    for (;;) {
      cv_.wait(lock, [&] { return error_ || !ready_.empty() || done_ == tasks_.size(); });
      if (error_ || done_ == tasks_.size()) return;
      const Task& t = tasks_[ready_.front()];
      ready_.pop_front();
      ++running_;
      lock.unlock();
      try {
        if (cache_.hit() && !t.fill->made) from_cache(t);
        else if (whole(*t.fill)) at_once(t);
        else stripe(t);
      } catch (const std::exception& e) {
        const std::string_view what = e.what();
        throw std::runtime_error(what.starts_with(dir_) ? std::string(what) : dir_ + ": " + t.fill->name + ": " + e.what());
      }
      std::vector<FileRange> back;
      lock.lock();
      for (const uint32_t c : t.chunks)
        if (--chunks_[c].users == 0) back.push_back(chunks_[c].range), held_ -= chunks_[c].bytes();
      if (--left_.at(t.fill) == 0) {
        if (const auto it = of_.find(t.fill); it != of_.end())
          for (const uint32_t w : it->second)
            if (--tasks_[w].pending == 0) ready_.push_back(w);
        if (t.fill->of) kept_.erase(t.fill->of);
      }
      if (!back.empty()) {
        lock.unlock();
        files_.release_mapped(back);
        lock.lock();
      }
      --running_;
      ++done_;
      cv_.notify_all();
    }
  }

  // The calling thread: a line every few seconds until all is done.
  void watch(Clock::time_point t0) {
    std::unique_lock lock(mu_);
    for (double next = kEvery; !cv_.wait_until(lock, t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(next)),
                                               [&] { return error_ || done_ == tasks_.size(); });
         next += kEvery) {
      const double part = total_ == 0 ? 1.0 : double(read_bytes_) / double(total_);
      std::print("load: {:.0f} % ({:.1f} of {:.1f} GB)\n", 100 * part, read_bytes_ / 1e9, total_ / 1e9);
      std::fflush(stdout);
    }
  }

  // ---- one task ------------------------------------------------------------------------------------------------------------

  Job job(const Fill& f, uint32_t item, std::vector<Source>& of) const {
    of.clear();
    for (const Fill::Part& p : f.of_item(item)) {
      Source s = p.shape;
      const auto at = [&](size_t i) { return p.tensor[i] ? files_.data(*p.tensor[i]) + p.at[i] : nullptr; };
      s.data = at(0), s.scale = at(1), s.offset = at(2);
      if (f.way.in == Encoding::ExpertFp && s.offset) {   // NVFP4: the matrix's largest value over the file's denominator
        float most;
        std::memcpy(&most, s.offset, 4);
        const float d = s.outer;
        s.outer = most / d;
        if (!(most > 0 && d > 0 && std::isfinite(d) && s.outer > 0 && std::isfinite(s.outer)))
          throw std::runtime_error("an outer scale is no positive number");
      }
      of.push_back(s);
    }
    return {.way = f.way, .parts = of, .rows = f.rows, .k0 = f.k0, .K = f.K};
  }

  // Where plane `p` of a fill starts in its slot, or among the items in host memory.
  static uint8_t* base(const Task& t, size_t p) {
    const Fill& f = *t.fill;
    if (t.aside) return f.aside->as<uint8_t>() + f.aside_at[p];
    return static_cast<uint8_t*>(f.slot->plane[f.stacked ? 0 : p].at) + f.at[p];
  }
  static bool in_host(const Task& t) { return t.aside || t.fill->slot->place == Place::Host; }

  // A stripe's planes, `off[p]` bytes into the plane and `n[p]` long, packed at `to[p]`.
  struct Extent {
    Planes off{}, n{};
  };
  Extent extent(const Task& t) const {
    const Fill& f = *t.fill;
    Extent e;
    for (size_t p = 0; p < 3; ++p) {
      const size_t each = f.items == 1 ? f.bytes[p] / units(f) : f.bytes[p];
      e.off[p] = each * t.a;
      e.n[p] = each * (t.b - t.a);
    }
    return e;
  }
  void pack_at(const Task& t, const std::array<uint8_t*, 3>& to) {
    const Fill& f = *t.fill;
    if (f.of) {
      const std::shared_ptr<const std::vector<uint8_t>> kept = [&] {
        const std::lock_guard lock(mu_);
        return kept_.at(f.of);
      }();
      const std::vector<uint8_t>& head = *kept;
      coarse(reinterpret_cast<const int8_t*>(head.data()), reinterpret_cast<const float*>(head.data() + f.of->bytes[0]), f.K,
             f.N(), t.a, t.b, to[0]);
      cache_.write(t.card, f, 0, extent(t).off[0], to[0], extent(t).n[0]);
      return;
    }
    std::vector<Source> of;
    if (f.items == 1) {
      f.packer->pack(job(f, 0, of), t.a, t.b, to);
      const Extent e = extent(t);
      for (uint32_t p = 0; p < 3; ++p) cache_.write(t.card, f, p, e.off[p], to[p], e.n[p]);
      return;
    }
    const std::vector<uint32_t>& list = t.aside ? f.off_card : f.on_card;
    for (uint32_t i = t.a; i < t.b; ++i) {
      std::array<uint8_t*, 3> at{};
      for (size_t p = 0; p < 3; ++p) at[p] = to[p] + (i - t.a) * f.bytes[p];
      f.packer->pack(job(f, list[i], of), 0, units_of_item(f), at);
      for (uint32_t p = 0; p < 3; ++p) cache_.write(t.card, f, p, size_t(list[i]) * f.bytes[p], at[p], f.bytes[p]);
      if (options_.item) options_.item(t.card, f, list[i], {at[0], f.bytes[0]});
    }
  }
  static uint32_t units_of_item(const Fill& f) { return f.packer->units(f.K, f.N()); }

  void stripe(const Task& t) {
    const Extent e = extent(t);
    if (in_host(t)) return pack_at(t, {base(t, 0) + e.off[0], base(t, 1) + e.off[1], base(t, 2) + e.off[2]});
    up_[t.card]->fill([&](uint8_t* buffer) {
      std::array<uint8_t*, 3> to{};
      std::vector<Uploader::Piece> pieces;
      size_t end = 0;
      for (size_t p = 0; p < 3; ++p) {
        to[p] = buffer + end;
        if (e.n[p] != 0) pieces.push_back({base(t, p) + e.off[p], end, e.n[p]});
        end = lined(end + e.n[p]);
      }
      if (end > up_[t.card]->buffer()) throw std::logic_error("a stripe is longer than its buffer");
      pack_at(t, to);
      return pieces;
    });
  }

  void at_once(const Task& t) {
    Fill& f = *t.fill;
    auto host = std::make_shared<std::vector<uint8_t>>(f.plane_bytes());
    uint8_t* const at = host->data();
    if (f.made) f.made(std::as_writable_bytes(std::span(*host)));
    else pack_at(t, {at, at + f.bytes[0], at + f.bytes[0] + f.bytes[1]});
    size_t from = 0;
    for (size_t p = 0; p < 3; from += f.bytes[p++]) {
      if (f.bytes[p] == 0) continue;
      if (in_host(t)) std::memcpy(base(t, p), at + from, f.bytes[p]);
      else up_[t.card]->copy(base(t, p), at + from, f.bytes[p]);
    }
    if (f.kept) {
      const std::lock_guard lock(mu_);
      kept_.insert_or_assign(&f, std::move(host));
    }
  }

  // The same bytes from the entry's file, each stretch that is one on the card and in the file.
  void from_cache(const Task& t) {
    const Fill& f = *t.fill;
    const std::vector<uint32_t>& list = t.aside ? f.off_card : f.on_card;
    // whole items of `each` bytes a buffer; `first`: the place in `list` of the first
    const auto move = [&](uint32_t p, size_t in_file, size_t in_slot, size_t bytes, size_t each, uint32_t first) {
      const size_t most = Uploader::kBuffer / each * each;
      const auto tell = [&](const uint8_t* at, size_t done, size_t n) {
        if (f.items == 1 || p != 0 || !options_.item) return;
        for (size_t i = done / each; i < (done + n) / each; ++i) options_.item(t.card, f, list[first + i], {at + i * each - done, each});
      };
      for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(bytes - done, most);
        uint8_t* const to = base(t, p) + in_slot + done;
        if (in_host(t)) cache_.read(t.card, f, p, in_file + done, to, n), tell(to, done, n);
        else
          up_[t.card]->fill([&](uint8_t* buffer) {
            cache_.read(t.card, f, p, in_file + done, buffer, n);
            tell(buffer, done, n);
            return std::vector<Uploader::Piece>{{to, 0, n}};
          });
        done += n;
      }
      const std::lock_guard lock(mu_);
      read_bytes_ += bytes;
    };
    for (uint32_t p = 0; p < 3; ++p) {
      if (f.bytes[p] == 0) continue;
      if (f.items == 1) {
        const Extent e = extent(t);
        move(p, e.off[p], e.off[p], e.n[p], 1, 0);
        continue;
      }
      for (uint32_t i = t.a; i < t.b;) {
        uint32_t end = i + 1;
        while (end < t.b && list[end] == list[end - 1] + 1) ++end;
        move(p, size_t(list[i]) * f.bytes[p], size_t(i) * f.bytes[p], size_t(end - i) * f.bytes[p], f.bytes[p], i);
        i = end;
      }
    }
  }

  // ---- after them ------------------------------------------------------------------------------------------------------------

  std::string report(double seconds) const {
    const double gb = 1e9;
    std::string s = std::format("load: {} from {}: {}{:.1f} GB, {} card{}, {:.1f} s\n", options_.name, dir_,
                                cache_.hit() ? "" : std::format("{} tensors, ", tensors_), total_ / gb, cards_.size(),
                                cards_.size() == 1 ? "" : "s", seconds);
    double waited = 0;
    std::string sent;
    for (const auto& u : up_) waited += u->waited() / packers_, sent += std::format("{}{:.1f} s", sent.empty() ? "" : ", ", u->busy());
    if (cache_.hit())
      s += std::format("  read and sent in {:.1f} s on {} threads ({:.1f} s waiting for a buffer; the copies {})\n", fill_, packers_,
                       waited, sent);
    else
      s += std::format("  checks {:.1f} s; read {:.1f} s ({:.1f} GB/s); packed on {} threads, {:.1f} s waiting for a buffer; sent "
                       "{}; together {:.1f} s\n",
                       checks_, read_s_, read_s_ > 0 ? total_ / gb / read_s_ : 0.0, packers_, waited, sent, fill_);
    for (const Table* t : cards_) {
      std::map<std::string_view, size_t> by;
      for (const Fill& f : t->fills()) by[kind(f)] += f.plane_bytes() * f.on_card.size();
      std::string forms;
      for (const auto& [name, bytes] : by) forms += std::format("{}{} {:.2f} GB", forms.empty() ? "" : ", ", name, bytes / gb);
      s += std::format("  card {:<4d} {} B: {}; host {} B\n", t->share().rank, t->bytes(Place::Card), forms, t->bytes(Place::Host));
    }
    for (const auto& [pattern, k] : cards_[0]->skipped())
      if (k.tensors != 0) s += std::format("  skipped   {} tensors: {} ({})\n", k.tensors, k.why, pattern);
    if (!cache_.note().empty()) s += "  cache     " + cache_.note() + "\n";
    if (!cache_.path().empty())
      s += std::format("  cache     {:.1f} GB {} {}\n", cache_.bytes() / gb, cache_.hit() ? "from" : "written to", cache_.path());
    return s;
  }
  static std::string_view kind(const Fill& f) {
    switch (f.way.out) {
      case Form::Columns:
      case Form::Tiles: return f.way.bits == 3 ? "int3" : f.way.bits == 8 ? "int8" : "int4";
      case Form::Fq4Columns:
      case Form::Fq4Rows: return "int4";
      case Form::Int8Rows:
      case Form::Int8Groups: return "int8";
      case Form::FpTiles: return fp_name(f.way.fp);
      case Form::Coarse2: return "2-bit head";
      case Form::Bf16Tiles:
      case Form::Bf16Turned: return "bf16";
      case Form::Raw:
      case Form::F32: return "rows";
    }
    return "";
  }

  void landed() const {
    for (uint32_t r = 0; r < cards_.size(); ++r) {
      std::map<const Slot*, std::string> names;
      for (const Fill& f : cards_[r]->fills()) names.try_emplace(f.slot, f.name);
      for (const Slot* s : cards_[r]->slots())
        for (const Slot::Plane& p : s->plane)
          if (s->place == Place::Card) l0::written_once::landed(*ctx_[r], names[s], p.at, p.bytes);
    }
  }
  void sums() const {
    for (uint32_t r = 0; r < cards_.size(); ++r) {
      l0::CmdList now = l0::CmdList::immediate(*ctx_[r]);
      std::vector<uint8_t> buf(common::kMaxCopyChunk);
      uint64_t h = common::kWordSumStart;
      size_t n = 0;
      for (const Slot* s : cards_[r]->slots())
        for (const Slot::Plane& p : s->plane) {
          if (p.bytes == 0) continue;
          ++n;
          for (size_t at = 0; at < p.bytes; at += buf.size()) {
            const size_t part = std::min(buf.size(), p.bytes - at);
            now.copy(buf.data(), static_cast<const uint8_t*>(p.at) + at, part);
            h = common::word_sum(buf.data(), part, h);
          }
        }
      std::print("  sums      card {} {:016x} ({} buffers)\n", r, h, n);
    }
  }

  std::span<Table* const> cards_;
  std::span<l0::Context* const> ctx_;
  const Options& options_;
  const SafetensorsSet& files_;
  const std::string& dir_;
  Cache cache_;
  std::vector<std::unique_ptr<Uploader>> up_;
  unsigned packers_ = 1;
  double checks_ = 0, fill_ = 0;
  size_t tensors_ = 0, total_ = 0, bound_ = 0;

  std::mutex mu_;                 // guards what follows
  std::condition_variable cv_;
  std::exception_ptr error_;
  std::vector<Chunk> chunks_;
  std::vector<Task> tasks_;
  std::vector<uint32_t> order_;   // the chunks as the tasks need them
  std::deque<uint32_t> ready_;
  std::map<const Fill*, uint32_t> left_;                     // tasks to go
  std::map<const Fill*, std::vector<uint32_t>> of_;          // the tasks that wait for all of a fill
  std::map<const Fill*, std::shared_ptr<const std::vector<uint8_t>>> kept_;
  size_t next_ = 0, done_ = 0, held_ = 0, read_bytes_ = 0;
  uint32_t running_ = 0, reading_ = 0;
  double read_s_ = 0;
};

}  // namespace

void allocate(Table& card, l0::Context& ctx) {
  for (Slot* s : card.slots())
    for (Slot::Plane& p : s->plane) {
      if (p.bytes == 0 || p.at) continue;
      const bool host = s->place == Place::Host;
      p.own = std::make_shared<l0::Mem>(ctx, host ? l0::MemKind::HostLocked : l0::MemKind::Device,
                                        std::max(p.bytes, kLine), host ? size_t(2) << 20 : kLine, l0::Holds::Weights);
      p.at = p.own->ptr();
    }
}

Loaded load(std::span<Table* const> cards, std::span<l0::Context* const> ctx, const Options& options) {
  if (cards.empty() || cards.size() != ctx.size()) throw std::invalid_argument("loader::load: a context a table");
  return Process(cards, ctx, options).run();
}

}  // namespace mqb::loader
