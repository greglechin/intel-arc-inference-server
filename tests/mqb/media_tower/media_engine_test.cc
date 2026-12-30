// The flow a file goes through on its way to rows of a prompt (mqb/media_tower/engine.h), over the small test family's tower on the
// Level Zero driver that is not there: no card, no model file.
//   - a file's rows from its header, and the rows the tower makes, each request its own file's, from 1 and 16 threads
//   - the same file twice runs the tower once, two requests at once wait for one run
//   - a run takes as many files that wait as the tower does, of any requests
//   - files are prepared within the host memory allowed, first come, first served
//   - a request that is gone leaves wherever it waits, and the one behind it goes on
//   - past the live rows the least recently used kept ones go, those a request holds stay, then there is no room
//   - a refused file, one without memory and a run past its bound fail their own request; the next file runs
//   - two kinds of file on two cards
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_kernels.h"
#include "model/small_family/small_media.h"
#include "mqb/media_tower/engine.h"

namespace {

using namespace std::chrono_literals;
using mqb::media_tower::Engine;
using mqb::media_tower::Rows;
using small::FileOptions;
using small::SmallUnits;

const std::function<bool()> kStays = [] { return false; };

Rows encode(Engine& e, const std::string& text, const std::function<bool()>& gone = kStays,
            mqb::media_tower::Kind kind = mqb::media_tower::Kind::Image) {
  const mqb::media_tower::File file = small::file_of(text, kind);
  return e.encode(file, e.probe(file), gone);
}
std::future<Rows> aside(Engine& e, std::string text, std::function<bool()> gone = kStays) {
  return std::async(std::launch::async, [&e, text = std::move(text), gone = std::move(gone)] { return encode(e, text, gone); });
}
void right(const Rows& rows, const std::string& text) {
  const std::vector<uint32_t> ids = small::tower_ids(text);
  CHECK_EQ(rows.grid.rows(), uint32_t(ids.size()));
  CHECK_EQ(rows.bf16->size(), 2 * ids.size());
  for (size_t r = 0; r < ids.size(); ++r)
    CHECK_EQ((*rows.bf16)[2 * r] | uint32_t((*rows.bf16)[2 * r + 1]) << 16, small::embed(ids[r]));
}
template <class E, class F>
std::string thrown(F&& f) {
  try {
    (void)f();
  } catch (const E& e) {
    return e.what();
  }
  CHECK(!"nothing of the kind was thrown");
  return {};
}
void until(const std::function<bool()>& there) {
  for (uint32_t i = 0; !there(); ++i) {
    CHECK(i < 100'000);
    std::this_thread::sleep_for(100us);
  }
}
std::string text(uint32_t n, uint32_t seed) {
  std::string t;
  for (uint32_t i = 0; i < n; ++i) t += char('a' + (i * 5 + seed * (i / 8 + 1) + seed / 26) % 26);
  return t;
}

struct Flow {
  Flow(l0::Context& card, FileOptions options, const mqb::media_tower::Budget& budget = {})
      : units(std::move(options)), seat{.units = &units, .card = &card}, engine({&seat, 1}, budget) {}
  Engine::Counts counts() const { return engine.counts(mqb::media_tower::Kind::Image); }
  SmallUnits units;
  Engine::Seat seat;
  Engine engine;
};

void once(l0::Context& card) {
  Flow f(card, {});
  const std::string t = text(50, 1);
  const mqb::media_tower::File file = small::file_of(t);
  const mqb::media_tower::Probed p = f.engine.probe(file);
  CHECK(p.grid.rows() == 7 && p.size == 50 && p.host_bytes == 1000);
  CHECK_EQ(f.counts().runs, uint64_t(0));
  const Rows a = f.engine.encode(file, p, kStays), b = f.engine.encode(file, p, kStays);
  right(a, t);
  CHECK(a.bf16 == b.bf16 && a.digest == b.digest && a.tower_s > 0 && b.tower_s == 0 && b.prepare_s == 0);
  CHECK(f.engine.probe(file).host_bytes == 0 && f.engine.probe(file).grid.rows() == 7);
  CHECK(f.counts().runs == 1 && f.counts().files == 1 && f.counts().kept == 1);
  // a request that sends the same file while it is encoded takes that run's rows
  small::hold_tower(true);
  ze_null::clear();
  const std::string u = text(64, 2);
  auto x = aside(f.engine, u);
  until([&] { return f.counts().waiting == 0 && ze_null::stream(0).find("small_tower") != std::string::npos; });
  auto y = aside(f.engine, u), z = aside(f.engine, u);
  std::this_thread::sleep_for(20ms);
  small::hold_tower(false);
  const Rows rx = x.get(), ry = y.get(), rz = z.get();
  right(rx, u);
  CHECK(rx.bf16 == ry.bf16 && rx.bf16 == rz.bf16);
  CHECK(f.counts().runs == 2 && f.counts().files == 2 && f.counts().kept == 3);
  // the same bytes under other bounds, or named another format, are another file
  SmallUnits fewer({}, {.most = 256});
  const Engine::Seat seat{.units = &fewer, .card = &card};
  Engine other({&seat, 1});
  mqb::media_tower::File named = file;
  named.format = "png";
  CHECK(other.probe(file).key != p.key && f.engine.probe(named).key != p.key);
}

void at_once(l0::Context& card, uint32_t run_files) {
  Flow f(card, {.run_files = run_files});
  std::vector<std::future<void>> requests;
  for (uint32_t r = 0; r < 16; ++r)
    requests.push_back(std::async(std::launch::async, [&, r] {
      for (uint32_t k = 0; k < 6; ++k) {
        const std::string t = k < 3 ? text(20 + 13 * k + r, 100 * r + k) : text(20 + 13 * k, k);   // half of them every request's
        right(encode(f.engine, t), t);
      }
    }));
  for (auto& r : requests) r.get();
  const Engine::Counts c = f.counts();
  CHECK(c.runs <= c.files && c.files + c.kept == 96 && c.waiting == 0 && c.unprepared == 0);
}

// Three files that wait behind a run go together where the tower takes three, one after another where it takes one.
void gathered(l0::Context& card, uint32_t run_files) {
  Flow f(card, {.run_files = run_files});
  small::hold_tower(true);
  std::vector<std::string> texts;
  std::vector<std::future<Rows>> files;
  const auto ask = [&](uint32_t n) {
    texts.push_back(text(30 + n, n));
    files.push_back(aside(f.engine, texts.back()));
  };
  ze_null::clear();
  ask(0);
  until([&] { return ze_null::stream(0).find("small_tower") != std::string::npos; });
  for (uint32_t n = 1; n < 4; ++n) {
    ask(n);
    until([&] { return f.counts().waiting == n; });
  }
  small::hold_tower(false);
  for (size_t i = 0; i < files.size(); ++i) right(files[i].get(), texts[i]);
  CHECK_EQ(f.counts().runs, uint64_t(run_files == 3 ? 2 : 4));
}

void prepared_in_turn(l0::Context& card) {
  std::atomic<bool> open{false};
  std::atomic<uint32_t> inside{0}, most{0};
  std::mutex mu;
  std::string order;
  Flow f(card, {.host_bytes = 600, .preparing = [&](std::string_view t) {
           const uint32_t n = ++inside;
           most = std::max(most.load(), n);
           {
             const std::lock_guard lock(mu);
             order += t[0];
           }
           while (!open) std::this_thread::sleep_for(50us);
           --inside;
         }}, {.preparing = 1000});
  std::vector<std::future<Rows>> files;
  files.push_back(aside(f.engine, "a file"));
  until([&] { return inside == 1; });
  std::atomic<bool> gone{false};
  for (const char* t : {"b file", "c file", "d file"}) {
    files.push_back(aside(f.engine, t, [&gone, t] { return t[0] == 'c' && gone; }));
    until([&] { return f.counts().unprepared == files.size() - 1; });
  }
  gone = true;   // c leaves the queue, d keeps its turn behind b
  (void)thrown<mqb::media_tower::Cancelled>([&] { return files[2].get(); });
  CHECK(inside == 1 && f.counts().unprepared == 2);
  open = true;
  right(files[0].get(), "a file"), right(files[1].get(), "b file"), right(files[3].get(), "d file");
  CHECK(order == "abd" && most == 1);
}

void gone_while_waiting(l0::Context& card) {
  Flow f(card, {});
  small::hold_tower(true);
  ze_null::clear();
  const std::string t = text(40, 3), u = text(41, 4);
  auto a = aside(f.engine, t);
  until([&] { return ze_null::stream(0).find("small_tower") != std::string::npos; });
  std::atomic<bool> gone{false};
  auto b = aside(f.engine, u, [&] { return gone.load(); });
  until([&] { return f.counts().waiting == 1; });
  auto c = aside(f.engine, u), d = aside(f.engine, t, [&] { return gone.load(); });   // c waits for b's run, d for a's
  std::this_thread::sleep_for(20ms);
  gone = true;
  (void)thrown<mqb::media_tower::Cancelled>([&] { return b.get(); });
  (void)thrown<mqb::media_tower::Cancelled>([&] { return d.get(); });
  until([&] { return f.counts().waiting == 1; });   // c encodes it itself
  small::hold_tower(false);
  right(a.get(), t), right(c.get(), u);
  CHECK(f.counts().runs == 2 && f.counts().files == 2);
}

void live_rows(l0::Context& card) {
  // three files of 4 rows alive, as many kept
  Flow f(card, {.usual_rows = 4}, {.kept_files = 3, .live_files = 3});
  const auto t = [](uint32_t n) { return text(32, 200 + n); };
  Rows one = encode(f.engine, t(1));
  (void)encode(f.engine, t(2)), (void)encode(f.engine, t(3));
  (void)encode(f.engine, t(2));                       // used again: 1 is the oldest, and held
  Rows four = encode(f.engine, t(4));                 // 3 goes
  CHECK_EQ(f.counts().files, uint64_t(4));
  CHECK(encode(f.engine, t(1)).bf16 == one.bf16);     // held rows stay kept
  Rows two = encode(f.engine, t(2));
  CHECK_EQ(f.counts().files, uint64_t(4));
  (void)thrown<std::bad_alloc>([&] { return encode(f.engine, t(5)); });
  CHECK(encode(f.engine, t(4)).bf16 == four.bf16);    // nobody else's rows went for it
  two = {};
  right(encode(f.engine, t(5)), t(5));
  right(one, t(1)), right(four, t(4));
}

void failures(l0::Context& card) {
  Flow f(card, {.most = 100}, {.run_ms = 150});
  CHECK(thrown<std::invalid_argument>([&] { return encode(f.engine, text(101, 1)); }).find("over the largest") != std::string::npos);
  (void)thrown<std::invalid_argument>([&] { return encode(f.engine, "fake:refuse"); });
  (void)thrown<std::bad_alloc>([&] { return encode(f.engine, "fake:no memory"); });
  (void)thrown<std::invalid_argument>([&] { return encode(f.engine, "a clip", kStays, mqb::media_tower::Kind::Audio); });
  CHECK(!f.engine.takes(mqb::media_tower::Kind::Audio) && f.engine.takes(mqb::media_tower::Kind::Image));
  CHECK_EQ(f.counts().runs, uint64_t(0));
  const std::string t = text(60, 5), u = text(61, 6);
  small::hold_tower(true);
  CHECK(thrown<mqb::media_tower::Failed>([&] { return encode(f.engine, t); }).find("has not ended in 150 ms") != std::string::npos);
  CHECK(thrown<mqb::media_tower::Failed>([&] { return encode(f.engine, u); }).find("an earlier run") != std::string::npos);
  small::hold_tower(false);
  right(encode(f.engine, u), u), right(encode(f.engine, t), t);
  CHECK_EQ(f.counts().files, uint64_t(2));
}

void two_kinds(l0::Context& first, l0::Context& second) {
  const SmallUnits pictures, clips({.kind = mqb::media_tower::Kind::Audio, .run_files = 2});
  const std::array seats{Engine::Seat{.units = &pictures, .card = &first},
                         Engine::Seat{.units = &clips, .card = &second, .number = 1}};
  ze_null::clear();
  Engine e(seats);
  const std::string t = text(44, 7);
  right(encode(e, t), t);
  CHECK(ze_null::stream(1).find("small_tower") == std::string::npos);
  const Rows clip = encode(e, t, kStays, mqb::media_tower::Kind::Audio);
  right(clip, t);
  CHECK(clip.kind == mqb::media_tower::Kind::Audio && ze_null::stream(1).find("small_tower") != std::string::npos);
  CHECK(e.counts(mqb::media_tower::Kind::Image).files == 1 && e.counts(mqb::media_tower::Kind::Audio).files == 1);
  CHECK(e.layouts()[1].pad == small::kFilePad && e.info(mqb::media_tower::Kind::Audio)->run_files == 2);
}

}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(2);
  ze_null::whole(true);
  l0::Context first(0), second(first, 1);
  once(first);
  for (const uint32_t n : {1u, 3u}) at_once(first, n), gathered(first, n);
  prepared_in_turn(first);
  gone_while_waiting(first);
  live_rows(first);
  failures(first);
  two_kinds(first, second);
  std::printf("media_engine_test ok\n");
  return 0;
}
