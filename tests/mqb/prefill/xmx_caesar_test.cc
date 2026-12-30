// XMXCaesar with a model of three units a chunk, on lists that run nothing: the plan of a call (chunks, parts, walks,
// snapshot points, taps) against the rules the engines cut by, and the walk's order, snapshot calls, taps, stop,
// failure and head at 1, 2 and 4 cards. Host only.
#include <algorithm>
#include <array>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/prefill/prefill_chunks.h"
#include "mqb/prefill/xmx_caesar.h"

namespace {

using S = mqb::fiber::UbersMeerFiber;

struct Lists final : S::Lists {
  std::vector<char> set;
  bool hang = false, stuck = false;   // stuck: a release does not help
  uint32_t released = 0;
  void prepare(uint32_t events, uint64_t) override { set.assign(events, 0); }
  bool release() noexcept override {
    ++released;
    hang = hang && stuck;
    return true;
  }
  bool ended() noexcept override { return !hang; }
  bool host_wait(uint32_t event) const override { return set.at(event) != 0; }
  bool signalled(uint32_t event) const override { return set.at(event) != 0; }
  void signal(uint32_t, uint32_t event) override { set.at(event) = 1; }
  std::vector<std::string>* log = nullptr;
  void signal_done(uint32_t card, uint32_t event) override {
    set.at(event) = 1;
    if (log) log->push_back("c" + std::to_string(card) + " done");
  }
  void wait_done(uint32_t, uint32_t) override {}
  void wait(uint32_t, uint32_t) override {}
  void copy_wait(uint32_t, uint32_t) override {}
  void copy(uint32_t, uint32_t, void*, const void*, size_t, size_t, size_t, uint32_t) override {}
  void copy_signal(uint32_t, uint32_t event) override { set.at(event) = 1; }
  void* copy_list(uint32_t) override { return nullptr; }
  void abandon() noexcept override {}
};

constexpr uint32_t kUnits = 3;

struct Units final : mqb::prefill::PromptUnits {
  uint32_t card = 0;
  mqb::prefill::Room space{};
  std::vector<std::string>* log = nullptr;
  int throw_at = -1;   // the unit() call that throws, counted over the card
  std::string throw_in;   // or the other call that does: "begin", "end", "head"
  bool* hang = nullptr;   // with throw_in: the lists do not end behind that call, which does not throw
  int calls = 0;
  bool tailed = false;
  bool cuts = false;   // cut everywhere (Chunk::cuts) a chunk has units more, and a walk of two is faster with them
  mqb::prefill::Room room(mqb::prefill::Pass) const override { return space; }
  void say(const std::string& s) { log->push_back("c" + std::to_string(card) + " " + s); }
  void fails(const char* call) {
    if (throw_in != call) return;
    if (!hang) throw std::runtime_error(throw_in + " failed");
    *hang = true;
  }
  static std::string name(const mqb::prefill::Chunk& c) { return std::to_string(c.walk) + "." + std::to_string(c.index); }
  void begin(const mqb::prefill::Plan&, std::span<const mqb::prefill::Run>) override {
    say("begin");
    fails("begin");
  }
  bool unit(const mqb::prefill::Chunk& c, uint32_t unit, At&) override {
    if (calls++ == throw_at) throw std::runtime_error("a unit failed");
    say("unit " + name(c) + " " + std::to_string(unit));
    return unit + 1 < units(c).size();
  }
  // Short units whose rows take long to cross, long ones between them; cut, a long one is two.
  std::vector<mqb::prefill::Unit> units(const mqb::prefill::Chunk& c) const override {
    if (!cuts) return mqb::prefill::units_alike(kUnits, {});
    constexpr uint64_t kUs = 60'000'000, kCopied = 8'600;   // about a microsecond's multiply-adds, and bytes over the link
    std::vector<mqb::prefill::Unit> all;
    for (uint32_t u = 0; u < 8; ++u) {
      const uint32_t left = u + 1;
      if (u % 2 == 0) all.push_back({.macs = 100 * kUs, .sends = 400 * kCopied, .reads = left, .leaves = left});
      else if (c.cuts != mqb::prefill::Cuts::All) all.push_back({.macs = 1000 * kUs, .sends = 400 * kCopied, .reads = left, .leaves = left});
      else all.append_range(std::array<mqb::prefill::Unit, 2>{{{.macs = 500 * kUs, .reads = left, .leaves = u},
                                                             {.macs = 500 * kUs, .sends = 400 * kCopied, .reads = left, .leaves = left}}});
    }
    return all;
  }
  bool tails(const mqb::prefill::Plan&, uint32_t) const override { return tailed; }
  void tail(const mqb::prefill::Chunk& c, At&) override { say("tail " + name(c)); }
  Image image(const mqb::prefill::Chunk&) const override { return {const_cast<Units*>(this), 1}; }
  void landed(const mqb::prefill::Chunk& c) override { say("landed " + name(c)); }
  void walked(const mqb::prefill::Plan&, uint32_t walk, uint32_t ran) override {
    say("walked " + std::to_string(walk) + " " + std::to_string(ran));
  }
  void end(const mqb::prefill::Plan&, std::span<const uint32_t>) override {
    say("end");
    fails("end");
  }
  void dropped() override { say("dropped"); }
  // The rows asked, as this card's kernels would leave them: a hidden row is its run and row, a logit its row and id, and
  // what this card does not hold of the head is wrong.
  uint32_t first = 0, held = UINT32_MAX;
  std::vector<std::vector<uint16_t>> out;
  static constexpr uint32_t kHidden = 8, kVocab = 5000;
  static uint16_t hidden_of(uint32_t run, uint32_t row, uint32_t k) { return uint16_t(run * 4096 + row * kHidden + k); }
  static uint16_t logit_of(uint32_t row, uint32_t id) { return uint16_t(row * 7 + id); }
  ReadOut read(const mqb::prefill::Chunk& c, const mqb::prefill::Part& p, const mqb::prefill::Reads& asked) override {
    say("read " + name(c) + " " + std::to_string(p.run) + " " + std::to_string(p.rows));
    std::vector<uint16_t> hidden, logits, prefix;
    for (const uint32_t row : asked.hidden)
      for (uint32_t k = 0; k < kHidden; ++k) hidden.push_back(card == 0 ? hidden_of(p.run, row, k) : 0xffff);
    for (uint32_t row = 0; row < asked.prefix; ++row)
      for (uint32_t k = 0; k < kHidden; ++k) prefix.push_back(card == 0 ? hidden_of(p.run, row, k) : 0xffff);
    for (size_t h = 0; h < asked.head.size(); ++h) {
      const std::span<const uint32_t> ids = asked.head_ids.empty() ? std::span<const uint32_t>() : asked.head_ids[h];
      for (uint32_t j = 0; j < (ids.empty() ? kVocab : ids.size()); ++j) {
        const uint32_t id = ids.empty() ? j : ids[j];
        logits.push_back(id >= first && id - first < held ? logit_of(asked.head[h], id) : 0xffff);
      }
    }
    for (std::vector<uint16_t>* v : {&hidden, &logits, &prefix}) out.push_back(std::move(*v));
    const std::vector<uint16_t>* const at = out.data() + out.size() - 3;
    return {at[0].data(), at[1].data(), at[2].data(), first, held};
  }
  void head(uint32_t request) override {
    say("head " + std::to_string(request));
    fails("head");
  }
};

struct Copy final : mqb::prefill::Copy {
  Lists wires;
  std::vector<Units> us;
  S::Exchange x;
  std::vector<std::string> log;
  std::vector<uint32_t> lost, emptied;
  uint32_t taps = 0, tapped = 0;
  const mqb::media_tower::Placed* images = nullptr;   // request 1's
  Copy(uint32_t cards, uint32_t lanes, const mqb::prefill::Room& room)
      : us(cards), x(S::Shape{cards, lanes, kUnits, 1, true}, wires, [](uint32_t, uint32_t, uint32_t) -> void* {
          return nullptr;
        }) {
    for (uint32_t r = 0; r < cards; ++r) us[r].card = r, us[r].space = room, us[r].log = &log;
    wires.log = &log;
  }
  uint32_t cards() const override { return uint32_t(us.size()); }
  mqb::prefill::PromptUnits& units(uint32_t card) override { return us.at(card); }
  S::Exchange& exchange() override { return x; }
  S::Lists& lists() override { return wires; }
  uint32_t pos(uint32_t) const override { return 0; }
  uint32_t max_len() const override { return 1u << 20; }
  mqb::prefill::Embedding embedding() const override { return {.vocab = 5000, .hidden = 8}; }
  const mqb::media_tower::Placed* media(uint32_t request) const override { return request == 1 ? images : nullptr; }
  void reserve(uint32_t, uint32_t) override {}
  void flush(uint32_t) override {}
  uint32_t window() const override { return taps; }
  void reset_taps(uint32_t request) override { emptied.push_back(request); }
  void record_taps(uint32_t card, uint32_t, uint32_t pos, uint32_t n, uint32_t,
                   const mqb::prefill::PromptUnits::Staged&) override {
    log.push_back("c" + std::to_string(card) + " taps " + std::to_string(pos) + " " + std::to_string(n));
    if (card == 0) tapped += n;
  }
  void image_free(uint32_t card, void*, size_t) override { log.push_back("c" + std::to_string(card) + " image free"); }
  void storing(uint32_t request, bool image) override {
    log.push_back("storing " + std::to_string(request) + (image ? " image" : " in place"));
  }
  void stored_wait(uint32_t request) override { log.push_back("stored wait " + std::to_string(request)); }
  uint32_t joined_head(uint32_t request) override { return 1000 + request; }
  void lose(uint32_t request) override { lost.push_back(request); }
  uint64_t timeout_ns() const override { return 1; }
  [[noreturn]] void fail(const std::string& what) override { throw std::runtime_error("failed: " + what); }
  size_t count(const std::string& what) const {
    size_t n = 0;
    for (const std::string& s : log) n += s.find(what) != std::string::npos;
    return n;
  }
  size_t where(const std::string& what) const {
    for (size_t i = 0; i < log.size(); ++i)
      if (log[i].rfind(what, 0) == 0) return i;
    std::fprintf(stderr, "the walk wrote no line '%s'\n", what.c_str());
    std::exit(1);
  }
};

S whole(uint32_t rows, uint32_t) { return S::whole(1, rows); }

mqb::prefill::Cut apart(uint32_t lanes, uint32_t rows) {
  mqb::prefill::Cut c;
  c.rows = {{0, rows}};
  c.lanes = lanes, c.even = 64, c.multiple = 64, c.runs = 8;
  c.block = 2048, c.grid = 64, c.stride = 2048, c.margin = 8;
  return c;
}
mqb::prefill::Cut joined(uint32_t lanes, uint32_t rows) {
  mqb::prefill::Cut c = apart(lanes, rows);
  c.joined = true, c.even = 0;
  return c;
}

mqb::prefill::Plan plan_of(const std::vector<mqb::prefill::RunAt>& runs, const mqb::prefill::Cut& cut, const mqb::prefill::Room& room, uint32_t window = 0,
                  uint32_t call_rows = 0) {
  const mqb::prefill::PlanAsk ask{runs, mqb::prefill::Pass::L0, 2, room, call_rows, window, 1u << 20};
  CHECK(mqb::prefill::refused(ask, cut).empty());
  return mqb::prefill::plan(ask, cut, whole);
}

void plans() {
  const mqb::prefill::Room room{.rows = 2048, .requests = 8, .image = true};
  {   // one run over two lanes: the even share on 64, the first chunk never shorter
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 2048}}, apart(2, 2048), room);
    CHECK_EQ(p.walks.size(), 1u);
    CHECK_EQ(p.chunks.size(), 2u);
    CHECK_EQ(p.chunks[0].rows, 1024u);
    CHECK_EQ(p.chunks[1].rows, 1024u);
    CHECK_EQ(p.chunks[1].parts[0].pos, 1024u);
    CHECK(p.chunks[0].parts[0].first && !p.chunks[1].parts[0].first);
  }
  {   // 100 rows: 64 and 36, as the pair's cutter gives
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 100}}, apart(2, 2048), room);
    CHECK_EQ(p.chunks.size(), 2u);
    CHECK_EQ(p.chunks[0].rows, 64u);
    CHECK_EQ(p.chunks[1].rows, 36u);
  }
  {   // a long run: walks of two chunks at the cap
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 9000}}, apart(2, 2048), room);
    CHECK_EQ(p.walks.size(), 3u);
    CHECK_EQ(p.chunks[0].rows, 2048u);
    CHECK_EQ(p.chunks[3].rows, 2048u);
    CHECK_EQ(p.chunks[4].rows + p.chunks[5].rows, 9000u - 4 * 2048u);
    CHECK_EQ(p.chunks[5].of, 2u);
  }
  {   // several runs: the even share, a run cut on 64 counted from its own first position, the rest in the next chunk
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 10, .n = 1000}, {.request = 1, .pos = 0, .n = 2000}},
                                apart(2, 2048), room);
    CHECK_EQ(p.chunks.size(), 2u);
    CHECK_EQ(p.chunks[0].parts.size(), 2u);
    CHECK_EQ(p.chunks[0].parts[1].rows, 512u);   // 1536 - 1000 = 536, down to 512
    CHECK_EQ(p.chunks[0].parts[1].row0, 1000u);
    CHECK_EQ(p.chunks[1].parts[0].pos, 512u);
    CHECK_EQ(p.chunks[1].rows, 1488u);
  }
  {   // a run that is never cut goes whole to the next chunk
    mqb::prefill::Cut c = apart(2, 2048);
    c.whole = 2000;
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 1000}, {.request = 1, .pos = 0, .n = 2000}}, c, room);
    CHECK_EQ(p.chunks[0].rows, 1000u);
    CHECK_EQ(p.chunks[1].rows, 2000u);
  }
  const std::vector<uint32_t> snap{2048};
  {   // a snapshot point with an image: a part ends there, the walk goes on
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 3000, .last = true, .snaps = snap}}, apart(2, 2048), room);
    CHECK_EQ(p.walks.size(), 1u);
    CHECK_EQ(p.chunks[1].parts.size(), 2u);   // 1536, then 512 to the point and 952 behind it
    CHECK(p.chunks[1].parts[0].image && !p.chunks[1].parts[1].image);
    CHECK(p.chunks[1].parts[0].snap && p.chunks[1].parts[0].pos + p.chunks[1].parts[0].rows == 2048);
    CHECK(p.chunks[1].parts[1].last && p.chunks[1].heads && p.chunks[1].lands && !p.chunks[0].lands);
  }
  {   // ... whose image is the state behind the chunk's rows: the rows behind the point wait for the next chunk,
      // unless they are the run's last few
    mqb::prefill::Room r = room;
    r.image_tail = 72;
    mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 3000, .snaps = snap}}, joined(2, 2048), r);
    CHECK_EQ(p.chunks.size(), 2u);
    CHECK_EQ(p.chunks[0].rows, 2048u);
    CHECK(p.chunks[0].parts[0].snap);
    CHECK_EQ(p.chunks[1].rows, 952u);
    const std::vector<uint32_t> late{1984};
    p = plan_of({{.request = 0, .pos = 0, .n = 2040, .snaps = late}}, joined(2, 2048), r);
    CHECK_EQ(p.chunks.size(), 1u);
    CHECK_EQ(p.chunks[0].parts.size(), 2u);
  }
  {   // without an image the cards end at the point
    mqb::prefill::Room r = room;
    r.image = false;
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 3000, .snaps = snap}}, apart(2, 2048), r);
    CHECK_EQ(p.walks.size(), 2u);
    CHECK_EQ(p.chunks[0].rows + p.chunks[1].rows, 2048u);
    CHECK(p.chunks[1].parts.back().snap && !p.chunks[1].parts.back().image);
    CHECK_EQ(p.chunks[2].rows + p.chunks[3].rows, 952u);
  }
  {   // an image for the points near the run's end alone: the walk ends at the one far from it
    mqb::prefill::Cut near = apart(2, 2048);
    near.image_back = 72;
    const std::vector<uint32_t> two{2048, 2944};
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 3000, .snaps = two}}, near, room);
    CHECK_EQ(p.walks.size(), 2u);
    uint32_t points = 0;
    for (const mqb::prefill::Part& t : p.parts) {
      CHECK_EQ(t.image, t.snap && t.pos + t.rows == 2944);
      points += t.snap;
    }
    CHECK_EQ(points, 2u);
  }
  {   // joined chunks: one walk of every chunk, a chunk's rows by the prompt's length
    mqb::prefill::Cut c = joined(2, 4096);
    c.rows = {{0, 512}, {8192, 1024}};
    mqb::prefill::Room r = room;
    r.rows = 4096;
    CHECK_EQ(plan_of({{.request = 0, .pos = 0, .n = 2000}}, c, r).chunks.size(), 4u);
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 2000, .reach = 9000}}, c, r);
    // ... which is the rows it had to read, not where it ends
    CHECK_EQ(plan_of({{.request = 0, .pos = 50000, .n = 2000}}, c, r).chunks.size(), 4u);
    CHECK_EQ(p.walks.size(), 1u);
    CHECK_EQ(p.chunks.size(), 2u);
    CHECK_EQ(p.chunks[1].rows, 976u);
  }
  {   // the rows in flight the caller allows
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 2048}}, apart(2, 2048), room, 0, 1024);
    CHECK_EQ(p.walks.size(), 2u);
    CHECK_EQ(p.chunks[0].rows, 512u);
  }
  {   // the taps: one run's are the drafter's rule; with a snapshot point, the window before it and the one before
      // the reach, and nothing between them
    const uint32_t base = 100, n = 3000, window = 512;
    mqb::prefill::Plan p = plan_of({{.request = 0, .pos = base, .n = n}}, apart(2, 2048), room, window);
    CHECK_EQ(p.tap_from[0], base + n - window);
    CHECK_EQ(p.staged, window);
    p = plan_of({{.request = 0, .pos = base, .n = n, .snaps = snap}}, apart(2, 2048), room, window);
    CHECK_EQ(p.tap_from[0], 2048u - window);
    CHECK_EQ(p.staged, 2 * window);
    uint32_t staged = 0;
    for (const mqb::prefill::Part& part : p.parts) {
      if (part.tap0 == part.rows) continue;
      CHECK_EQ(part.stage, staged);
      const uint32_t first = part.pos + part.tap0;
      CHECK(first == 2048 - window || first == base + n - window || part.tap0 == 0);
      staged += part.rows - part.tap0;
    }
    CHECK_EQ(staged, 2 * window);
  }
  {   // two points in one chunk and an image for one: the rows up to the first, the rest in the next chunk
    mqb::prefill::Room r = room;
    r.rows = 4096, r.images = 2;
    const std::vector<uint32_t> two{2000, 2100};
    const mqb::prefill::Plan p = plan_of({{.request = 0, .pos = 0, .n = 2160, .snaps = two}}, joined(2, 4096), r);
    CHECK_EQ(p.chunks.size(), 2u);
    CHECK_EQ(p.chunks[0].rows, 2000u);
    CHECK_EQ(p.chunks[1].parts.size(), 2u);
  }
  // the snapshot points: the engines' one rule
  for (const uint32_t stride : {2048u, 4096u})
    for (const uint32_t tail : {0u, 2048u}) {
      const mqb::prefill::Facts f{.grid = 64, .block = 2048, .stride = stride, .tail = tail, .margin = 8};
      for (const uint32_t end : {7u, 64u, 960u, 2048u, 2056u, 5000u, 9076u, 32768u})
        for (uint32_t pos = 0; pos < end; pos += 37)
          CHECK_EQ(mqb::prefill::next_point(f, pos, end), uint32_t(mqb::prefill::prefill_snapshot_point(pos, end, stride, 2048,
              tail)));
    }
  // ... with no stride of its own: the rows in flight, in whole blocks
  for (const uint32_t lanes : {1u, 2u, 4u})
    for (const uint32_t rows : {1024u, 2048u, 4096u}) {
      mqb::prefill::Cut c = apart(lanes, rows);
      c.stride = 0, c.tail = 1;
      const mqb::prefill::Facts f = mqb::prefill::facts(c, {.rows = rows});
      const uint32_t stride = mqb::prefill::prefill_hook_stride(lanes * rows, 2048, true);
      for (const uint32_t end : {960u, 5000u, 32768u})
        for (uint32_t pos = 0; pos < end; pos += 37)
          CHECK_EQ(mqb::prefill::next_point(f, pos, end), uint32_t(mqb::prefill::prefill_snapshot_point(pos, end, stride, 2048, 1)));
    }
  // what a call may not be
  const std::vector<mqb::prefill::RunAt> twice{{.request = 0, .n = 1}, {.request = 0, .n = 1}};
  CHECK(!mqb::prefill::refused({twice, mqb::prefill::Pass::L0, 2, room, 0, 0, 100}, apart(2, 2048)).empty());
}

void walks(uint32_t cards) {
  const mqb::prefill::Room room{.rows = 2048, .requests = 8, .image = true};
  const std::vector<uint32_t> ids(3000, 7);
  const std::vector<uint32_t> snap{2048};
  {   // chunks apart: the order, the taps, the snapshot behind the walk, the head
    Copy c(cards, 2, room);
    c.taps = 512;
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    std::vector<uint32_t> stored;
    const mqb::prefill::Run run{.request = 3, .ids = ids, .last = true, .snaps = snap};
    const mqb::prefill::Read r = x.read({.runs = {&run, 1}, .stored = [&](uint32_t q, uint32_t at) {
                                  CHECK_EQ(q, 3u);
                                  stored.push_back(at);
                                }});
    CHECK(!r.lost);
    CHECK_EQ(r.rows.at(0), 3000u);
    CHECK_EQ(stored.size(), 1u);
    CHECK_EQ(stored[0], 2048u);
    CHECK_EQ(c.count("unit"), size_t(2 * kUnits * cards));
    CHECK_EQ(c.emptied.size(), 1u);          // the rows before the window are left out
    CHECK_EQ(c.tapped, 2 * 512u);   // the window before the point and the one before the end
    // the chunks take turns, each unit behind the same one of the chunk before; its taps follow its last unit; what the
    // host does for a chunk follows the walk's end
    for (uint32_t u = 0; u < kUnits; ++u)
      CHECK(c.where("c0 unit 0.0 " + std::to_string(u)) < c.where("c0 unit 0.1 " + std::to_string(u)));
    CHECK(c.where("c0 unit 0.1 0") < c.where("c0 unit 0.0 2"));
    CHECK(c.where("c0 unit 0.1 2") < c.where("c0 taps 1536"));
    CHECK(c.where("c0 taps 1536") < c.where("c0 landed 0.1"));
    CHECK(c.where("c0 image free") < c.where("c0 unit 0.0 0"));   // before a chunk writes over a request's state
    CHECK_EQ(c.count("image free"), size_t(2 * cards));   // asked for every chunk
    CHECK(c.where("c0 landed 0.1") < c.where("c0 walked 0 2"));
    CHECK(c.where("c0 walked 0 2") < c.where("c0 end"));
    CHECK_EQ(x.head(3), 1003u);
    CHECK_EQ(c.count("head 3"), size_t(cards));
    bool again = false;
    try {
      x.head(3);
    } catch (const std::logic_error&) {
      again = true;
    }
    CHECK(again);
  }
  {   // units a model can cut: the walk takes the cut where it is faster, and the same call has the same order
    Copy c(cards, 2, room);
    for (Units& u : c.us) u.cuts = true;
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    const mqb::prefill::Run run{.request = 0, .ids = ids};
    std::vector<std::string> first;
    for (const bool again : {false, true}) {
      c.log.clear();
      CHECK_EQ(x.read({.runs = {&run, 1}}).rows.at(0), 3000u);
      for (const mqb::prefill::Chunk& ch : x.last_plan().chunks) CHECK(ch.cuts == mqb::prefill::Cuts::All);
      CHECK_EQ(c.count("unit"), size_t(2 * 12 * cards));
      if (!again) first = c.log;
    }
    CHECK(c.log == first);
    const mqb::prefill::Run alone{.request = 0, .ids = {ids.data(), 64}};   // one chunk has nobody to wait beside
    x.read({.runs = {&alone, 1}});
    CHECK(x.last_plan().chunks[0].cuts == mqb::prefill::Cuts::None);
  }
  {   // tails behind every chunk's units, the taps behind the tails
    Copy c(cards, 2, room);
    c.taps = 4096;
    for (Units& u : c.us) u.tailed = true;
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    const mqb::prefill::Run run{.request = 0, .ids = ids};
    x.read({.runs = {&run, 1}});
    CHECK(c.where("c0 unit 0.1 2") < c.where("c0 tail 0.0"));
    CHECK(c.where("c0 tail 0.0") < c.where("c0 tail 0.1"));
    CHECK(c.where("c0 tail 0.1") < c.where("c0 taps 0"));
    CHECK(c.emptied.empty());
  }
  {   // joined chunks: the host's step for a chunk beside the next one; a stop ends the call behind the chunks begun
    Copy c(cards, 2, room);
    c.taps = 4096;
    mqb::prefill::Cut cut = joined(2, 2048);
    cut.rows = {{0, 512}};
    mqb::prefill::XMXCaesar x(c, cut, whole, mqb::prefill::Pass::L0);
    const std::vector<uint32_t> points{512, 1024, 1536};
    std::vector<uint32_t> stored;
    uint32_t asked = 0;
    const mqb::prefill::Run run{.request = 0, .ids = ids, .last = true, .snaps = points};
    const mqb::prefill::Read r = x.read({.runs = {&run, 1},
                                .stored = [&](uint32_t, uint32_t at) { stored.push_back(at); },
                                .stop = [&] { return ++asked == 3; }});
    CHECK(!r.lost);
    CHECK_EQ(stored.size(), 3u);
    for (uint32_t k = 0; k < cards; ++k) {   // a drafter's rows are in before the chunk ends, whose saves read them
      const std::string card = "c" + std::to_string(k);
      CHECK(c.where(card + " unit 0.0 2") < c.where(card + " taps 0 "));
      CHECK(c.where(card + " taps 0 ") < c.where(card + " done"));
    }
    CHECK(c.where("c0 unit 0.1 0") < c.where("c0 landed 0.0"));   // chunk 1 has begun ...
    CHECK(c.where("c0 landed 0.0") < c.where("c0 unit 0.1 2"));   // ... and its last unit follows the host's step
    CHECK(r.rows.at(0) >= 1536 && r.rows.at(0) < 3000 && r.rows.at(0) % 512 == 0);
    CHECK_EQ(c.count("unit 0.5"), 0u);
    CHECK_EQ(c.count("end"), size_t(cards));
    bool none = false;
    try {
      x.head(0);
    } catch (const std::logic_error&) {
      none = true;
    }
    CHECK(none);   // a call that was stopped has no head
  }
  {   // a unit that throws: the requests are lost, what was staged is dropped, the lists are let go
    Copy c(cards, 2, room);
    c.us.back().throw_at = 2;
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    const mqb::prefill::Run runs[] = {{.request = 0, .ids = ids}, {.request = 5, .ids = {ids.data(), 100}}};
    bool threw = false;
    try {
      x.read({.runs = runs});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK_EQ(c.lost.size(), 2u);
    CHECK_EQ(c.count("dropped"), size_t(cards));
    CHECK_EQ(c.count("end"), 0u);
    CHECK(c.wires.released >= 1);
  }
  {   // lists that do not end within the bound
    Copy c(cards, 2, room);
    c.wires.hang = true;
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    const mqb::prefill::Run run{.request = 1, .ids = ids};
    bool threw = false;
    try {
      x.read({.runs = {&run, 1}});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    CHECK_EQ(c.lost.size(), 1u);
  }
  // A call that fails outside its walk, on the first card or the last: `call` throws, or leaves lists that do not end.
  // What was staged is let go once on every card that began, with no list running over it, and the next call is whole.
  for (const std::string call : {"begin", "end", "head"})
    for (const uint32_t card : {0u, cards - 1})
      for (const bool hang : {false, true}) {
        if (hang && call == "begin") continue;   // it appends nothing
        Copy c(cards, 2, room);
        c.taps = 512;
        c.us[card].throw_in = call;
        if (hang) c.us[card].hang = &c.wires.hang;
        mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
        const mqb::prefill::Run runs[] = {{.request = 0, .ids = ids, .last = true}, {.request = 5, .ids = {ids.data(), 100}}};
        std::string said;
        try {
          x.read({.runs = runs});
          x.head(0);
        } catch (const std::runtime_error& e) {
          said = e.what();
        }
        CHECK(!said.empty());
        // a call the first card refuses leaves the requests and their drafters as they were; a head fails its own alone
        const bool refused = call == "begin" && card == 0;
        CHECK_EQ(c.lost.size(), size_t(refused ? 0 : call == "head" ? 1 : 2));
        CHECK_EQ(c.emptied.size(), size_t(call == "begin" ? 0 : 1));
        CHECK_EQ(c.count("dropped"), size_t(call == "begin" ? card + 1 : call == "end" ? cards : 0));
        CHECK(call == "begin" || c.wires.released == 1);
        CHECK(!c.wires.hang);
        c.us[card].throw_in.clear();
        c.log.clear();
        CHECK_EQ(x.read({.runs = runs}).rows.at(0), 3000u);
        CHECK_EQ(x.head(0), 1000u);
        CHECK_EQ(c.count("dropped"), 0u);
      }
  {   // lists that nothing lets go on: what was staged stays until they have ended, before the next call
    Copy c(cards, 2, room);
    c.us[0].throw_in = "end", c.us[0].hang = &c.wires.hang;
    c.wires.stuck = true;
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    const mqb::prefill::Run run{.request = 1, .ids = ids};
    for (uint32_t calls = 1; calls <= 2; ++calls) {   // the second is refused by the lists of the first
      bool threw = false;
      try {
        x.read({.runs = {&run, 1}});
      } catch (const std::runtime_error&) {
        threw = true;
      }
      CHECK(threw);
      CHECK_EQ(c.lost.size(), 1u);
      CHECK_EQ(c.count("dropped"), 0u);
      CHECK_EQ(c.count("begin"), size_t(cards));
    }
    c.us[0].throw_in.clear();
    c.wires.stuck = false;
    CHECK_EQ(x.read({.runs = {&run, 1}}).rows.at(0), 3000u);
    CHECK_EQ(c.count("dropped"), size_t(cards));
  }
  {   // a walk a test stops part way: the requests are lost, and the next call is whole
    Copy c(cards, 2, room);
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    x.stop_next({.parts = 2 * cards + 1});
    const mqb::prefill::Run run{.request = 1, .ids = ids};
    bool lost = false;
    try {
      lost = x.read({.runs = {&run, 1}}).lost;
    } catch (const std::exception&) {
      lost = true;
    }
    CHECK(lost);
    CHECK_EQ(c.lost.size(), 1u);
    const mqb::prefill::Read r = x.read({.runs = {&run, 1}});
    CHECK(!r.lost);
    CHECK_EQ(r.rows.at(0), 3000u);
  }
  {   // ids outside the vocabulary and a prompt that ends in an image are refused, and nothing is touched
    Copy c(cards, 2, room);
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    const auto says = [&](const mqb::prefill::Run& run) {
      try {
        x.read({.runs = {&run, 1}});
      } catch (const mqb::prefill::Refused& e) {
        CHECK(c.log.empty() && c.lost.empty());
        CHECK(e.by == mqb::prefill::Refused::By::Ids && e.request == run.request);
        return std::string(e.what());
      }
      c.log.clear();
      return std::string();
    };
    std::vector<uint32_t> bad(ids.begin(), ids.begin() + 100);
    bad[70] = 5000;
    CHECK(says({.request = 0, .ids = bad, .last = true}).find("id 5000 at position 70 is outside the vocabulary of 5000") !=
          std::string::npos);
    CHECK(says({.request = 0, .ids = std::span(bad).first(70)}).empty());
    // image rows [40, 60), their positions a 5 x 4 image's, text behind them
    mqb::media_tower::Placed m;
    m.files.push_back({40, {.bf16 = std::make_shared<const std::vector<uint16_t>>(20 * 8)}});
    for (uint32_t t = 0; t < 60; ++t) m.pos.push_back(t < 40 ? std::array{t, t, t} : std::array{40u, 40 + (t - 40) / 4, 40 + (t - 40) % 4});
    m.shift = 45 - 60;
    c.images = &m;
    const std::span text(ids);
    for (const uint32_t n : {41u, 50u, 59u, 60u})
      CHECK(says({.request = 1, .ids = text.first(n), .last = true}).find("ends inside an image or right behind it") !=
            std::string::npos);
    for (const uint32_t n : {40u, 61u, 64u, 90u}) CHECK(says({.request = 1, .ids = text.first(n), .last = true}).empty());
    CHECK(says({.request = 1, .ids = text.first(50)}).empty());                 // a call may end there, the prompt goes on
    CHECK(says({.request = 0, .ids = text.first(50), .last = true}).empty());   // another request has no image
    CHECK(x.refused(text.first(50), &m) == "the prompt ends inside an image or right behind it: end it with text");
    CHECK(x.refused(text.first(61), &m).empty() && x.refused(text.first(50), nullptr).empty());
  }
  {   // rows in sets and rows handed back: runs side by side in one chunk, each its own rows, the head's by the cards
    mqb::prefill::Room r = room;
    r.sets = r.reads = true;
    Copy c(cards, 1, r);
    for (uint32_t i = 0; cards > 1 && i < cards; ++i) c.us[i].first = 5000 / cards * i, c.us[i].held = 5000 / cards;
    mqb::prefill::Cut cut = apart(1, 2048);
    cut.even = 0;
    mqb::prefill::XMXCaesar x(c, cut, whole, mqb::prefill::Pass::L0);
    CHECK(x.facts().sets && x.facts().reads && x.facts().whole_rows == 2048);
    std::vector<int32_t> sets(500, -1);   // a state of 200 rows and two questions
    std::fill(sets.begin() + 200, sets.begin() + 350, 4);
    std::fill(sets.begin() + 350, sets.end(), 0);
    const std::vector<uint32_t> slots{349, 499, 0}, some{4999, 0, 2500, 7};
    const std::vector<std::span<const uint32_t>> asked{some, {}};
    const std::span text(ids);
    const mqb::prefill::Run runs[] = {
        {.request = 0, .ids = text.first(500), .last = true, .sets = sets, .reads = {.hidden = slots}},
        {.request = 1, .ids = text.first(300), .last = true},
        {.request = 2, .ids = text.first(1700), .last = true,
         .reads = {.head = std::span(slots).first(2), .head_ids = asked, .prefix = 3}}};
    const mqb::prefill::Read out = x.read({.runs = runs});
    CHECK_EQ(x.last_plan().chunks.size(), 2u);   // the third run fits no more: it is not cut, it goes whole
    CHECK_EQ(x.last_plan().chunks[0].parts.size(), 2u);
    CHECK_EQ(x.last_plan().chunks[1].rows, 1700u);
    CHECK_EQ(c.count("read"), size_t(2 * cards));
    CHECK(c.where("c0 unit 0.0 2") < c.where("c0 read 0.0 0 500") && c.where("c0 read 0.0") < c.where("c0 walked 0"));
    CHECK_EQ(out.reads.size(), 3u);
    CHECK_EQ(out.reads[0].hidden.size(), slots.size() * Units::kHidden);
    for (size_t i = 0; i < slots.size(); ++i)
      for (uint32_t k = 0; k < Units::kHidden; ++k)
        CHECK_EQ(out.reads[0].hidden[i * Units::kHidden + k], Units::hidden_of(0, slots[i], k));
    CHECK(out.reads[0].logits.empty() && out.reads[0].prefix.empty());
    CHECK(out.reads[1].hidden.empty() && out.reads[1].logits.empty() && out.reads[1].prefix.empty());
    CHECK_EQ(out.reads[2].prefix.size(), size_t(3 * Units::kHidden));
    CHECK_EQ(out.reads[2].prefix.back(), Units::hidden_of(2, 2, Units::kHidden - 1));
    CHECK_EQ(out.reads[2].logits.size(), some.size() + Units::kVocab);
    for (size_t j = 0; j < some.size(); ++j) CHECK_EQ(out.reads[2].logits[j], Units::logit_of(349, some[j]));
    for (uint32_t id = 0; id < Units::kVocab; ++id) CHECK_EQ(out.reads[2].logits[some.size() + id], Units::logit_of(499, id));
    // a call that stops before a run: it hands nothing back
    const mqb::prefill::Read cut_off = x.read({.runs = runs, .stop = [] { return true; }});
    CHECK(cut_off.rows[2] == 0 && cut_off.reads[2].logits.empty() && !cut_off.reads[0].hidden.empty());
    // what a run may not ask, before anything is touched
    c.log.clear();
    const auto says = [&](mqb::prefill::Run run, const std::string& why) {
      run.request = 5;
      try {
        x.read({.runs = {&run, 1}});
      } catch (const std::exception& e) {   // a run's fault is Refused, the caller's std::invalid_argument
        CHECK(c.log.empty() && c.lost.empty());
        if (std::string(e.what()).find(why) == std::string::npos) std::fprintf(stderr, "%s\n", e.what()), std::exit(1);
        return;
      }
      std::fprintf(stderr, "not refused: %s\n", why.c_str());
      std::exit(1);
    };
    const std::vector<uint32_t> far{500}, outside{5000};
    const std::vector<std::span<const uint32_t>> wrong{outside};
    std::vector<int32_t> torn = sets, late = sets, none = sets;
    torn[499] = 4, late[499] = -1, none[0] = -2;
    const std::span five = text.first(500);
    says({.ids = five, .sets = std::span(sets).first(499)}, "500 rows and the sets of 499");
    says({.ids = five, .sets = torn}, "the rows of set 4 are not one run");
    says({.ids = five, .sets = late}, "row 499 of the state lies behind a set's rows");
    says({.ids = five, .sets = none}, "row 0 has no set");
    says({.ids = five, .reads = {.hidden = far}}, "row 500 is asked of 500 rows");
    says({.ids = five, .reads = {.head = far}}, "row 500 is asked of 500 rows");
    says({.ids = five, .reads = {.prefix = 501}}, "the first 501 rows are asked of 500");
    says({.ids = five, .reads = {.head = std::span(slots).first(1), .head_ids = asked}}, "1 rows through the head and the ids of 2");
    says({.ids = five, .reads = {.head = std::span(slots).first(1), .head_ids = wrong}}, "id 5000 is asked");
    says({.ids = text.first(2049), .reads = {.prefix = 1}}, "2049 rows are read in one chunk, which holds 2048");
    const std::vector<uint32_t> point{64};
    says({.ids = five, .snaps = point, .reads = {.prefix = 1}}, "has snapshot points");
    // a model without them
    Copy plain(cards, 1, room);
    mqb::prefill::XMXCaesar y(plain, cut, whole, mqb::prefill::Pass::L0);
    for (const bool by_sets : {true, false}) {
      const mqb::prefill::Run run{.request = 0, .ids = five, .sets = by_sets ? std::span<const int32_t>(sets) : std::span<const int32_t>(),
                         .reads = {.prefix = by_sets ? 0u : 1u}};
      bool refused = false;
      try {
        y.read({.runs = {&run, 1}});
      } catch (const mqb::prefill::Refused&) {
        refused = true;
      }
      CHECK(refused && plain.log.empty());
    }
  }
  {   // the start's calls: none where nothing is split
    Copy c(cards, 2, room);
    mqb::prefill::XMXCaesar x(c, apart(2, 2048), whole, mqb::prefill::Pass::L0);
    CHECK(x.warm_calls().empty());
    CHECK(c.log.empty());
  }
  if (cards > 1) {   // else the shortest whose chunk is split, two in flight where one is not yet, two requests in one
    Copy c(cards, 2, room);
    mqb::prefill::Cut cut = apart(2, 2048);
    cut.even_from = 4096;
    mqb::prefill::XMXCaesar x(c, cut, [cards](uint32_t rows, uint32_t) {
      return S(cards, S::Rule{.min_rows = 1025, .step = 64}, rows);
    }, mqb::prefill::Pass::L0);
    const std::vector<mqb::prefill::XMXCaesar::WarmCall> calls = x.warm_calls();
    CHECK_EQ(calls.size(), room.requests > 1 ? 3u : 2u);
    CHECK(calls[0].requests == 1 && calls[0].rows == 1025);
    CHECK(calls[1].requests == 1 && calls[1].rows == 2048 + 1025);
    if (calls.size() == 3) CHECK(calls[2].requests == 2 && calls[2].rows == 1025);
    constexpr std::array<uint32_t, 2> requests{1, 0};
    for (const auto& call : calls) {
      c.log.clear();
      x.warm(std::span(requests).first(call.requests), call.rows);
      CHECK_EQ(c.count("head"), size_t(cards) * call.requests);   // their first ids are read too
      uint32_t rows = 0;
      for (const mqb::prefill::Chunk& ch : x.last_plan().chunks) rows += ch.rows;
      CHECK_EQ(rows, call.rows);
    }
  }
}

}  // namespace

int main() {
  plans();
  for (const uint32_t cards : {1u, 2u, 4u}) walks(cards);
  std::puts("xmx_caesar_test: ok");
  return 0;
}
