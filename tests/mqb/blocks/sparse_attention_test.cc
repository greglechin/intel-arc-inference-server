// The attention over chosen keys (mqb/blocks/sparse_attention.h) on the stand-in driver, its kernels in host code: keys
// that stand for four positions and for one, a selection in two launches and in one.
//   - a chunk's scores in turns, for a room of fewer rows than the chunk's, choose what one turn chooses, each turn under
//     its own words and over the groups its last row sees; the same where each row keeps a weight a head behind its queries
//   - a step's rows by partial sums and their fold give what the chunk's walk gives for the same lists; the gate is there
//     or not, and what a model puts behind a launch's arguments arrives at the launch it is asked for
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/small_family/small_kernels.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/sparse_attention.h"

namespace {
using namespace mqb::blocks;
using small::get;
using small::put;

constexpr uint32_t kHeads = 2, kMost = 3, kLanes = 16, kStride = 64, kRows = 24, kPast = 40, kBehind = 0x51AB;
struct Words {
  uint32_t pos = 0, rows = 0;
};
using List = std::array<uint32_t, kMost + 1>;   // how many, then the groups in rising order
uint32_t group = 4;                              // of the kernels: the positions behind one key
bool weighed = false;                            // ... and a weight a head behind a row's queries
uint32_t pitch() { return weighed ? 2 * kHeads : kHeads; }   // the words of a row's queries
uint32_t word(const uint8_t* p, size_t i) { return get<uint32_t>(p + 4 * i); }
void set(uint8_t* p, size_t i, uint32_t v) { put(p + 4 * i, v); }
uint32_t mixed(uint32_t v) { return (v ^ v >> 15) * 0x27D4EB2Fu; }

// prep(words, rows, weights, rope, queries, open group, keys): a query a head; a group's key the sum of its rows
bool prep(const ze_null::Launch& l) {
  const auto w = get<Words>(l.ptr(0));
  for (uint32_t r = 0; r < w.rows; ++r) {
    const uint32_t x = word(l.ptr(1), r) + word(l.ptr(2), 0), g = (w.pos + r) / group;
    for (uint32_t h = 0; h < pitch(); ++h) set(l.ptr(4), size_t(r) * pitch() + h, mixed(x + h));
    uint32_t sum = x;
    if (l.ptr(5)) {
      if ((w.pos + r) % group) sum += word(l.ptr(5), 0);
      set(l.ptr(5), 0, sum);
    }
    if ((w.pos + r) % group == group - 1) set(l.ptr(6), g, sum);
  }
  return true;
}
std::vector<std::array<uint32_t, 3>> scored;   // each launch: its first row's position, its rows, its work-groups
// score(words, queries, keys, scores, stride, [behind])
bool score(const ze_null::Launch& l) {
  const auto w = get<Words>(l.ptr(0));
  const uint32_t stride = l.value<uint32_t>(4);
  scored.push_back({w.pos, w.rows, l.groups[0]});
  CHECK_EQ(l.value<uint32_t>(5), kBehind);
  for (uint32_t r = 0; r < w.rows; ++r)
    for (uint32_t g = 0; g < (w.pos + r + 1) / group; ++g) {
      CHECK(g < l.groups[0] * kLanes && g < stride);
      uint32_t s = 0;
      for (uint32_t h = 0; h < kHeads; ++h) {
        const uint8_t* const q = l.ptr(1) + size_t(r) * pitch() * 4;
        s = std::max(s, mixed(word(q, h) ^ word(l.ptr(2), g)) ^ (weighed ? word(q, kHeads + h) : 0));
      }
      set(l.ptr(3), size_t(r) * stride + g, s);
    }
  return true;
}
List best_of(const uint8_t* scores, uint32_t groups) {
  std::vector<uint32_t> ids(groups);
  for (uint32_t g = 0; g < groups; ++g) ids[g] = g;
  std::ranges::stable_sort(ids, [&](uint32_t a, uint32_t b) { return word(scores, a) > word(scores, b); });
  ids.resize(std::min(groups, kMost));
  std::ranges::sort(ids);
  List out{uint32_t(ids.size())};
  std::ranges::copy(ids, out.begin() + 1);
  return out;
}
// pick(words, scores, stride, lists, diag); in two launches cand(words, scores, stride, best), then pick(..., best, lists,
// diag), which reads the lists that the first has left
bool choose(const ze_null::Launch& l, uint32_t to) {
  const auto w = get<Words>(l.ptr(0));
  for (uint32_t r = 0; r < w.rows; ++r)
    put(l.ptr(to) + r * sizeof(List), best_of(l.ptr(1) + size_t(r) * l.value<uint32_t>(2) * 4, (w.pos + r + 1) / group));
  return true;
}
bool pick_best(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < get<Words>(l.ptr(0)).rows; ++r)
    put(l.ptr(4) + r * sizeof(List), get<List>(l.ptr(3) + r * sizeof(List)));
  return true;
}
uint32_t read_row(uint32_t q, const uint8_t* k, const uint8_t* v, const List& list) {
  uint32_t sum = 0;
  for (uint32_t i = 0; i < list[0]; ++i)
    for (uint32_t p = list[1 + i] * group; p < (list[1 + i] + 1) * group; ++p) sum += (q ^ word(k, p)) * word(v, p);
  return sum;
}
// read(words, queries, k, v, lists, parts, [behind]), fold(words, parts, gate, lists, out)
bool read(const ze_null::Launch& l) {
  CHECK_EQ(l.value<uint32_t>(6), kBehind);
  for (uint32_t r = 0; r < get<Words>(l.ptr(0)).rows; ++r)
    set(l.ptr(5), r, read_row(word(l.ptr(1), r), l.ptr(2), l.ptr(3), get<List>(l.ptr(4) + r * sizeof(List))));
  return true;
}
bool fold(const ze_null::Launch& l) {
  for (uint32_t r = 0; r < get<Words>(l.ptr(0)).rows; ++r)
    set(l.ptr(4), r, word(l.ptr(1), r) * (l.ptr(2) ? word(l.ptr(2), r) : 1));
  return true;
}
// walk(queries, k, v, lists, out, first row, pitch, [behind])
bool walk(const ze_null::Launch& l) {
  const uint32_t first = l.value<uint32_t>(5);
  CHECK(l.value<uint32_t>(6) == kRows && l.value<uint32_t>(7) == kBehind);
  for (uint32_t r = first; r < first + l.groups[0]; ++r)
    set(l.ptr(4), r, read_row(word(l.ptr(0), r), l.ptr(1), l.ptr(2), get<List>(l.ptr(3) + r * sizeof(List))));
  return true;
}

struct Bench {
  l0::Context ctx{0};
  std::shared_ptr<l0::Module> module = ctx.module(small::module_file());
  l0::CmdList list = l0::CmdList::immediate(ctx);
  std::map<std::string, l0::Kernel> kernels;
  std::map<std::string, std::unique_ptr<l0::Mem>> mem;
  uint8_t* at(const std::string& name, size_t words = 4096) {
    auto& m = mem[name];
    if (!m) m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, words * 4);
    return m->as<uint8_t>();
  }
  auto kernel() {
    return [this](const std::string&, const char* entry) -> l0::Kernel& {
      return kernels.try_emplace(entry, module->kernel(entry)).first->second;
    };
  }
  Launch launch() { return {list}; }
};

void test(Bench& b, uint32_t of, bool in_two, bool weights) {
  group = of;
  weighed = weights;
  const SparseShape shape{.heads = kHeads, .width = 1, .group = of, .most = kMost, .list_bytes = sizeof(List),
                          .q_bytes = weights ? size_t(pitch()) * 4 : 0};
  const auto bind = [](const char* entry, uint32_t x = 1, uint32_t y = 1) { return Binding{.entry = entry, .lanes = kLanes, .x = x, .y = y}; };
  SparseAttention s{.select = {.prep = bind("sp_prep"), .score = bind("sp_score"), .pick = bind(in_two ? "sp_pick_best" : "sp_pick")},
                    .read = bind("sp_read"), .fold = bind("sp_fold")};
  if (in_two) s.select.cand = {.binary = "sp", .entry = "sp_cand", .lanes = kLanes};
  const SparseMore more = [](SparsePart part, ArgList& a) {
    if (part == SparsePart::Score || part == SparsePart::Read) a.num(kBehind);
  };
  // the keys and values of every position, the index over the first kPast, then over a chunk of kRows behind them
  for (uint32_t i = 0; i < kPast + kRows; ++i)
    set(b.at("x"), i, small::embed(i * 7 + of)), set(b.at("k"), i, small::embed(i + 100)), set(b.at("v"), i, small::embed(i + 300));
  for (uint32_t r = 0; r < kRows; ++r) set(b.at("q"), r, small::embed(r + 500)), set(b.at("gate"), r, 2 * r + 3);
  set(b.at("weights"), 0, 17);
  const SparseKeys keys{b.at("keys"), of == 1 ? nullptr : b.at("open")};
  SparseRoom room{.q = b.at("iq"), .scores = b.at("scores"), .stride = kStride, .best = b.at("best"), .diag = b.at("diag")};
  const Words past{0, kPast}, chunk{kPast, kRows};
  put(b.at("w0"), past), put(b.at("w1"), chunk);
  s.prep(b.kernel(), b.launch(), b.at("w0"), b.at("x"), b.at("weights"), nullptr, keys, room, more);
  s.prep(b.kernel(), b.launch(), b.at("w1"), b.at("x") + 4 * kPast, b.at("weights"), nullptr, keys, room, more);

  uint32_t turns = 0;
  const auto lists = [&](const char* to, uint32_t room_rows) {
    scored.clear();
    turns = 0;
    room.list = b.at(to);
    s.chunk(b.kernel(), b.launch(), shape, kPast, kRows, room_rows, 4, keys, room, more,
            [&](uint32_t pos, uint32_t rows) -> const void* {
              uint8_t* const w = b.at("turn" + std::to_string(turns++));
              put(w, Words{pos, rows});
              return w;
            },
            [](auto&& launch) { launch(); });
    std::vector<List> out(kRows);
    for (uint32_t r = 0; r < kRows; ++r) out[r] = get<List>(b.at(to) + r * sizeof(List));
    return out;
  };
  const std::vector<List> whole = lists("lists", kStride);
  CHECK(turns == 1 && scored.size() == 1);
  CHECK(scored[0] == (std::array{kPast, kRows, ((kPast + kRows) / of + kLanes - 1) / kLanes}));
  for (uint32_t r = 0; r < kRows; ++r) CHECK_EQ(whole[r][0], kMost);
  CHECK(lists("parts", 11) == whole);   // whole work-groups of four rows: 8, 8, 8
  CHECK(turns == 3 && scored[0][1] == 8 && scored[2] == (std::array{kPast + 16, 8u, ((kPast + kRows) / of + kLanes - 1) / kLanes}));
  CHECK(lists("singles", 2) == whole);   // not one work-group: a row at a time
  CHECK_EQ(turns, kRows);

  // read: a step's launches and a chunk's
  const CacheRows cache{b.at("k"), b.at("v")};
  for (const bool gated : {false, true}) {
    s.attend(b.kernel(), b.launch(), b.at("w1"), b.at("q"), gated ? b.at("gate") : nullptr, cache, b.at("lists"), b.at("sums"),
             b.at("out"), more);
    SparseAttention w;
    w.read = bind("sp_walk", 10);
    w.walk(b.kernel(), b.launch(), b.at("q"), nullptr, cache, b.at("lists"), b.at("walked"), 0, kRows, more);
    w.read.x = kRows - 10;
    w.walk(b.kernel(), b.launch(), b.at("q"), nullptr, cache, b.at("lists"), b.at("walked"), 10, kRows, more);
    for (uint32_t r = 0; r < kRows; ++r)
      CHECK_EQ(word(b.at("out"), r), word(b.at("walked"), r) * (gated ? word(b.at("gate"), r) : 1));
  }
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::cards(1);
  ze_null::whole(true);
  ze_null::kernel("sp_prep", prep);
  ze_null::kernel("sp_score", score);
  ze_null::kernel("sp_cand", [](const ze_null::Launch& l) { return choose(l, 3); });
  ze_null::kernel("sp_pick", [](const ze_null::Launch& l) { return choose(l, 3); });
  ze_null::kernel("sp_pick_best", pick_best);
  ze_null::kernel("sp_read", read);
  ze_null::kernel("sp_fold", fold);
  ze_null::kernel("sp_walk", walk);
  Bench b;
  for (const uint32_t of : {4u, 1u})
    for (const bool in_two : {false, true})
      for (const bool weights : {false, true}) test(b, of, in_two, weights);
  std::printf("sparse_attention_test: keys of 4 positions and of 1, scores in 1, 3 and %u turns OK\n", kRows);
  return 0;
}
