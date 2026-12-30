// The rows of a model that a block drafter reads (mqb/speculation/tapped_rows.h), as every model with such a drafter states them:
// the cut of its settings on one card and two at both prompt passes, what its units answer of a chunk, 1 to 16 requests.
//   1. Every call that is planned fits the staging: runs of many lengths, with and without snapshot points, deep in a
//      conversation and from its start.
//   2. No staged row lies where one of another chunk in flight does, and each part's are where the drafter's launches look.
//   3. The staging is no larger than the drafter's window asks for, and a step's rows are where the tap launches of both
//      layouts write them.
// Host only.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "model/settings.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/prefill_chunks.h"
#include "mqb/speculation/tapped_rows.h"

namespace {
using mqb::prefill::Pass;
using mqb::prefill::Room;
using mqb::speculation::TappedPrompts;
using mqb::speculation::TappedSteps;
using mqb::speculation::TapRows;
constexpr uint32_t kWindow = 2048, kLen = 1u << 20;

struct Model {
  const char* name;
  const model::Settings& settings;
  std::vector<uint32_t> widths;                       // the prompt scratch's rows
  Room (*room)(uint32_t rows, uint32_t requests, uint32_t lanes);
  bool every_row = false;
};
const std::vector<Model> kModels{
    {"Muse Glimmer 1.5", model::kMuse15, {4096}, [](uint32_t rows, uint32_t n, uint32_t) {
       return Room{.rows = rows, .requests = n, .image = true,
                   .image_tail = mqb::prefill::kRestoreGrid + mqb::prefill::kGridMargin};
     }},
    {"Qwen4-35B-A3B", model::kQwen4, {2048, 4096, 8192, 16384}, [](uint32_t rows, uint32_t n, uint32_t) {
       return Room{.rows = rows, .requests = n, .image = true, .images = 4};
     }},
    {"Qwen3.8-Flash-Next", model::kFlashNext, {2048, 4096, 8192, 16384}, [](uint32_t rows, uint32_t n, uint32_t) {
       return Room{.rows = rows, .requests = n, .image = true, .images = 4};
     }},
    {"Qwen3.8-27B", model::kQwen38, {2048, 4096, 8192, 16384}, [](uint32_t rows, uint32_t n, uint32_t) {
       return Room{.rows = rows, .requests = n, .image = true, .images = n + 2};
     }},
    {"Inkling 2 Mini", model::kInkling2, {4096, 16384}, [](uint32_t rows, uint32_t n, uint32_t lanes) {
       return Room{.rows = rows, .requests = n, .image = true, .image_tail = 0, .images = std::max(lanes, 2u)};
     }, true},
};

// A call of `runs` requests with up to three snapshot points each.
void check_call(const TappedPrompts::Facts& f, uint32_t cards, Pass pass, uint32_t runs, std::mt19937& rng) {
  std::vector<std::vector<uint32_t>> snaps(runs);
  std::vector<mqb::prefill::RunAt> at;
  for (uint32_t k = 0; k < runs; ++k) {
    static constexpr uint32_t kRows[]{1, 9, 71, 72, 73, 640, 2047, 2048, 2119, 2120, 2121, 4096, 6200, 9000, 16384, 40000};
    static constexpr uint32_t kFrom[]{0, 0, 64, 2048, 70016, kLen / 2};
    const uint32_t n = kRows[rng() % std::size(kRows)], pos = kFrom[rng() % std::size(kFrom)];
    for (const uint32_t back : {n / 2, 4096u, 72u, 9u})
      if (back != 0 && back < n && rng() % 2) snaps[k].push_back(pos + n - back);
    std::ranges::sort(snaps[k]);
    snaps[k].erase(std::ranges::unique(snaps[k]).begin(), snaps[k].end());
    at.push_back({.request = k, .pos = pos, .n = n, .reach = pos + n + (rng() % 2 ? 100 : 0), .to_read = n,
                  .last = rng() % 2 == 0, .snaps = snaps[k]});
  }
  const mqb::prefill::PlanAsk ask{at, pass, cards, f.room, 0, f.window, kLen};
  CHECK(mqb::prefill::refused(ask, f.cut).empty());
  const mqb::prefill::Plan plan =
      mqb::prefill::plan(ask, f.cut, [&](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(cards, rows); });
  const std::vector<uint32_t> row = TappedPrompts::places(f, plan);   // throws where they do not fit
  CHECK_EQ(row.size(), plan.parts.size());
  const uint32_t memories = TappedPrompts::memories(f), lanes = std::max(f.cut.lanes, 1u);
  for (const mqb::prefill::Walk& w : plan.walks)
    for (uint32_t c = 0; c < w.chunks; ++c) {
      // the chunks in flight beside this one that share its memory, and it
      std::vector<bool> taken(TappedPrompts::most_rows(f), false);
      for (uint32_t b = c + 1 >= lanes ? c + 1 - lanes : 0; b <= c; ++b) {
        if (b % memories != c % memories) continue;
        const mqb::prefill::Chunk& chunk = plan.chunks[w.chunk0 + b];
        for (const mqb::prefill::Part& p : chunk.parts) {
          const uint32_t first = row[size_t(&p - plan.parts.data())];
          CHECK_EQ(first == TappedPrompts::kNone, p.tap0 >= p.rows);
          if (first == TappedPrompts::kNone) continue;
          if (f.every_row) CHECK_EQ(first, p.row0 + p.tap0);
          for (uint32_t r = first; r < first + p.rows - p.tap0; ++r) {
            CHECK(!taken.at(r));
            taken[r] = true;
          }
        }
      }
    }
}

void layouts() {
  const TapRows flat{.slots = 5, .hidden = 64}, blocks{.slots = 5, .hidden = 64, .block = 16};
  std::vector<bool> taken(48 * 5, false);
  for (uint32_t r = 0; r < 48; ++r)
    for (uint32_t s = 0; s < 5; ++s) {
      CHECK_EQ(flat.at(r, s), (size_t(r) * 5 + s) * 128);
      const size_t at = blocks.at(r, s);
      CHECK_EQ(at, ((size_t(r) / 16 * 5 + s) * 16 + r % 16) * 128);
      CHECK(!taken.at(at / 128));
      taken[at / 128] = true;
    }
  CHECK_EQ(TappedSteps::bytes({.rows = flat, .most = 0, .past = 7}), 0u);
  CHECK_EQ(TappedSteps::bytes({.rows = flat, .most = 16, .past = 7}), size_t(23) * 5 * 128);
}
}  // namespace

int main() {
  layouts();
  std::mt19937 rng(7);
  size_t calls = 0;
  for (const Model& m : kModels)
    for (const uint32_t cards : {1u, 2u})
      for (const Pass pass : {Pass::L0, Pass::L0Int8})
        for (const uint32_t rows : m.widths)
          for (uint32_t requests = 1; requests <= 8 * cards; requests *= 2) {
            const mqb::prefill::Cut cut = mqb::prefill::cut_of(m.settings, cards, pass, false);
            const TappedPrompts::Facts f{.rows = {.slots = 5, .hidden = 64}, .window = kWindow, .cut = cut,
                                         .room = m.room(rows, requests, cut.lanes), .past = 255, .every_row = m.every_row};
            const uint32_t most = TappedPrompts::most_rows(f), memories = TappedPrompts::memories(f);
            CHECK_EQ(TappedPrompts::bytes(f), size_t(memories) * (size_t(most) + 255) * 5 * 128);
            CHECK(most <= uint64_t(rows) * (memories == 1 ? cut.lanes : 1));
            if (!m.every_row && requests == 1 && cut.joined) CHECK_EQ(most, kWindow + f.room.image_tail);
            for (uint32_t i = 0; i < 40; ++i, ++calls) check_call(f, cards, pass, 1 + rng() % std::min(requests, cut.runs), rng);
          }
  // a copy whose lists leave none
  CHECK_EQ(TappedPrompts::bytes({}), 0u);
  std::printf("tapped_rows_test OK: %zu calls\n", calls);
  return 0;
}
