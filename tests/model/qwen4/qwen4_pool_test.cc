// The K/V pool of a start of Qwen4-35B-A3B or Qwen3.8-Flash-Next, as b70-serve settles it with
// --max-len auto, over cards, prompt passes, K/V forms and requests: with the segments it may borrow from the experts'
// memory it holds one request at the length a request may reach, and every request's first 65,536 positions. The start is
// the one a pool without that length has: the same pages and prompt chunks, the experts on the cards until the pool
// takes a segment. --max-len at the trained length starts the same. No card: the checkpoint's description is read, no weight.
//   qwen4_pool_test <snapshot> [--memory GB of a card] [--tower GB an image tower takes of the first] [--draft D]
#include <algorithm>
#include <array>
#include <cstdio>
#include <format>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "golden/family_run.h"
#include "model/qwen4/tensors.h"
#include "mqb/serve/host_table.h"
#include "model/qwen4/plan.h"

int main(int argc, char** argv) {
  using namespace family;
  namespace q4 = model::qwen4;
  double gb = 32.53, tower = 0;
  const Args args(argc, argv, [&](int& i) {
    const std::string a = argv[i];
    if ((a != "--memory" && a != "--tower") || i + 1 >= argc) return false;
    (a == "--memory" ? gb : tower) = std::stod(argv[++i]);
    return true;
  });
  const std::string dir = snapshot_of(args);
  const cli::Checkpoint checkpoint(dir);
  const model::ModelFamily& model = family_of(args, checkpoint);
  const model::FamilyInfo& info = model.info();
  const mqb::serve::FamilyDrafter drafter = drafter_of(args, info);
  uint32_t starts = 0, grow = 0, whole = 0, with_trees = 0;
  {   // the RoPE table a pool page after page is the whole one's
    const model::Qwen4ExpDesc d = q4::model_of(checkpoint.facts(), {.max_len = 65536, .pool_pages = 32}, info.settings->cards()[0]).desc;
    const std::vector<float> all = model::qwen4::q4_rope_table(d, 3 * mqb::mnemosyne::kKvPage), last = model::qwen4::q4_rope_table(d, mqb::mnemosyne::kKvPage, 2 * mqb::mnemosyne::kKvPage);
    CHECK(std::ranges::equal(std::span(all).last(last.size()), last));
  }
  std::vector<model::KvForm> forms(info.kv_forms.begin(), info.kv_forms.end());
  for (const uint32_t cards : info.settings->cards())
    for (const model::PromptPass pass : info.passes)
      for (const model::KvForm kv : forms)
        for (uint32_t at = 0; 1u << (at / 2) <= info.requests_a_card * cards; ++at) {   // 1, 2, 4 .. requests
          const bool trees = at % 2 != 0;
          const uint32_t requests = 1u << (at / 2);
          if (trees && (drafter.wants.layers.empty() || requests != 8)) continue;   // only a block drafter's drafts branch
          model::CopyAsk ask{.kv = kv, .pass = pass};
          drafter.into(ask);
          ask.draft_trees = trees;
          ask.media = tower != 0;
          ask.deterministic = false;
          const std::vector<std::vector<size_t>> memory(1, std::vector<size_t>(cards, size_t(gb * 1e9)));
          std::vector<size_t> left = memory[0];
          const std::vector<size_t> towers{size_t(tower * 1e9)};   // on the first card
          left[0] -= towers[0];
          const auto start_at = [&](cli::MaxLenArg len) {
            return mqb::serve::plan_copies(model, checkpoint.facts(), ask, requests, memory,
                                    [&](const model::CopyAsk& a, uint32_t n) { return drafter.bytes(model, checkpoint.facts(), a, n); },
                                    towers, size_t(mqb::serve::kDefaultReserveGb * 1e9), len)[0];
          };
          const mqb::serve::CopyPlan start = start_at({.is_auto = true});
          const uint32_t pages = start.ask.pool_pages;
          // The experts that lie on no card until the pool takes a segment, and the plan, of a copy made for `a`.
          struct Rest {
            q4::Settled s;
            double off = 0;
            bool trees = false;
          };
          const auto settle = [&](const model::CopyAsk& a, std::span<const size_t> spare) {
            const q4::Model m = q4::model_of(checkpoint.facts(), a, cards);
            std::array<size_t, model::kQ4TpCards> room{};
            for (uint32_t r = 0; r < cards; ++r) room[r] = mqb::serve::total(q4::least(m, r)) + spare[r];
            Rest x{.s = q4::settle(m, dir, room, 0), .trees = m.trees};   // 0: host memory is no limit
            const model::Qwen4ExpDesc one = cards > 1 ? model::q4_tp_card(m.desc, 0) : m.desc;
            const mqb::experts::Segment seg = model::qwen4::pool_seg(m.desc, cards > 1, m.head);
            for (uint32_t r = 0; r < cards; ++r) {
              const auto& tier = r ? x.s.tier1 : x.s.tier;
              const double host = tier ? double(model::qwen4::host_bytes(*tier, one)) : 0, lent = double(seg.bytes[r]) * x.s.pool_borrow;
              x.off += std::max(0.0, host - lent) / 1e9;   // of them the read ahead's buffers hold some
            }
            return x;
          };
          const Rest now = settle(start.ask, start.spare);
          // the same start with no request past its first pages
          model::CopyAsk first = start.ask;
          first.max_len = uint32_t(std::min<uint64_t>(first.max_len, uint64_t(pages) * mqb::mnemosyne::kKvPage));
          const Rest was = settle(first, mqb::serve::spare(model, checkpoint.facts(), first, left, size_t(mqb::serve::kDefaultReserveGb * 1e9),
                                                    [&](const model::CopyAsk& a, uint32_t n) { return drafter.bytes(model, checkpoint.facts(), a, n); }));
          const uint32_t most = pages + now.s.pool_segment * now.s.pool_borrow;
          std::printf("%u card%s, %s pass, %s K/V, %2u requests: one up to %7u positions (%7u in the %3u pages of the start), "
                      "with loans %4u pages (%u of %u); prompt chunks of %u rows; experts off the cards at rest %.2f GB (%.2f)%s\n",
                      cards, cards == 1 ? "" : "s", pass == model::PromptPass::L0Int8 ? "int8" : "l0",
                      kv == model::KvForm::Int8 ? "int8" : "bf16", requests, start.ask.max_len, first.max_len, pages, most,
                      now.s.pool_borrow, now.s.pool_segment, now.s.prompt_rows, now.off, was.off, now.trees ? ", trees" : "");
          for (const uint32_t ram : {32u, 64u, 128u, 256u}) {   // the table's place, of a machine that has eight ninths of it free
            const model::HostTable t = model.host_table(checkpoint.facts(), start.ask, start.spare);
            const common::HostMemory host = common::parse_meminfo(std::format("MemTotal: {} kB\nMemAvailable: {} kB\n", ram << 20, (ram - ram / 9) << 20));
            const mqb::serve::TablePlace place = mqb::serve::table_place(t, cards, t.beside, host, size_t(16) << 30, {.on = true});
            std::printf("  %3u GiB of RAM, %.1f GB in it beside the table: %s\n", ram, double(t.beside) / 1e9, place.line.c_str());
            if (cards == 1 || ram == 32) CHECK(!place.in_memory || !t.from_drive);
            if (cards > 1 && ram == 256) CHECK(place.in_memory);
            // on 128 GB the experts of 16 requests leave Flash-Next's table no room, those of fewer do
            if (cards > 1 && ram == 128 && kv == model::KvForm::Bf16) CHECK_EQ(place.in_memory, t.bytes < size_t(40e9) || requests < 16);
          }
          std::fflush(stdout);
          ++starts;
          with_trees += now.trees;
          grow += now.s.pool_borrow != 0;
          whole += start.ask.max_len == info.trained_context;
          // the pool comes to one request at its longest, and to every request's first positions
          CHECK(uint64_t(most) * mqb::mnemosyne::kKvPage >= start.ask.max_len);
          CHECK(most >= mqb::experts::pages_first(requests, start.ask.max_len));
          CHECK_EQ(now.s.prompt_rows, start.ask.chunk_rows);
          // the pool the copy is told of: loans of whole segments behind whole segments
          const model::ModelFamily::PoolGrowth g = model.pool_growth(start.ask, cards);
          if (now.s.pool_borrow != 0) CHECK(g.step == now.s.pool_segment && pages % g.step == 0);
          // a length asked for changes nothing of the start but the length
          const mqb::serve::CopyPlan given = start_at({.is_auto = false, .value = info.trained_context});
          CHECK_EQ(given.ask.pool_pages, pages);
          CHECK_EQ(given.ask.max_len, start.ask.max_len);
          const mqb::serve::CopyPlan little = start_at({.is_auto = false, .value = 131072});
          CHECK_EQ(little.ask.max_len, std::min(131072u, start.ask.max_len));
        }
  std::printf("%s: %u starts, %u with loans, %u with one request at the trained length\n", std::string(info.name).c_str(), starts, grow, whole);
  CHECK(starts != 0);
  if (with_trees == 0) std::printf("%s: no start with draft trees: no block drafter named, or no kernels for them\n", dir.c_str());
}
