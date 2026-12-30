// Qwen3.8-27B's plug-in under the components that drive it, on one card and on two, with no card (l0/ze_null.h) and the
// real checkpoint: the conductor runs its lists, XMXCaesar its prompt units. Nothing computes, so no id is held here.
//   1. a share's memory is what the plan names before anything is loaded;
//   2. every number of rows a round can ask for finds a list that runs, for a request alone and for several together,
//      greedy and with its rows' best ids read; a keep of any of them leaves the request where it should stand;
//   3. what a keep needs rides in front of the next submission, and a keep taken back to fewer rows leaves none of the
//      first one's moves;
//   4. prompts of one chunk and of several, for one request and two in one call, on both passes, with their heads;
//   5. a chat saved and loaded again, its waiting rows brought into its state first;
//   6. the lossless prompt pass in chunks as wide as the plug-in's limits say.
//   qwen38_card_test <snapshot>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "l0/ze_null.h"
#include "mqb/loader/snapshot.h"
#include "model/limits.h"
#include "model/registry.h"
#include "mqb/engine/copy.h"
#include "mqb/serve/family_copy.h"
#include "mqb/speculation/speculation_engine.h"

namespace {
using Ids = std::vector<uint32_t>;

constexpr uint32_t kLen = 16384;

struct Config {
  uint32_t cards, requests;
  bool int8;   // the int8 pass over the int8 cache
};

// The lines that hold `what` in what a card was asked since the last clear.
size_t said(uint32_t card, const std::string& what) {
  std::istringstream in(ze_null::stream(card));
  size_t n = 0;
  for (std::string line; std::getline(in, line);) n += line.find(what) != std::string::npos;
  return n;
}
// The lists of the last submission.
size_t lists_of_last_submit(uint32_t card) {
  std::istringstream in(ze_null::stream(card));
  std::string last;
  for (std::string line; std::getline(in, line);)
    if (line.starts_with("submit ")) last = line;
  CHECK(!last.empty());
  return size_t(std::ranges::count(last.substr(0, last.find(']')), 'L'));
}

class Test {
 public:
  explicit Test(mqb::engine::Copy& copy) : copy_(copy), cards_(copy.batch()) {}

  void read(const std::vector<std::pair<uint32_t, uint32_t>>& prompts) {   // request, rows
    std::vector<Ids> ids;
    for (const auto& [request, rows] : prompts) {
      copy_.conductor().reset(request);
      Ids& prompt = ids.emplace_back(rows);
      std::iota(prompt.begin(), prompt.end(), 100u);
    }
    std::vector<mqb::prefill::Run> runs;
    for (size_t i = 0; i < prompts.size(); ++i)
      runs.push_back({.request = prompts[i].first, .ids = ids[i], .last = true, .to_read = prompts[i].second});
    const mqb::prefill::Read r = copy_.read({.runs = runs});
    CHECK(!r.lost);
    for (const auto& [request, rows] : prompts) {
      CHECK_EQ(cards_.pos(request), rows);
      copy_.prompt().head(request);
    }
  }

  // One step over the runs {request, rows}; `sampled`: their rows' best ids are read.
  void step(const std::vector<std::pair<uint32_t, uint32_t>>& of, bool sampled = false) {
    std::vector<Ids> ids;
    std::vector<uint32_t> rows_of;
    uint32_t rows = 0, deepest = 0;
    for (const auto& [request, n] : of) {
      ids.emplace_back(n, 7u);
      rows += n, deepest = std::max(deepest, cards_.pos(request));
      if (sampled) rows_of.push_back(request);
    }
    std::vector<mqb::berghain::Run> runs;
    for (size_t i = 0; i < of.size(); ++i) runs.push_back({of[i].first, ids[i], {}});
    const std::vector<mqb::berghain::ListFacts>& lists = cards_.facts().lists;
    size_t at = lists.size();
    for (size_t i = 0; i < lists.size(); ++i) {
      const mqb::berghain::ListFacts& l = lists[i];
      if (l.trees || l.rows < rows || of.size() < l.least || of.size() > l.most || deepest < l.from || deepest >= l.until)
        continue;
      if (at == lists.size() || l.rows < lists[at].rows) at = i;
    }
    CHECK(at < lists.size());
    CHECK_EQ(cards_.verify(uint32_t(at), runs, rows_of).size(), size_t(rows));
    if (sampled) CHECK_EQ(cards_.row(rows - 1).ids.size(), size_t(64));
  }
  // Each request keeps its pending id's row and `drafts` behind it.
  void keep(const std::vector<std::pair<uint32_t, uint32_t>>& of) {
    std::vector<mqb::berghain::Keep> keeps;
    for (const auto& [request, drafts] : of) keeps.push_back({request, drafts, 9, {}});
    cards_.commit(keeps);
  }
  uint32_t pos(uint32_t request) const { return cards_.pos(request); }
  mqb::engine::Copy& copy() { return copy_; }

 private:
  mqb::engine::Copy& copy_;
  mqb::engine::BatchCards& cards_;
};

void run(const std::string& dir, const Config& c) {
  std::printf("%u card(s), %u request(s), %s\n", c.cards, c.requests, c.int8 ? "l0-int8, int8 cache" : "l0, bf16 cache");
  ze_null::cards(c.cards);
  std::vector<std::unique_ptr<l0::Context>> own;
  own.push_back(std::make_unique<l0::Context>(0u));
  if (c.cards > 1) own.push_back(std::make_unique<l0::Context>(*own[0], 1u));
  std::vector<l0::Context*> ctx;
  for (auto& x : own) ctx.push_back(x.get());

  const cli::Checkpoint checkpoint(dir);
  const model::ModelFamily* const family = model::family_of(checkpoint.facts());
  CHECK(family != nullptr);
  model::CopyAsk ask{.max_len = kLen, .requests = c.requests, .pool_pages = c.requests * mqb::mnemosyne::kv_pages(kLen),
                     .kv = c.int8 ? model::KvForm::Int8 : model::KvForm::Bf16,
                     .pass = c.int8 ? model::PromptPass::L0Int8 : model::PromptPass::L0,
                     .drafter = mqb::speculation::kMtp, .draft_most = 3, .deterministic = false};
  ask = model::settled(family->info(), ask, c.cards);
  mqb::engine::Copy copy(ctx, *family, checkpoint.facts(), ask, mqb::engine::Copy::prompt_of(*family->info().settings, c.cards, ask), {});

  for (uint32_t r = 0; r < c.cards; ++r) {
    const model::FamilyCard::Memory plan = family->plan(checkpoint.facts(), ask, r, c.cards), made = copy.share(r).memory();
    CHECK_EQ(plan.weights, made.weights);
    CHECK_EQ(plan.kv, made.kv);
    CHECK_EQ(plan.state, made.state);
    CHECK_EQ(plan.scratch, made.scratch);
  }

  if (c.cards > 1)   // not asked for (CopyAsk::deterministic is false), and still every list rounds a row alike
    for (const model::ListRow& l : copy.share(0).lists())
      if (l.role == model::ListRole::Step || l.role == model::ListRole::Tree) CHECK(l.exact);

  Test t(copy);
  ze_null::clear();
  copy.conductor().reset(0);   // the delta-net states, the conv rings, the head's hidden row
  for (uint32_t r = 0; r < c.cards; ++r) CHECK_EQ(said(r, "fill "), size_t(3));
  const uint32_t last = c.requests - 1;
  for (const uint32_t rows : {40u, 1500u, 5001u}) t.read({{last, rows}});
  uint32_t at = 5001;
  for (uint32_t rows = 1; rows <= 4; ++rows)
    for (uint32_t kept = 0; kept < rows; ++kept) {
      t.step({{last, rows}}, kept == 1);
      t.keep({{last, kept}});
      CHECK_EQ(t.pos(last), at += kept + 1);
    }

  // the kept hidden row moves in front of the next step: a list of its own, and none of its moves once a keep of one
  // row less stands in its place
  t.step({{last, 1}});
  t.keep({{last, 0}});
  ze_null::clear();
  t.step({{last, 1}});   // the step of one row keeps its row itself
  const size_t alone = lists_of_last_submit(0);
  t.keep({{last, 0}});
  t.step({{last, 3}});
  t.keep({{last, 2}});
  t.keep({{last, 1}});
  CHECK_EQ(t.pos(last), at += 4);
  t.step({{last, 1}});
  CHECK_EQ(lists_of_last_submit(0), alone + 1);
  t.keep({{last, 0}});
  ++at;

  // its rows wait beside the state: brought in before the state is read
  t.step({{last, 2}});
  t.keep({{last, 1}});
  at += 2;
  mqb::engine::Conductor& conductor = copy.conductor();
  std::vector<std::byte> state(conductor.state_bytes()), rows(conductor.kv_bytes(at));
  conductor.save_state(last, state.data());
  conductor.save_kv(last, 0, at, rows.data());
  conductor.copier().save_wait();
  conductor.reset(last);
  CHECK_EQ(t.pos(last), 0u);
  CHECK(conductor.take_pages(last, at));
  conductor.load_kv(last, 0, at, rows.data());
  conductor.load_state(last, state.data(), at);
  conductor.set_pending(last, 9);
  CHECK_EQ(t.pos(last), at);
  t.step({{last, 4}});
  t.keep({{last, 3}});
  CHECK_EQ(t.pos(last), at + 4);

  if (c.requests == 1) return;
  for (const uint32_t n : {50u, 900u}) t.read({{0, n}, {1, n + 7}});
  uint32_t a = 900, b = 907;
  for (const auto& [m, n] : {std::pair{1u, 1u}, {1u, 3u}, {4u, 4u}, {3u, 6u}, {8u, 8u}}) {
    t.step({{0, m}, {1, n}}, m == 3);
    t.keep({{0, m - 1}, {1, n / 2}});
    CHECK_EQ(t.pos(0), a += m);
    CHECK_EQ(t.pos(1), b += n / 2 + 1);
    t.step({{1, 1}});   // one of them alone, beside what the other kept
    t.keep({{1, 0}});
    ++b;
  }
}

// The lossless pass at the widest chunk the plug-in says it takes: its lists are recorded at that width.
void widest(const std::string& dir, uint32_t cards) {
  ze_null::cards(cards);
  std::vector<std::unique_ptr<l0::Context>> own;
  own.push_back(std::make_unique<l0::Context>(0u));
  if (cards > 1) own.push_back(std::make_unique<l0::Context>(*own[0], 1u));
  std::vector<l0::Context*> ctx;
  for (auto& x : own) ctx.push_back(x.get());
  const cli::Checkpoint checkpoint(dir);
  const model::ModelFamily* const family = model::family_of(checkpoint.facts());
  CHECK(family != nullptr);
  const uint32_t rows = family->info().limits->by.at(cards).rows_l0, len = cards * rows + 1024;
  const model::CopyAsk ask{.max_len = len, .pool_pages = mqb::mnemosyne::kv_pages(len), .chunk_rows = rows};
  mqb::engine::Copy copy(ctx, *family, checkpoint.facts(), ask, mqb::engine::Copy::prompt_of(*family->info().settings, cards, ask), {});
  Test t(copy);
  t.read({{0, cards * rows}});   // a chunk a lane
  uint32_t most = 0;
  for (const mqb::prefill::Chunk& c : copy.prompt().last_plan().chunks) most = std::max(most, c.rows);
  CHECK_EQ(most, rows);
  std::printf("%u card(s): l0 records chunks of %u rows\n", cards, rows);
}

}  // namespace

// The start's plan of the prompt scratch on cards of 32 GB, by pass, K/V form, requests and context: the int8 pass
// takes its wide scratch (16,384 rows, else 8,192) exactly where every card keeps the settings' room beside it, the
// lossless pass never, and no start that fits its pool is refused or left over a card for it.
void wide_plans(const std::string& dir) {
  const cli::Checkpoint checkpoint(dir);
  CHECK(model::family_of(checkpoint.facts()) != nullptr);
  const model::ModelFamily& family = *model::family_of(checkpoint.facts());
  const mqb::serve::DrafterBytes none = [](const model::CopyAsk&, uint32_t) { return std::vector<size_t>{}; };
  const size_t reserve = 1'250'000'000;
  uint32_t wide = 0, plans = 0;
  for (const uint32_t cards : {1u, 2u}) {
    const std::vector<size_t> memory(cards, size_t(32) << 30);
    const model::Cut& of = *family.info().settings->prompt.cut.find(cards);
    const model::CutWide& w = *of.wide_l0_int8;
    for (const bool int8_pass : {false, true})
      for (const model::KvForm kv : {model::KvForm::Bf16, model::KvForm::Int8})
        for (const uint32_t requests : {1u, 8u})
          for (const cli::MaxLenArg len : {cli::MaxLenArg{true, 0}, cli::MaxLenArg{false, 65536},
                                           cli::MaxLenArg{false, family.info().trained_context}}) {
            const model::CopyAsk ask{.requests = requests, .kv = kv,
                                     .pass = int8_pass ? model::PromptPass::L0Int8 : model::PromptPass::L0};
            model::CopyAsk pool;
            try {
              pool = mqb::serve::fit_pool(family, checkpoint.facts(), model::settled(family.info(), ask, cards), memory, reserve, len, none);
            } catch (const std::exception&) {   // this context does not fit this pool: a wider scratch changes nothing
              bool refused = false;
              try {
                mqb::serve::fit(family, checkpoint.facts(), ask, memory, reserve, len, none);
              } catch (const std::exception&) {
                refused = true;
              }
              CHECK(refused);
              continue;
            }
            const model::CopyAsk a = mqb::serve::fit(family, checkpoint.facts(), ask, memory, reserve, len, none);
            CHECK_EQ(a.pool_pages, pool.pool_pages);   // the pool comes first
            CHECK_EQ(a.max_len, pool.max_len);
            const auto free_with = [&](uint32_t rows) {   // the least a card keeps free with a scratch of `rows`
              model::CopyAsk b = pool;
              b.chunk_rows = rows;
              int64_t least = INT64_MAX;
              for (uint32_t r = 0; r < cards; ++r)
                least = std::min(least, int64_t(memory[r]) -
                                            int64_t(mqb::serve::taken(family.plan(checkpoint.facts(), b, r, cards)) + reserve));
              return least;
            };
            const uint32_t first = of.start_rows(requests);
            CHECK_EQ(first, cards == 2 && requests != 1 ? 2048u : 4096u);
            const int64_t room = int64_t(w.wider[0].room_mb) * 1'000'000;
            if (!int8_pass) {
              CHECK_EQ(a.chunk_rows, first);
            } else if (free_with(16384) >= room) {
              CHECK_EQ(a.chunk_rows, 16384u);
            } else if (free_with(8192) >= room) {
              CHECK_EQ(a.chunk_rows, 8192u);
            } else {
              CHECK_EQ(a.chunk_rows, first);
            }
            CHECK(free_with(a.chunk_rows) >= 0);
            // the cut reads chunks as wide as that scratch
            const mqb::prefill::Cut cut = mqb::engine::Copy::prompt_of(*family.info().settings, cards, a).cut;
            CHECK(cut.rows.size() == 1 && cut.rows[0].rows == a.chunk_rows);
            wide += a.chunk_rows != first;
            ++plans;
            std::printf("  %u card(s) %-7s kv %-4s %u request(s) max-len %-6s: %u positions, scratch %u rows\n", cards,
                        int8_pass ? "l0-int8" : "l0", kv == model::KvForm::Int8 ? "int8" : "bf16", requests,
                        len.is_auto ? "auto" : std::to_string(len.value).c_str(), a.max_len, a.chunk_rows);
          }
  }
  CHECK(wide != 0);
  std::printf("wide scratch in %u of %u plans\n", wide, plans);
}

int main(int argc, char** argv) {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  std::string dir;
  try {
    dir = mqb::loader::resolve_snapshot(argc > 1 ? argv[1] : "");
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  wide_plans(dir);
  for (const uint32_t cards : {1u, 2u}) widest(dir, cards);
  for (const Config& c : {Config{1, 1, false}, Config{1, 2, true}, Config{2, 1, true}, Config{2, 2, false}}) run(dir, c);
  std::printf("qwen38_card_test OK\n");
  return 0;
}
