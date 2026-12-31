// Mistral 5's plug-in under the components that drive it, on two cards that are not there (l0/ze_null.h): the card engine
// and its conductor run its lists, XMXCaesar its prompt units and SpeculationEngine its drafting layer, over the model's
// real widths and no weights. Held here:
//   1. a share's memory is what the plan names before anything is loaded, and fits what the start gives it;
//   2. every list of the table runs, the cards with the launches their parts of the model ask for: chains, draft trees,
//      several requests in one step, their keeps, and a chat saved and restored;
//   3. a prompt runs every unit of every chunk: one chunk and several, one request and several side by side, snapshot
//      points, and each request's head; two chunks stand further apart than the experts' buffers reach where every expert is
//      on its card, and as far where one card copies a few ahead;
//      pictures' rows lie over their ids' own, each line's where it stands, before anything reads the chunk's rows;
//      deep in a prompt a sparse attention's positions are chosen the shorter way where that is built;
//   4. rounds with the drafting layer;
//   5. the K/V pool grows and gives the memory back: beside experts that all have a place of their own, which it leaves there,
//      and into the memory of one card's experts, which a prompt then copies ahead again;
//   6. beside a block drafter each step leaves the rows it taps, a tree's kept path moves them, and what the drafter keeps by
//      position is counted, saved and loaded with the K/V; --spec auto takes the drafting layer, --spec dflash the drafter;
//   7. 1 to 3 over the headers of the checkpoint whose gated delta is in int4: its rows are turned twice a block, in front of the
//      first products and of the last, and not at all as released.
//   mistral5_card_test [folder]: what the cards were asked is left there, a file a step and card.
// Skips (77) where the build holds none of the model's kernels.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "check.h"
#include "kernels/kernels.h"
#include "l0/ze_null.h"
#include "model/mistral5/card.h"
#include "model/mistral5/checkpoint_files.h"
#include "model/mistral5/chunk_units.h"
#include "model/mistral5/family.h"
#include "model/settings.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/linear.h"
#include "mqb/engine/copy.h"
#include "mqb/prefill/xmx_caesar.h"
#include "mqb/serve/family_drafter.h"
#include "mqb/speculation/chat_pieces.h"

namespace {
using namespace model;
constexpr uint32_t kCards = 2, kLen = 32768, kHidden = 3072;
constexpr uint32_t kBlocks = 40, kFeeds = 32, kDelta = 32, kSparse = 4, kExperts = 28;   // of a card: its half of the sparse ones
std::string out_dir;

std::vector<std::string> launches(uint32_t card) {
  std::vector<std::string> out;
  std::istringstream in(ze_null::stream(card));
  for (std::string line; std::getline(in, line);) {
    const size_t at = line.find("launch ");
    if (at == std::string::npos) continue;
    const size_t from = line.find(':', at) + 1;
    out.push_back(line.substr(from, line.find(' ', from) - from));
  }
  return out;
}
const std::string kNull(16, '0');   // a launch's argument that is no memory
size_t count(const std::vector<std::string>& of, const std::string& entry) { return size_t(std::ranges::count(of, entry)); }

// The model's plug-in with no checkpoint, or over one's headers: its weights are never filled.
class Unloaded final : public ModelFamily {
 public:
  explicit Unloaded(std::shared_ptr<const mqb::loader::Checkpoint> files) : files_(std::move(files)) {}
  const FamilyInfo& info() const override { return mistral5::family().info(); }
  bool takes(const CheckpointFacts& c) const override { return mistral5::family().takes(c); }
  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override { return mistral5::family().crossings(ask, cards); }
  PoolGrowth pool_growth(const CopyAsk& ask, uint32_t cards) const override { return mistral5::family().pool_growth(ask, cards); }
  FamilyCard::Memory plan(const CheckpointFacts&, const CopyAsk& ask, uint32_t rank, uint32_t cards) const override {
    return mistral5::least(mistral5::model_of(files_, mistral5::nano(), ask, cards), rank);
  }
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts&, const CopyAsk& ask,
                                                 std::span<const CardSeat> seats) const override {
    std::vector<std::unique_ptr<FamilyCard>> out;
    for (auto& c : mistral5::shares(ctx, mistral5::model_of(files_, mistral5::nano(), ask, uint32_t(ctx.size())), seats, false))
      out.push_back(std::move(c));
    return out;
  }

 private:
  std::shared_ptr<const mqb::loader::Checkpoint> files_;
};

size_t total(const FamilyCard::Memory& m) { return m.weights + m.kv + m.state + m.scratch; }

struct Copy {
  // `room`: a card's memory for its share. `files`: the checkpoint's headers; none: the sizes as released.
  Copy(const CopyAsk& a, size_t room, std::shared_ptr<const mqb::loader::Checkpoint> files = nullptr)
      : ask(settled(mistral5::family().info(), a, kCards)), turns(files && files->config().find("quantization_config") ? 2 * kDelta : 0),
        family(std::move(files)) {
    ctx.push_back(std::make_unique<l0::Context>(0u));
    ctx.push_back(std::make_unique<l0::Context>(*ctx[0], 1u));
    const std::vector<l0::Context*> at{ctx[0].get(), ctx[1].get()};
    std::vector<size_t> spare;
    for (uint32_t r = 0; r < kCards; ++r) spare.push_back(room - total(family.plan({}, ask, r, kCards)));
    CheckpointFacts facts{};
    facts.hidden = kHidden;
    copy = std::make_unique<mqb::engine::Copy>(at, family, facts, ask, mqb::engine::Copy::prompt_of(kMistral5, kCards, ask),
                                               mqb::engine::BatchCards::Prices{}, spare);
    for (uint32_t r = 0; r < kCards; ++r) {
      const FamilyCard::Memory held = copy->share(r).memory(), plan = family.plan({}, ask, r, kCards);
      CHECK_EQ(held.kv, plan.kv);
      CHECK_EQ(held.state, plan.state);
      CHECK_EQ(held.scratch, plan.scratch);
      CHECK(held.weights >= plan.weights && total(held) <= room);
      CHECK_EQ(copy->share(r).state_bytes(), copy->share(0).state_bytes());
      CHECK_EQ(mqb::speculation::kv_bytes({r, kCards}, copy->share(r).kv_tensors(), 1),
               mqb::speculation::kv_bytes({0, kCards}, copy->share(0).kv_tensors(), 1));
      std::printf("card %u: weights %.2f GB, kv %.2f, state %.2f, scratch %.2f; in host memory %.2f\n", r, held.weights / 1e9, held.kv / 1e9,
                  held.state / 1e9, held.scratch / 1e9, held.host / 1e9);
    }
  }
  mqb::engine::Conductor& conductor() { return copy->conductor(); }
  std::vector<std::vector<std::string>> asked(const std::string& step) {
    std::vector<std::vector<std::string>> by_card;
    for (uint32_t r = 0; r < kCards; ++r) {
      by_card.push_back(launches(r));
      if (!out_dir.empty())
        std::ofstream(out_dir + "/r" + std::to_string(ask.requests) + "." + step + ".c" + std::to_string(r)) << ze_null::stream(r);
    }
    ze_null::clear();
    return by_card;
  }
  uint32_t list(ListRole role, uint32_t rows) {
    const auto t = copy->share(0).lists();
    for (uint32_t i = 0; i < t.size(); ++i)
      if (t[i].role == role && t[i].rows == rows) return i;
    return UINT32_MAX;
  }

  CopyAsk ask;
  uint32_t turns;   // how often a pass over the blocks turns its rows
  Unloaded family;
  std::vector<std::unique_ptr<l0::Context>> ctx;
  std::unique_ptr<mqb::engine::Copy> copy;
};

void steps(Copy& c) {
  mqb::engine::Conductor& m = c.conductor();
  const std::vector<uint32_t> ids(16, 7);
  const std::vector<std::vector<std::string>> start = c.asked("start");
  for (const ListRow& l : c.copy->share(0).lists()) {
    if (l.role != ListRole::Step && l.role != ListRole::Tree) continue;
    const bool tree = l.role == ListRole::Tree;
    const uint32_t n = std::max((l.rows + 15) / 16, std::min({c.ask.requests, l.most, l.rows / (tree ? 4 : 1), 4u}));
    std::vector<std::vector<uint8_t>> parents(n), paths(n);
    std::vector<mqb::engine::Run> runs;
    std::vector<mqb::engine::Keep> keeps;
    uint32_t left = l.rows;
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t rows = std::min(16u, (left + n - i - 1) / (n - i));
      left -= rows;
      runs.push_back({.request = i, .ids = std::span(ids).first(rows)});
      if (tree) {   // a chain with a second child of the pending id as its last row, which is kept
        for (uint32_t k = 0; k < rows; ++k) parents[i].push_back(uint8_t(k == 0 || k + 1 == rows ? 0 : k - 1));
        paths[i] = {0, uint8_t(rows - 1)};
        runs.back().parent = parents[i];
      }
      keeps.push_back({.request = i, .rows = tree ? 2u : 1u, .next = 9, .path = paths[i]});
    }
    CHECK_EQ(left, 0u);
    const uint32_t before = m.pos(0);
    CHECK_EQ(m.step(c.list(l.role, l.rows), runs, true).size(), size_t(l.rows));
    m.keep(keeps);
    CHECK_EQ(m.pos(0), before + (tree ? 2u : 1u));
    auto step = c.asked((tree ? "tree" : "step") + std::to_string(l.rows));
    for (uint32_t r = 0; r < kCards; ++r) {
      CHECK_EQ(count(step[r], "drafter_candidate_values"), size_t(tree ? 0 : 1));   // a tree's list is behind the one of as many rows
      if (l.at_start) step[r].insert(step[r].begin(), start[r].begin(), start[r].end());
      CHECK_EQ(count(step[r], "residual_streams_step"), size_t(kBlocks + kFeeds + 1));
      CHECK_EQ(count(step[r], "experts_latent_plan"), size_t(kExperts));
      CHECK_EQ(count(step[r], "drafter_tap_mean"), c.ask.taps.layers.size());
      CHECK_EQ(count(step[r], "head_rows_best_rows"), size_t(1));
      CHECK_EQ(count(step[r], "experts_rotate_int3_x"), size_t(c.turns));
    }
    m.settle(0);   // what a run of several rows keeps is brought into its state in front of the next submission
    const bool kept = std::ranges::any_of(runs, [](const mqb::engine::Run& r) { return r.ids.size() > 1; });
    for (uint32_t r = 0; r < kCards; ++r) CHECK_EQ(ze_null::stream(r).contains("submit "), kept);
    c.asked((tree ? "tree" : "step") + std::to_string(l.rows) + "-keep");
    std::vector<float> logits(mistral5::nano().vocab);
    m.read_rows(0, 1, logits.data(), logits.size());
    ze_null::clear();
  }
}

void chat(Copy& c) {
  mqb::engine::Conductor& m = c.conductor();
  const uint32_t pos = m.pos(0);
  std::vector<uint8_t> state(m.state_bytes()), kv(m.kv_bytes(pos));
  m.save_state(0, state.data());
  m.save_kv(0, 0, pos, kv.data());
  m.copier().save_wait();
  m.reset(0);
  CHECK(m.take_pages(0, pos));
  m.load_state(0, state.data(), pos);
  m.load_kv(0, 0, pos, kv.data());
  CHECK_EQ(m.pos(0), pos);
  m.idle();
  c.asked("chat");
}

// How many layers of experts the first chunk of the last call's first walk is ahead of the second one at most.
uint32_t apart(Copy& c) {
  const std::vector<mistral5::ChunkUnit> units = mistral5::chunk_units(mistral5::nano());
  std::array<size_t, 2> at{};
  std::array<uint32_t, 2> layers{};
  uint32_t most = 0;
  for (const uint32_t chunk : c.copy->prompt().last_orders()[0].steps) {
    if (chunk > 1 || at[0] == units.size()) continue;
    layers[chunk] += units[at[chunk]++].kind == mistral5::ChunkUnit::Kind::Experts;
    if (layers[0] > layers[1]) most = std::max(most, layers[0] - layers[1]);
  }
  CHECK(at[1] != 0);   // two chunks were in flight
  return most;
}

std::vector<std::vector<std::string>> read_prompts(Copy& c, const std::string& name, const std::vector<uint32_t>& rows, const std::vector<uint32_t>& snaps) {
  static const std::vector<uint32_t> ids(40000, 5);
  mqb::engine::Conductor& m = c.conductor();
  for (uint32_t q = 0; q < rows.size(); ++q) m.reset(q);
  ze_null::clear();
  std::vector<mqb::prefill::Run> runs;
  for (uint32_t q = 0; q < rows.size(); ++q)
    runs.push_back({.request = q, .ids = std::span(ids).first(rows[q]), .last = true,
                    .snaps = q == 0 ? std::span<const uint32_t>(snaps) : std::span<const uint32_t>{}});
  std::vector<uint32_t> stored;
  std::vector<uint8_t> image(m.state_bytes());
  const mqb::prefill::Read r = c.copy->read({.runs = runs, .stored = [&](uint32_t request, uint32_t at) {
    stored.push_back(at);
    m.save_snapshot(request, at, image.data());
    m.copier().save_wait();
  }});
  CHECK(!r.lost && r.rows == rows);
  CHECK(stored == snaps);
  const size_t chunks = c.copy->prompt().last_plan().chunks.size();
  const auto pass = c.asked(name);
  for (uint32_t card = 0; card < kCards; ++card) {
    CHECK_EQ(count(pass[card], "residual_streams_step"), (kBlocks + kFeeds + 1) * chunks);
    CHECK_EQ(count(pass[card], "experts_latent_prompt_norm"), kExperts * chunks);
    CHECK_EQ(count(pass[card], "experts_rotate_int3_x"), c.turns * chunks);
  }
  std::printf("%s: %zu chunks, %zu launches a card\n", name.c_str(), chunks, pass[0].size());
  for (uint32_t q = 0; q < rows.size(); ++q) {
    m.set_pending(q, c.copy->prompt().head(q));
    CHECK_EQ(c.asked(name + ".head" + std::to_string(q))[0].size(), size_t(3));
    CHECK_EQ(m.pos(q), rows[q]);
  }
  return pass;
}
// A prompt past the settings' prompt.choice_tops: every turn of rows has its positions chosen in one of the two ways, the
// shorter one where the build has it.
void deep_prompt(Copy& c) {
  const auto pass = read_prompts(c, "prompt40000", {40000}, {});
  l0::Context ctx{0};
  const bool tops = mqb::blocks::KernelSet(ctx, true).has("sparse_attention_tokens_fp8", "sparse_attention_tokens_pick");
  for (uint32_t card = 0; card < kCards; ++card) {
    const size_t picks = count(pass[card], "sparse_attention_tokens_pick");
    CHECK_EQ(picks != 0, tops);
    CHECK_EQ(picks, count(pass[card], "sparse_attention_tokens_score_tops"));
    CHECK_EQ(picks + count(pass[card], "sparse_attention_tokens_list"), count(pass[card], "sparse_attention_tokens_read"));
  }
}
void prompts(Copy& c) {
  const auto read = [&](const std::string& name, const std::vector<uint32_t>& rows, const std::vector<uint32_t>& snaps) {
    read_prompts(c, name, rows, snaps);
  };
  read("prompt60", {60}, {});
  read("prompt2040", {2040}, {});
  read("prompt12000", {12000}, {});
  read("prompt12000-points", {12000}, {4096, 11968});
  if (c.ask.requests > 1) read("prompts", {600, 1500, 90}, {});
}

// A chunk's rows laid out for files' rows to go over some of them, as a card was asked for it: the launch that lays
// them out, the copies behind it, and the next launch, which reads them.
struct LaidOut {
  struct Over {
    std::string to, bytes, digest;   // digest: of what the copy reads as it runs
  };
  std::string rows;                  // where the first launch lays them out
  std::vector<Over> over;
  std::string reader, table, ids;    // the second one's entry, the table its rows come from, their numbers in it
};
std::vector<LaidOut> laid_out(uint32_t card) {
  std::vector<LaidOut> out;
  bool open = false;   // the last one's reader is still to come
  std::istringstream in(ze_null::stream(card));
  for (std::string line; std::getline(in, line);) {
    if (const size_t at = line.find("launch "); at != std::string::npos) {
      const size_t from = line.find(':', at) + 1, first = line.find('[', from) + 1;
      const std::string entry = line.substr(from, line.find(' ', from) - from);
      std::vector<std::string> args;
      std::istringstream all(line.substr(first, line.find(']', first) - first));
      for (std::string a; all >> a;) args.push_back(a.substr(a.find('=') + 1));
      if (open) {
        const size_t table = entry == "residual_streams_step" ? 1 : 0;   // behind the streams it writes
        out.back().reader = entry, out.back().table = args.at(table), out.back().ids = args.at(table + 1);
      }
      open = entry == "residual_streams_plain" && args.at(4) != kNull;
      if (open) out.emplace_back().rows = args[4];
    } else if (const size_t copy = line.find("copy "); open && copy != std::string::npos) {
      std::istringstream words(line.substr(copy));
      std::string word, from;
      LaidOut::Over o;
      words >> word >> o.to >> word >> from >> o.bytes >> o.digest;
      out.back().over.push_back(o);
    }
  }
  return out;
}
// The place `bytes` behind `at`, an allocation's name and an offset.
std::string behind(const std::string& at, size_t bytes) {
  const size_t offset = at.find('+') + 1;
  return at.substr(0, offset) + std::to_string(std::stoull(at.substr(offset)) + bytes);
}
// What ze_null writes behind a copy of these from host memory, up to 1 MiB: their bytes' 64-bit FNV-1a.
std::string digest(std::span<const uint16_t> values) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (const std::byte b : std::as_bytes(values)) h = (h ^ std::to_integer<uint64_t>(b)) * 0x100000001b3ull;
  return std::format("#{:016x}", h);
}

// Two pictures in a prompt, the second one's second line across the chunks' border: a chunk with rows of theirs lays
// its rows out first, on every card and for the drafting layer again, and copies each line's rows over them, to their
// place and with their bytes; the first block and the drafting layer read them there, in order. Every other launch
// stands as it does for the same ids without pictures.
void pictures(Copy& c, bool drafts) {
  const mqb::media_tower::Layouts layouts{mqb::media_tower::Layout{.pad = 10, .wrap = {0, 13}, .line = 12}};
  const auto picture = [](uint8_t n) {   // no two rows alike
    mqb::media_tower::Rows r{.grid = {1, 3, 40}};
    r.digest.fill(n);
    std::vector<uint16_t> values(size_t(r.grid.rows()) * kHidden);
    for (size_t i = 0; i < values.size(); ++i) values[i] = uint16_t(0x3F80 + 0x80 * n + i / kHidden);
    r.bf16 = std::make_shared<const std::vector<uint16_t>>(std::move(values));
    return r;
  };
  std::vector<uint32_t> ids(100, 5);
  ids.push_back(10), ids.insert(ids.end(), 1780, 5), ids.push_back(10), ids.insert(ids.end(), 2500, 5);
  const std::vector<mqb::media_tower::Rows> files{picture(1), picture(2)};
  const auto placed = std::make_shared<const mqb::media_tower::Placed>(mqb::media_tower::place(ids, files, layouts));
  mqb::engine::Conductor& m = c.conductor();
  struct Pass {
    std::vector<std::vector<std::string>> launches;
    std::vector<size_t> copies;
    std::vector<std::vector<LaidOut>> laid;
  };
  const auto read = [&](std::shared_ptr<const mqb::media_tower::Placed> media) {
    m.reset(0);
    for (uint32_t r = 0; r < kCards; ++r) m.card(r).media(0, media);
    ze_null::clear();
    const mqb::prefill::Run run{.request = 0, .ids = placed->ids, .last = true};
    CHECK(!c.copy->read({.runs = {&run, 1}}).lost);
    Pass p;
    for (uint32_t r = 0; r < kCards; ++r) {
      std::istringstream in(ze_null::stream(r));
      p.copies.push_back(0);
      for (std::string line; std::getline(in, line);) p.copies.back() += line.find("copy ") != std::string::npos;
      p.laid.push_back(laid_out(r));
    }
    p.launches = c.asked(media ? "prompt-pictures" : "prompt-no-pictures");
    return p;
  };
  const Pass with = read(placed), without = read(nullptr);
  struct Line {   // rows of a picture that follow each other in a chunk
    uint32_t row = 0;
    std::span<const uint16_t> values;
  };
  std::vector<std::vector<Line>> chunks;   // those with any
  size_t runs = 0;
  for (const mqb::prefill::Chunk& chunk : c.copy->prompt().last_plan().chunks) {
    std::vector<Line> lines;
    for (const mqb::prefill::Part& p : chunk.parts)
      mqb::media_tower::rows_in(placed.get(), p.pos, p.rows, kHidden,
                                [&](uint32_t first, uint32_t, std::span<const uint16_t> values) {
                                  lines.push_back({p.row0 + first, values});
                                });
    runs += lines.size();
    if (!lines.empty()) chunks.push_back(std::move(lines));
  }
  CHECK(chunks.size() == 2 && runs == 7);   // six lines, one of them in two chunks
  for (uint32_t r = 0; r < kCards; ++r) {
    const size_t times = drafts && r + 1 == kCards ? 2 : 1;
    CHECK_EQ(count(with.launches[r], "residual_streams_plain"),
             count(without.launches[r], "residual_streams_plain") + times * chunks.size());
    CHECK_EQ(with.launches[r].size(), without.launches[r].size() + times * chunks.size());
    CHECK_EQ(with.copies[r], without.copies[r] + times * runs);
    CHECK(without.laid[r].empty());
    CHECK_EQ(with.laid[r].size(), times * chunks.size());
    size_t first = 0, drafted = 0;   // the chunks the first block has read, and the drafting layer
    for (const LaidOut& laid : with.laid[r]) {
      const bool draft = laid.reader == "residual_streams_plain";
      CHECK(draft || laid.reader == "residual_streams_step");
      const std::vector<Line>& lines = chunks.at(draft ? drafted++ : first++);
      CHECK_EQ(laid.over.size(), lines.size());   // behind the launch that writes every row
      for (size_t i = 0; i < lines.size(); ++i) {
        CHECK_EQ(laid.over[i].to, behind(laid.rows, size_t(lines[i].row) * kHidden * 2));
        CHECK_EQ(laid.over[i].bytes, std::to_string(lines[i].values.size_bytes()));
        CHECK_EQ(laid.over[i].digest, digest(lines[i].values));
      }
      CHECK_EQ(laid.table, laid.rows);
      CHECK_EQ(laid.ids, kNull);
    }
    CHECK(first == chunks.size() && drafted == (times - 1) * chunks.size());
  }
  mqb::media_tower::Placed bad = *placed;   // rows of another width
  bad.files[0].rows.bf16 = std::make_shared<const std::vector<uint16_t>>(5);
  bool refused = false;
  try {
    m.card(0).media(0, std::make_shared<const mqb::media_tower::Placed>(bad));
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHECK(refused);
  m.reset(0);
}

void rounds(Copy& c) {
  using namespace mqb::speculation;
  mqb::engine::Conductor& m = c.conductor();
  SpeculationEngine& drafters = c.copy->drafters();
  ze_null::clear();
  const uint32_t source = drafters.load(*kind_of(kMtp), {});
  const auto lists = c.asked("draft-lists");   // every card ranks its part of the vocabulary, of the row the last one computes
  CHECK(count(lists[0], "head_rows_best_rows") >= 3 && count(lists[0], "head_rows_best_rows") == count(lists[1], "head_rows_best_rows"));
  CHECK_EQ(count(lists[0], "experts_latent_plan"), size_t(0));
  CHECK_EQ(count(lists[1], "experts_latent_plan"), count(lists[1], "head_rows_best_rows"));
  CHECK_EQ(drafters.facts(source).most, 3u);
  const uint32_t n = std::min(c.ask.requests, 4u);
  const std::vector<uint32_t> ids(300, 5);
  for (uint32_t q = 0; q < n; ++q) {
    m.reset(q);
    const mqb::prefill::Run r{.request = q, .ids = std::span(ids).first(100 + q), .last = true};
    CHECK(!c.copy->read({.runs = {&r, 1}}).lost);
    m.set_pending(q, c.copy->prompt().head(q));
  }
  ze_null::clear();
  for (const uint32_t requests : {1u, n}) {
    std::vector<Ask> asks;
    for (uint32_t q = 0; q < requests; ++q) asks.push_back({.request = q, .pos = m.pos(q), .anchor = m.pending(q), .depth = 3});
    drafters.draft(source, asks);
    for (uint32_t r = 0; r < kCards; ++r) {
      const std::string all = ze_null::stream(r);
      size_t n = 0;
      for (size_t at = 0; (at = all.find("submit ", at)) != std::string::npos; ++at) ++n;
      CHECK_EQ(n, size_t(3));   // a step a draft
    }
    c.asked("draft-" + std::to_string(requests));
    std::vector<std::vector<uint32_t>> rows;
    std::vector<mqb::engine::Run> runs;
    std::vector<mqb::engine::Keep> keeps;
    for (uint32_t q = 0; q < requests; ++q) {
      const mqb::draft_tree::DraftTree o = drafters.offer(source, q);
      rows.push_back({m.pending(q)});
      rows.back().append_range(o.ids);
    }
    uint32_t all = 0;
    for (uint32_t q = 0; q < requests; ++q) {
      runs.push_back({.request = q, .ids = rows[q]});
      keeps.push_back({.request = q, .rows = std::min<uint32_t>(2, uint32_t(rows[q].size())), .next = 9});
      all += uint32_t(rows[q].size());
    }
    m.step(c.list(ListRole::Step, all), runs);
    m.keep(keeps);
    m.settle(0);
    c.asked("round-" + std::to_string(requests));
  }
  drafters.unload(source);
}

// The drafter a start takes where its checkpoint has been downloaded.
void chosen() {
  namespace fs = std::filesystem;
  const fs::path home = fs::temp_directory_path() / "mistral5_card_test", repo = home / "hub" / "models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2";
  fs::create_directories(repo / "refs");
  fs::create_directories(repo / "snapshots" / "main");
  std::ofstream(repo / "refs" / "main") << "main";
  fs::copy_file(B70_TEST_MODELS "/mistral5_dflash/config.json", repo / "snapshots" / "main" / "config.json", fs::copy_options::overwrite_existing);
  setenv("HF_HOME", home.c_str(), 1);
  const FamilyInfo& info = mistral5::family().info();
  CHECK_EQ(mqb::serve::family_drafter(info, "auto", "", {}).kind->number(), mqb::speculation::kMtp);
  const mqb::serve::FamilyDrafter d = mqb::serve::family_drafter(info, "dflash", "", {});
  CHECK_EQ(d.kind->number(), mqb::speculation::kDFlash2);
  CHECK_EQ(d.most, 15u);
  CopyAsk ask;
  d.into(ask);
  CHECK(std::ranges::equal(ask.taps.layers, kMistral5.taps(DrafterKind::DFlash2)) && ask.taps.row_bytes != 0);
}

// A pool that starts with some of its pages and borrows the others. `takes`: from the last card's experts, which lie in host
// memory from then on; else from what the experts leave free, and none moves.
void lending(Copy& c, bool takes) {
  mqb::engine::Conductor& m = c.conductor();
  const uint32_t start = c.ask.pool_pages, step = mistral5::family().pool_growth(c.ask, kCards).step;
  CHECK(step != 0 && start % step == 0);
  uint32_t loans = 0;
  while (m.borrow_pages()) ++loans;
  CHECK_EQ(loans * step, c.copy->share(0).lends().pages);
  CHECK(loans > 0);
  CHECK_EQ(m.pool().total_now(), start + loans * step);
  steps(c);
  for (uint32_t q = 0; q < m.requests(); ++q) m.reset(q);
  read_prompts(c, "prompt12000-lent", {12000}, {});
  for (uint32_t r = 0; r < kCards; ++r) CHECK_EQ(c.copy->share(r).memory().host != 0, takes && r + 1 == kCards);
  const uint32_t layers = apart(c);   // the more experts a layer misses, the fewer places the read ahead has for them
  CHECK(takes ? layers <= mqb::experts::kAheadPlaces : layers > mqb::experts::kAheadBuffers);
  for (uint32_t q = 0; q < m.requests(); ++q) m.reset(q);
  for (uint32_t i = 0; i < loans; ++i) CHECK(m.give_back_pages());
  CHECK_EQ(m.pool().total_now(), start);
  std::printf("the pool: %u pages, %u loans of %u\n", start, loans, step);
}
}  // namespace

int main(int argc, char** argv) {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  if (argc > 1) out_dir = argv[1];
  for (const char* v : {"residual_streams_D3072", "experts_latent_prompt_E512_T10_L768_I2048", "head_rows_best_V131072", "drafter_tap_mean_H3072_HC1"})
    if (!std::filesystem::exists(kernels::path(v))) {
      std::printf("mistral5_card_test: SKIP, the build does not hold %s\n", v);
      return 77;
    }
  constexpr size_t kRoom = size_t(32) << 30;
  for (const uint32_t requests : {1u, 8u}) {
    Copy c({.max_len = kLen, .requests = requests, .pool_pages = 64, .drafter = mqb::speculation::kMtp, .draft_trees = true}, kRoom);
    steps(c);
    chat(c);
    prompts(c);
    pictures(c, true);
    rounds(c);
  }
  for (const uint32_t requests : {1u, 8u}) {
    const CopyAsk::Taps taps{.layers = kMistral5.taps(DrafterKind::DFlash2), .window = UINT32_MAX, .row_bytes = 4096};
    CopyAsk ask{.max_len = kLen, .requests = requests, .pool_pages = 64, .drafter = mqb::speculation::kDFlash2, .draft_trees = true};
    const size_t row = Copy(ask, kRoom).conductor().kv_bytes(1);
    ze_null::clear();   // that copy's lists
    ask.taps = taps;
    Copy c(ask, kRoom);
    CHECK_EQ(c.conductor().kv_bytes(1), row + taps.row_bytes);
    steps(c);
    chat(c);
    prompts(c);
    pictures(c, false);
  }
  {
    Copy c({.max_len = 65536, .requests = 1, .pool_pages = 64}, kRoom);
    deep_prompt(c);
  }
  // the checkpoint in int4; a build that holds the model's kernels holds these
  CHECK(std::filesystem::exists(kernels::path(
      mqb::blocks::RowsLinear{{.form = mqb::blocks::Matrix::Form::Int4, .K = 3072, .N = 9216, .layout = 1}}.binary())));
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("mistral5_card_test." + std::to_string(::getpid()));
  {
    const auto files = mqb::loader::Checkpoint::open(
        mistral5_files::write(dir, B70_TEST_MODELS "/mistral5/params.json", mistral5_files::tensors(mistral5::nano(), true), true));
    Copy c({.max_len = kLen, .requests = 8, .pool_pages = 64, .draft_trees = true}, kRoom, files);
    steps(c);
    chat(c);
    prompts(c);
  }
  std::filesystem::remove_all(dir);
  chosen();
  if (!std::getenv("B70_EXPERTS_RESIDENT")) {   // a placement a test gives lends nothing
    Copy whole({.max_len = kLen, .requests = 1, .pool_pages = 64}, kRoom);
    for (uint32_t r = 0; r < kCards; ++r) CHECK_EQ(whole.copy->share(r).memory().host, size_t(0));
    read_prompts(whole, "prompt12000-whole", {12000}, {});
    CHECK(apart(whole) > mqb::experts::kAheadBuffers);
    const std::vector<uint32_t> steps = whole.copy->prompt().last_orders()[0].steps;
    // a card that misses a few experts a layer: the chunks stand as they did
    size_t most = 0;
    for (uint32_t r = 0; r < kCards; ++r) most = std::max(most, total(whole.copy->share(r).memory()));
    Copy few({.max_len = kLen, .requests = 1, .pool_pages = 64}, most - (size_t(100) << 20));
    size_t away = 0;
    for (uint32_t r = 0; r < kCards; ++r) away += few.copy->share(r).memory().host;
    CHECK(away != 0);
    read_prompts(few, "prompt12000-few", {12000}, {});
    CHECK(few.copy->prompt().last_orders()[0].steps == steps);
  }
  if (!std::getenv("B70_EXPERTS_RESIDENT")) {   // the longest contexts
    const auto lent = [&](CopyAsk ask, size_t room, bool takes) {
      ask.pool_pages = mistral5::family().pool_growth(ask, kCards).start;
      Copy c(ask, room);
      lending(c, takes);
    };
    lent({.max_len = 1048576, .requests = 16, .pool_pages = 512}, kRoom, false);
    // half the pages of one request at its longest at the start: beside the drafting layer the others are the experts'
    lent({.max_len = 1048576, .requests = 16, .pool_pages = 256, .drafter = mqb::speculation::kMtp}, size_t(30) << 30, true);
  }
  std::printf("mistral5_card_test: steps, keeps, a chat, prompts, pictures, drafts and loans on two cards\n");
  return 0;
}
