// Every binary a model asks for is in the build: any model of the registry with its real checkpoint, on the driver that
// is not there (l0/ze_null.h). The names are gathered as the engine asks for them (kernels::record_asked), by a load or
// by a question whether the binary is built, while a copy is made and then walked: the prompt pass at several lengths
// and numbers of requests, up to a long prompt; every list of every card's table, at the start and at the deepest
// position; a chat saved and loaded; rounds of a drafter; files through the model's towers. A name that no file answers
// fails the test (the exceptions: at the end of main). It needs every binary built: a kernel directory without its list
// (kernels.list) skips it, as a checkpoint that is not there does.
//   family_kernels_test <snapshot> [--once] [--counts] [--picture F] [--sound F] and family_run.h's options
// --once: the first walk alone, of every request at a common length. --counts: the lists of 5 to 7 and 9 to 15 requests
// too, for a model that names binaries by the number of requests in a list.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "golden/family_run.h"
#include "kernel_manifest.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/ze_null.h"
#include "mqb/media_tower/engine.h"
#include "mqb/media_tower/start.h"
#if __has_include("model/qwen4/qwen4_null.h")
#include "model/qwen4/qwen4_null.h"
#endif

namespace {
using namespace family;

struct Files {
  std::string picture, sound;
};

// Prompts of one request and of several, short and as long as the copy holds; a state kept inside one.
void prompts(Run& t) {
  const uint32_t end = t.ask().max_len - 256, R = t.requests();
  const Ids ids(end, 1);
  const std::span<const uint32_t> all(ids);
  const bool writes = t.family().info().writes;
  const std::array<uint32_t, 1> row{0};
  const auto read = [&](std::span<mqb::prefill::Run> runs) {
    for (mqb::prefill::Run& r : runs) {
      t.reset(r.request);
      if (!writes) r.reads.head = row;   // a model that does not write answers by rows its pass hands back
    }
    t.read(runs);
    if (writes)
      for (const mqb::prefill::Run& r : runs) t.head(r.request);
  };
  for (const uint32_t n : {1u, 2u, 65u, 300u, 1025u, 5000u}) {
    if (!writes && n > 1025) continue;   // a run that is answered by its rows lies in one chunk
    mqb::prefill::Run one{.request = 0, .ids = all.first(n), .last = true};
    read({&one, 1});
  }
  for (const uint32_t n : {2u, 4u, 8u, R}) {
    if (n > R) continue;
    for (const uint32_t each : {1u, 64u, 700u}) {
      if (!writes && n * each > 1024) continue;
      std::vector<mqb::prefill::Run> runs;
      for (uint32_t q = 0; q < n; ++q) runs.push_back({.request = q, .ids = all.first(each + q), .last = true});
      read(runs);
    }
  }
  if (!writes) {
    // one state read with two continuations behind it, each answered by its last row
    std::vector<int32_t> sets(300, -1);
    std::ranges::fill(sets.begin() + 200, sets.begin() + 250, 0);
    std::ranges::fill(sets.begin() + 250, sets.end(), 1);
    const std::array<uint32_t, 2> last{249, 299};
    t.reset(0);
    const mqb::prefill::Run run{.request = 0, .ids = all.first(sets.size()), .last = true, .sets = sets,
                               .reads = {.head = last}};
    t.read({&run, 1});
    return;
  }
  // as far as the copy goes, in two calls, with a snapshot point
  const uint32_t cut = end / 2 / 64 * 64, point = (end - 64) / 64 * 64;
  t.reset(0);
  const mqb::prefill::Run first{.request = 0, .ids = all.first(cut), .reach = end};
  t.read({&first, 1});
  std::vector<uint8_t> state(t.conductor().state_bytes()), kv(t.conductor().kv_bytes(point));
  const mqb::prefill::Run rest{.request = 0, .ids = all.subspan(cut), .last = true, .snaps = {&point, 1}};
  t.read({&rest, 1}, [&](uint32_t, uint32_t at) {
    t.conductor().save_snapshot(0, at, state.data());
    t.conductor().save_kv(0, 0, at, kv.data());
  });
  t.conductor().copier().save_wait();
  t.head(0);
}

// A step whose rows a sampler reads (a sampled request, a JSON answer, a strict tool call) runs its list with the list of
// best ids of as many rows behind it: a table without one refuses such a request. Its role is asked for here, since a
// family that leaves it out where the binary is not built passes every question about names.
void roles(Run& t) {
  for (uint32_t r = 0; r < t.card_count(); ++r) {
    const std::span<const model::ListRow> table = t.copy().share(r).lists();
    for (const model::ListRow& row : table)
      if ((row.role == model::ListRole::Step || row.role == model::ListRole::Tree) && row.logits &&
          std::ranges::none_of(table, [&](const model::ListRow& best) {
            return best.role == model::ListRole::Best && best.rows == row.rows;
          }))
        throw std::runtime_error("card " + std::to_string(r) + " has no list of best ids for " + std::to_string(row.rows) +
                                 " rows: a request whose rows a sampler reads is refused");
  }
}

// Every list of every card's table, recorded for a step at the start of a request and for one at its last position.
void lists(Run& t) {
  roles(t);
  for (uint32_t r = 0; r < t.card_count(); ++r) {
    model::FamilyCard& share = t.copy().share(r);
    const std::span<const model::ListRow> table = share.lists();
    for (uint32_t l = 0; l < table.size(); ++l) {
      const model::ListRow& row = table[l];
      const uint32_t places = row.most == 0 ? 1 : !row.bound ? 0 : row.deal.empty() ? row.most : uint32_t(row.deal.size());
      if (places > t.requests()) continue;
      for (uint32_t variant = 0; variant < row.variants; ++variant)
        for (const uint32_t reach : {row.from, row.upto != 0 ? row.upto - 1 : t.ask().max_len - 1}) {
          model::ListKey key{.list = l, .variant = variant, .n = uint8_t(places)};
          for (uint32_t q = 0; q < places; ++q) key.requests[q] = uint8_t(q);
          share.words(key);
          l0::CmdList list = row.grouped ? l0::CmdList::regular_grouped(t.card(r)) : l0::CmdList::regular(t.card(r));
          share.record(key, reach, list);
          list.close();
        }
    }
  }
}

// A chat moved through host memory into another request.
void chats(Run& t) {
  const Ids ids(300, 1);
  t.prompt(0, ids);
  t.write(0, 1, 4);
  t.load(t.requests() - 1, t.save(0));
}

// Rounds of the drafter: a request alone and every request, with as many drafts as it gives and with one.
void rounds(Run& t) {
  mqb::speculation::SpeculationEngine& d = t.copy().drafters();
  const Ids ids(1025, 1);
  for (const uint32_t n : {1u, 2u, t.requests()}) {
    if (n > t.requests()) continue;
    for (uint32_t q = 0; q < n; ++q) t.prompt(q, ids);
    for (const uint32_t most : {t.ask().draft_most, 3u, 1u})
      for (uint32_t round = 0; round < 3; ++round) {
        uint32_t depth = std::min(most, t.ask().draft_most), m = n;
        std::vector<uint32_t> who;
        for (uint32_t q = 0; q < m; ++q) who.push_back(q);
        for (;; who.pop_back(), --m) {
          CHECK(m != 0);
          uint32_t deep = depth;
          while (deep > 0 && t.list(std::vector<uint32_t>(m, deep + 1), who) < 0) --deep;
          if (deep > 0) {
            depth = deep;
            break;
          }
        }
        std::vector<mqb::speculation::Ask> asks;
        for (const uint32_t q : who) asks.push_back({.request = q, .pos = t.cards().pos(q), .anchor = 1, .depth = depth});
        // the pass's lists are recorded and run; a block drafter's answer is a kernel's, which the driver that is not
        // there leaves empty, and the drafter says so
        bool drafted = true;
        try {
          d.draft(t.source(), asks);
        } catch (const std::exception& e) {
          if (std::string_view(e.what()).find("was drafted 0 ids") == std::string_view::npos) throw;
          drafted = false;
        }
        std::vector<Ids> blocks;
        std::vector<std::vector<uint8_t>> nodes;
        for (const mqb::speculation::Ask& a : asks) {
          Ids offered(depth, 1);
          if (drafted) {
            const mqb::draft_tree::DraftTree offer = d.offer(t.source(), a.request);
            offered.assign(offer.ids.begin(), offer.ids.end());
          }
          blocks.push_back(join({&a.anchor, 1}, offered));
          nodes.emplace_back(offered.size(), uint8_t(0));
          for (uint32_t i = 0; i < offered.size(); ++i) nodes.back()[i] = uint8_t(i);
        }
        std::vector<mqb::berghain::Run> runs;
        for (uint32_t i = 0; i < m; ++i) runs.push_back({who[i], blocks[i], {}});
        const Ids next = t.step(runs);
        std::vector<mqb::berghain::Keep> keeps;
        for (uint32_t i = 0, row = 0; i < m; row += uint32_t(blocks[i].size()), ++i) {
          if (drafted) d.checked(t.source(), who[i], nodes[i], {});
          keeps.push_back({who[i], 0, next[row], {}});
        }
        t.keep(keeps);
      }
  }
}

std::vector<uint8_t> bytes_of(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.good());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// One walk of a copy of `requests` requests (0: the most) of `each` positions. `lists_only`: the lists alone.
void walk(Args args, const Files& files, uint32_t requests, uint32_t each, bool free, bool lists_only = false) {
  args.requests = requests;
  args.free = free;
  const std::string dir = snapshot_of(args);
  const cli::Checkpoint checkpoint(dir);
  const model::ModelFamily& model = family_of(args, checkpoint);
  // the towers of the files given, on the first card beside the copy
  std::optional<mqb::media_tower::Start> towers;
  size_t beside = 0;
  if (model.info().media && !(files.picture.empty() && files.sound.empty())) {
    towers.emplace(model, checkpoint.facts(), mqb::media_tower::Asked{.vision = files.picture.empty() ? "off" : "on"});
    std::vector<size_t> free_bytes(args.cards, SIZE_MAX / 2);
    towers->place(free_bytes);
    beside = towers->bytes().at(0);
  }
  Run t(args, each, 1, towers.has_value(), beside);
  std::shared_ptr<mqb::media_tower::Engine> engine;
  if (towers) {
    std::vector<l0::Context*> cards;
    for (uint32_t r = 0; r < t.card_count(); ++r) cards.push_back(&t.card(r));
    engine = towers->open(cards);   // none: the checkpoint has no tower of the files given
    const std::pair<mqb::media_tower::Kind, const std::string*> kinds[] = {{mqb::media_tower::Kind::Image, &files.picture},
                                                                          {mqb::media_tower::Kind::Audio, &files.sound}};
    for (const auto& [kind, path] : kinds) {
      if (path->empty() || !engine || !engine->takes(kind)) continue;
      const std::vector<uint8_t> data = bytes_of(*path);
      const mqb::media_tower::File file{.kind = kind, .bytes = data,
                                        .format = kind == mqb::media_tower::Kind::Audio ? "wav" : ""};
      const mqb::media_tower::Rows rows = engine->encode(file, engine->probe(file), [] { return false; });
      const mqb::media_tower::Layouts layouts = engine->layouts();
      const Ids ids = join(Ids{1, layouts.at(size_t(kind)).pad}, Ids{1, 1});
      const mqb::media_tower::Placed placed = mqb::media_tower::place(ids, {&rows, 1}, layouts);
      t.reset(0);
      t.media(0, std::make_shared<const mqb::media_tower::Placed>(placed));
      mqb::prefill::Run run{.request = 0, .ids = placed.ids, .last = true};
      const std::array<uint32_t, 1> row{0};
      if (!model.info().writes) run.reads.head = row;
      t.read({&run, 1});
      if (model.info().writes) t.head(0);
      t.media(0, nullptr);
    }
  }
  if (lists_only) return lists(t);
  prompts(t);
  if (!model.info().writes) return;
  lists(t);
  chats(t);
  if (t.drafts()) rounds(t);
}
// Whether a name that no file answers is one the engine asks for and goes on without in every build.
bool probe(const std::string& name) {
  const auto built = [](const std::string& n) { return std::filesystem::exists(kernels::path(n)); };
  // kernels::experts::int8_quantiser asks at one width for each N in turn until one is built
  constexpr std::string_view quantiser = "experts_prompt_int8_gate_up_K";
  if (name.starts_with(quantiser)) {
    const std::string at = name.substr(0, name.rfind("_N") + 2);
    return std::ranges::any_of(std::array{"512", "640", "1024", "1280"}, [&](const char* n) { return built(at + n); });
  }
  // kernels::variant_for: a second binary for one use beside the one bound, with the same entries and bytes, and the
  // one bound where there is none. The uses:
  for (const std::string_view use : {"tp_",        // a card of several that share a model (KernelSet)
                                     "short_",     // a prompt's few rows on several cards
                                     "rows256_",   // muse's prompt calls of 256 rows
                                     "wave_"})     // Qwen3.8's flash attention far into a prompt
    if (name.starts_with(use)) return built(name.substr(use.size()));
  // one launch in place of several, built at some row counts and asked at every one. The number behind `key`:
  const auto number = [&](std::string_view key) {
    const size_t at = name.rfind(key);   // "_S" stands in "_SPLIT" too
    return at == std::string::npos ? 0u : uint32_t(std::stoul(name.substr(at + key.size())));
  };
  // Inkling's controllers as one launch (kernels::residual::conv_mix_one): built for three streams from 7 rows on
  if (name.starts_with("residual_conv_mix_") && name.contains("_ONE_M"))
    return number("_S") != 3 || number("_ONE_M") < 7;
  // ... and its decode's sum between the cards with the convolution behind it: built at 1 and 2 rows
  if (name.starts_with("cards_step_M") && (name.ends_with("_CONV") || name.ends_with("_CONV_ROWS")))
    return number("cards_step_M") >= 3;
  // the keys and values of a drafting layer behind a step over several requests: built for 16 rows of 4 requests. At any
  // other size each request's rows have a launch of their own, side by side
  if (name.starts_with("attention_step_prep_M") && name.contains("_S1") && name.contains("_RUNS")) {
    const uint32_t rows = number("attention_step_prep_M"), runs = number("_RUNS");
    std::string own = name;
    own.replace(own.find("_M"), 2 + std::to_string(rows).size(), "_M1");
    own.erase(own.find("_RUNS"), 5 + std::to_string(runs).size());
    return !(rows == 16 && runs == 4) && built(own);
  }
  // muse's post-add and norm as one launch among several cards: one row takes the three launches
  return name == "residual_step_fp32_post_row_M1_TP";
}
}  // namespace

int main(int argc, char** argv) {
  Files files;
  bool once = false, counts = false;
  const Args args(argc, argv, [&](int& i) {
    const std::string_view a = argv[i];
    if (a == "--once") return once = true;
    if (a == "--counts") return counts = true;
    if ((a != "--picture" && a != "--sound") || i + 1 >= argc) return false;
    (a == "--picture" ? files.picture : files.sound) = argv[++i];
    return true;
  });
  if (args.files.empty()) {
    std::fprintf(stderr, "usage: family_kernels_test <snapshot> [--once] [--counts] [--picture F] [--sound F] and family_run.h's options\n");
    return 2;
  }
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::cards(args.cards, 33557000000ull);
#if __has_include("model/qwen4/qwen4_null.h")
  qwen4_null::load_checks();
#endif
  if (!std::filesystem::exists(kernels::kernel_dir() + "/kernels.list")) {
    std::printf("SKIP: not every binary of the build is built (no kernels.list)\n");
    return 77;
  }
  const cli::Checkpoint checkpoint(snapshot_of(args));
  const model::FamilyInfo& info = family_of(args, checkpoint).info();
  // a form the model has not is no start of its
  if (!std::ranges::contains(info.settings->cards(), args.cards) || (args.int8_pass && !std::ranges::contains(info.passes, model::PromptPass::L0Int8)) ||
      (args.int8_kv && !std::ranges::contains(info.kv_forms, model::KvForm::Int8))) {
    std::printf("SKIP: %s has no such start\n", std::string(info.name).c_str());
    return 77;
  }

  if (!args.draft.empty() && args.draft != "own") {
    try {
      (void)mqb::loader::resolve_snapshot(args.draft);
    } catch (const std::runtime_error& e) {
      std::printf("SKIP: %s\n", e.what());
      return 77;
    }
  }

  std::set<std::string> asked;
  kernels::record_asked(&asked);
  std::string failed;
  try {
    const uint32_t common = std::min(16384u, info.trained_context);
    walk(args, files, 0, common, true);
    if (!once) {
      // one request alone, far into a long prompt; and its lists that keep every bit
      walk(args, files, 1, std::min(131072u, info.trained_context), true);
      walk(args, files, 1, common, false);
      // drafts that branch, where the model's settings leave them straight
      if (!args.draft.empty() && !info.settings->choices.draft_trees) {
        Args trees = args;
        trees.trees = true;
        walk(trees, files, 0, common, true);
      }
      if (counts)
        for (const uint32_t n : {5u, 6u, 7u, 9u, 10u, 11u, 12u, 13u, 14u, 15u}) walk(args, files, n, common, true, true);
    }
  } catch (const std::exception& e) {
    failed = e.what();
  }
  kernels::record_asked(nullptr);
  // the int8 weights a pass reads from a repository of their own, not downloaded: a checkpoint that is not there
  if (failed.contains("not in local HF cache")) {
    std::printf("SKIP: %s\n", failed.c_str());
    return 77;
  }

  // A name that no file answers fails, but for probe()'s. A build whose manifest holds no extra_ name, or a run that
  // leaves those binaries aside (B70_EXTRA_KERNELS=0), does not make every name the engine asks for on purpose: there a
  // name the manifest does not declare is printed, and passes.
  const char* const extra = std::getenv("B70_EXTRA_KERNELS");
  const bool whole = (!extra || std::string_view(extra) != "0") &&
                     std::ranges::any_of(kernel_manifest(), [](const std::string& n) { return n.starts_with("extra_"); });
  uint32_t missing = 0, others = 0;
  for (const std::string& name : asked) {
    if (std::filesystem::exists(kernels::path(name)) || probe(name)) continue;
    if (!whole && !kernel_declared(name))
      ++others, std::printf("not made by this build: %s\n", name.c_str());
    else
      ++missing, std::printf("MISSING %s (%s)\n", name.c_str(), kernels::path(name).c_str());
  }
  std::printf("%zu binaries asked for, %u missing, %u this build does not make\n", asked.size(), missing, others);
  if (!failed.empty()) std::printf("FAIL: %s\n", failed.c_str());
  if (missing != 0 || !failed.empty()) return 1;
  std::printf("family_kernels_test OK\n");
  return 0;
}
