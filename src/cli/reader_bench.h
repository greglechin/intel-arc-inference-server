#pragma once
// b70-decode --bench for a model of the registry that does not write (model::FamilyInfo::writes): one run of its routes'
// form (model::Routes::sample) read by the copy b70-serve runs, at each length with 1 and 16 sets behind the state; with
// --audio-seconds a made-up clip's tower run, and its rows at the head of the state.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/launches.h"
#include "model/model_family.h"
#include "mqb/engine/launch_times.h"
#include "mqb/media_tower/media.h"
#include "mqb/media_tower/units.h"
#include "mqb/serve/family_copy.h"
#include "mqb/serve/mqb_served.h"

namespace cli {

struct ReaderBenchArgs {
  model::CopyAsk ask;                    // the pass and its chunk, the options
  size_t reserve = 0;
  std::vector<uint32_t> lengths;         // --prefill-length
  std::vector<uint32_t> audio_seconds;   // --audio-seconds
  bool launches = false;                 // each length once more with an event a launch
};

inline double median(std::vector<double> ms) {
  std::ranges::sort(ms);
  return ms[ms.size() / 2];
}

// The launches of a profiled list in their order: layer, kernel, binary and the time on the card; their count.
inline size_t print_launches(const l0::Launches& list) {
  std::print("  per-launch trace: layer, kernel, binary, ms\n");
  for (size_t i = 0; i < list.size(); ++i) std::print("    {} {:.4f}\n", list.labels()[i], list.us(i) / 1e3);
  return list.size();
}

inline int run_reader_bench(const model::ModelFamily& family, const Checkpoint& checkpoint, const ReaderBenchArgs& a) {
  using Clock = std::chrono::steady_clock;
  const auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
  const model::FamilyInfo& info = family.info();
  const std::string name(info.name);
  std::unique_ptr<mqb::media_tower::Units> hears;
  if (!a.audio_seconds.empty()) {
    hears = family.media({.kind = mqb::media_tower::Kind::Audio, .dir = checkpoint.facts().dir, .served = checkpoint.facts().dir});
    if (!hears) throw std::runtime_error("--audio-seconds times an audio encoder, and this checkpoint has none");
  }
  std::vector<std::unique_ptr<mqb::media_tower::Units>> held;
  if (hears) held.push_back(std::move(hears));
  std::vector<mqb::media_tower::Units*> units;
  for (const auto& u : held) units.push_back(u.get());
  const std::unique_ptr<model::Routes> routes = family.routes(checkpoint.facts(), units);

  const std::vector<std::unique_ptr<l0::Context>> own = mqb::serve::open_cards(1);
  std::vector<l0::Context*> cards{own[0].get()};
  model::CopyAsk ask = a.ask;
  ask.media = !units.empty();
  const mqb::media_tower::Tower::Memory tower_takes = units.empty() ? mqb::media_tower::Tower::Memory{} : units[0]->memory();
  const std::vector<size_t> memory{own[0]->memory_bytes() - std::min(own[0]->memory_bytes(), tower_takes.weights + tower_takes.scratch)};
  ask = mqb::serve::fit(family, checkpoint.facts(), ask, memory, a.reserve, MaxLenArg{}, {});
  mqb::serve::MqbServed served(cards, family, *info.settings, checkpoint.facts(), ask);
  const model::FamilyCard::Memory m = served.copy().share(0).memory();
  std::print("{} on {}: weights {:.2f} GB, scratch {:.2f} GB, {}\n", name, own[0]->name(), m.weights / 1e9, m.scratch / 1e9,
             ask.pass == model::PromptPass::L0Int8 ? "l0-int8" : "l0");

  // one run on place 0, read whole
  const auto read = [&](const model::RouteRun& r, const std::shared_ptr<const mqb::media_tower::Placed>& files) {
    const std::vector<std::span<const uint32_t>> ids(r.head_ids.begin(), r.head_ids.end());
    const mqb::prefill::Run run{.request = 0, .ids = r.ids, .last = true, .reach = uint32_t(r.ids.size()), .sets = r.sets,
                       .reads = {.hidden = r.hidden, .head = r.head, .head_ids = ids, .prefix = r.prefix}};
    served.reset(0);
    served.set_media(0, files);
    const auto t0 = Clock::now();
    if (served.copy().read({.runs = {&run, 1}}).lost) throw std::runtime_error("the prompt call lost its run");
    return since(t0);
  };
  const auto timed = [&](const model::RouteRun& r, const std::shared_ptr<const mqb::media_tower::Placed>& files) {
    (void)read(r, files);
    std::vector<double> ms;
    for (int i = 0; i < 5; ++i) ms.push_back(read(r, files));
    return median(std::move(ms));
  };
  const auto launches = [&](const model::RouteRun& r, const std::shared_ptr<const mqb::media_tower::Placed>& files) {
    if (!a.launches) return;
    served.copy().prompt_copy().profile(true);
    const double ms = read(r, files);
    const size_t n = print_launches(served.copy().prompt_copy().launches(0));
    served.copy().prompt_copy().profile(false);
    std::print("pp: {} ids in {:.2f} ms (chunk {}, PROFILED), {} L0 launches\n", r.ids.size(), ms, r.ids.size(), n);
  };

  if (units.empty()) {
    std::print("| tokens | sets | ms | tokens/s |\n|---|---|---|---|\n");
    for (const uint32_t length : a.lengths)
      for (const uint32_t sets : {1u, 16u}) {
        const model::RouteRun r = routes->sample(length, sets);
        const double ms = timed(r, nullptr);
        std::print("| {} | {} | {:.2f} | {:.0f} |\n", length, sets, ms, length / ms * 1e3);
      }
    for (const uint32_t length : a.lengths) launches(routes->sample(length, 1), nullptr);
    return 0;
  }

  const std::unique_ptr<mqb::media_tower::Tower> tower = units[0]->tower(*own[0]);
  const mqb::media_tower::Info& hearing = units[0]->info();
  l0::CmdList list = l0::CmdList::immediate(*own[0]);
  std::print("{}: weights {:.2f} GB, scratch {:.2f} GB\n", hearing.name, tower->memory().weights / 1e9,
             tower->memory().scratch / 1e9);
  std::print("| audio s | rows | front end ms | encode ms | tokens | sets | pass ms |\n|---|---|---|---|---|---|---|\n");
  constexpr uint32_t kRate = 16000;
  for (const uint32_t seconds : a.audio_seconds) {
    if (uint64_t(seconds) * kRate > hearing.bounds.most)
      throw std::runtime_error("--audio-seconds: a clip is 1 to " + std::to_string(hearing.bounds.most / kRate) + " s, not " +
                               std::to_string(seconds));
    std::vector<float> samples(size_t(seconds) * kRate);
    uint64_t r = 0x2545F4914F6CDD1Dull + seconds;
    for (float& x : samples) {
      r ^= r << 13;
      r ^= r >> 7;
      r ^= r << 17;
      x = float(int32_t(r >> 40) - (1 << 23)) / float(1 << 25);   // noise at a quarter of full scale
    }
    const auto f0 = Clock::now();
    const mqb::media_tower::Input input = units[0]->prepare({.kind = mqb::media_tower::Kind::Audio, .samples = samples, .rate = kRate, .channels = 1});
    const double front = since(f0);
    const uint32_t n = input.out.rows();
    const auto rows = std::make_shared<std::vector<uint16_t>>(size_t(n) * hearing.width);
    const mqb::media_tower::Input* const in = &input;
    uint16_t* const out = rows->data();
    std::vector<double> encode;
    for (int i = 0; i < 6; ++i) {
      const auto t0 = Clock::now();
      tower->record({&in, 1}, {&out, 1}, list);
      list.host_synchronize();
      if (i != 0) encode.push_back(since(t0));
    }
    // the clip's rows from token 1 on, the sets behind the state
    const auto placed = std::make_shared<mqb::media_tower::Placed>();
    placed->files.push_back({1, {.kind = mqb::media_tower::Kind::Audio, .grid = input.out, .digest = input.digest, .bf16 = rows}});
    const auto with = [&](uint32_t sets) {
      model::RouteRun run = routes->sample(n + 2 + 32 * sets, sets);
      std::fill_n(run.ids.begin() + 1, n, hearing.layout.pad);
      return run;
    };
    for (const uint32_t sets : {1u, 16u}) {
      const model::RouteRun run = with(sets);
      std::print("| {} | {} | {:.1f} | {:.2f} | {} | {} | {:.2f} |\n", seconds, n, front, median(encode), run.ids.size(), sets,
                 timed(run, placed));
    }
    if (a.launches) {
      l0::Launches ran(*own[0]);
      list.profile(&ran);
      const auto t0 = Clock::now();
      tower->record({&in, 1}, {&out, 1}, list);
      list.host_synchronize();
      const double ms = since(t0);
      list.profile(nullptr);
      const size_t count = print_launches(ran);
      std::print("audio: {} s, {} rows in {:.2f} ms (PROFILED), {} L0 launches\n", seconds, n, ms, count);
    }
    launches(with(1), placed);
  }
  return 0;
}

}  // namespace cli
