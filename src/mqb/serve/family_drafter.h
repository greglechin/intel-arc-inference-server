#pragma once
// The drafter beside a model of the registry, as a program's flags name it (--spec, --draft-model, --spec-max): its
// kind, its checkpoint, and what the model's share is asked to hold for it. It names no model.
#include <algorithm>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/loader/snapshot.h"
#include "model/model_family.h"
#include "model/settings.h"
#include "mqb/prefill/cut.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::serve {

// How a copy whose prompt chunks are cut by `cut` and hold what `room` says loads the drafter of `path`.
inline speculation::Load drafter_load(std::string_view path, uint32_t most, bool trees, const prefill::Cut& cut,
                                      const prefill::Room& room) {
  const prefill::Waiting w = prefill::waiting(cut, room);
  return {.path = path, .most = most, .pairs = trees, .aside = {.points = w.points, .rows = w.rows}};
}

struct FamilyDrafter {
  const speculation::Kind* kind = nullptr;   // null: none
  std::string path{};                        // its checkpoint; empty: the model's own head
  uint32_t most = 0;                         // drafts a request at most
  speculation::Wants wants{};
  bool trees = false;                        // its drafts may branch: the model's setting (Choices::draft_trees)
  std::string why{};                         // of --spec auto: why this one
  const char* spec() const {                 // the word --spec has for it: mtp is the model's own head
    return !kind ? "off" : speculation::own_head(kind->number()) ? "mtp" : "dflash";
  }
  // The memory it takes of each of the `cards` cards of a copy made for `ask`, by rank: the kind's own count. Empty: none.
  std::vector<size_t> bytes(const model::ModelFamily& family, const model::CheckpointFacts& checkpoint,
                            const model::CopyAsk& ask, uint32_t cards) const {
    if (!kind) return {};
    std::vector<std::shared_ptr<speculation::Taps>> own;
    std::vector<speculation::Taps*> taps;
    prefill::Room room;
    for (uint32_t r = 0; r < cards; ++r) taps.push_back(own.emplace_back(family.beside(checkpoint, ask, r, cards, room)).get());
    const prefill::Pass pass = ask.pass == model::PromptPass::L0Int8 ? prefill::Pass::L0Int8 : prefill::Pass::L0;
    const speculation::Load load =
        drafter_load(path, most, ask.draft_trees, prefill::cut_of(*family.info().settings, cards, pass, ask.deterministic), room);
    std::string why;
    if (!speculation::own_head(kind->number()) && !kind->fits(taps, load, &why))
      throw std::runtime_error(std::string(kind->name()) + ": " + why);
    return kind->plan(taps, load);
  }
  // What the copy is asked for with it; `this` outlives the ask.
  void into(model::CopyAsk& ask) const {
    if (!kind) return;
    ask.drafter = kind->number();
    ask.draft_most = most;
    ask.draft_trees = trees;
    ask.taps = {.layers = wants.layers, .window = wants.window};
  }
};

// `spec`: auto, off, mtp (the model's own head) or dflash (a drafter with a checkpoint of its own); `draft_model`: that
// checkpoint, empty: the first of the model's that has been downloaded; `spec_max`: --spec-max, none: the kind's own. auto
// takes a downloaded drafter, else the head, else none.
inline FamilyDrafter family_drafter(const model::FamilyInfo& info, const std::string& spec, const std::string& draft_model,
                                    std::optional<uint32_t> spec_max) {
  if (spec_max && *spec_max == 0)
    throw std::runtime_error("--spec-max 0 leaves a drafter no draft: give 1 or more, or --spec off for none");
  const uint32_t most = spec_max.value_or(0);
  FamilyDrafter d;
  d.trees = info.settings->choices.draft_trees;
  if (!draft_model.empty() && spec != "dflash" && spec != "auto")
    throw std::runtime_error("--draft-model names a drafter's checkpoint: use it with --spec dflash or auto");
  if (spec == "off") {
    if (most != 0) throw std::runtime_error("--spec-max caps a drafter's drafts; --spec off has none");
    return d;
  }
  const auto downloaded = [](const std::string& repo) {
    try {
      return !mqb::loader::resolve_snapshot(repo).empty();
    } catch (const std::runtime_error&) {
      return false;
    }
  };
  const auto capped = [&](uint32_t own) {
    if (most > own)
      throw std::runtime_error(std::format("--spec-max {}: {} drafts at most {} ids", most, d.kind->name(), own));
    d.wants.most = d.most = most != 0 ? most : own;
  };
  if (spec == "dflash" || spec == "auto") {
    std::string first;   // what to download
    std::string refusal;
    const auto take = [&](uint32_t number, const std::string& path) {
      const speculation::Kind* const kind = speculation::kind_of(number);
      if (!kind || !std::ranges::contains(info.drafters, number)) return false;
      try {
        d.wants = kind->wants({.path = path, .most = 0});
      } catch (const std::runtime_error& e) {   // a checkpoint of another kind
        refusal = e.what();
        return false;
      }
      kind->check({.path = path, .most = 0}, *info.settings);
      d.kind = kind;
      d.path = path;
      capped(d.wants.most);
      return true;
    };
    if (!draft_model.empty()) {
      const std::string dir = mqb::loader::resolve_snapshot(draft_model);
      for (const uint32_t number : info.drafters)
        if (!speculation::own_head(number) && take(number, dir)) {
          d.why = draft_model + " by --draft-model";
          return d;
        }
      throw std::runtime_error(std::format("--draft-model {}: no drafter of {}{}", draft_model, info.name,
                                           refusal.empty() ? "" : " - " + refusal));
    }
    for (const model::BlockDrafter& entry : info.settings->drafters) {   // each with its repos, the preferred first
      const uint32_t kind = uint32_t(entry.kind);
      if (!speculation::kind_of(kind) || !std::ranges::contains(info.drafters, kind)) continue;
      for (const std::string_view name : entry.repos) {
        const std::string repo(name);
        if (first.empty()) first = repo;
        if (!downloaded(repo) || !take(kind, mqb::loader::resolve_snapshot(repo))) continue;
        d.why = repo + " from the HF cache";
        return d;
      }
    }
    if (spec == "dflash")
      throw std::runtime_error(first.empty() ? std::format("--spec dflash: this build has no such drafter for {}", info.name)
                                             : "--spec dflash needs the drafter: hf download " + first);
    if (!first.empty()) d.why = "no drafter in the HF cache; hf download " + first + " adds it";
  }
  for (const uint32_t number : info.drafters) {
    if (!speculation::own_head(number) || !speculation::kind_of(number)) continue;
    d.kind = speculation::kind_of(number);
    d.wants = d.kind->wants({.path = {}, .most = 0});
    capped(d.wants.most);
    return d;
  }
  if (spec == "mtp") throw std::runtime_error(std::format("--spec mtp: {} has no head that drafts", info.name));
  if (d.why.empty()) d.why = std::format("this build has no drafter for {}", info.name);
  if (most != 0) throw std::runtime_error("--spec-max caps a drafter's drafts, and none runs: " + d.why);
  return d;
}

}  // namespace mqb::serve
