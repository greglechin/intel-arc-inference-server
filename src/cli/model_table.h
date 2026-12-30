#pragma once
// What --help says of the models of this build, read from the registry and each model's settings: the flags' texts name
// no model, this table does. Host only: it reads no checkpoint and opens no card.
#include <cstddef>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "common/enum_reflect.h"
#include "model/model_family.h"
#include "model/settings.h"

namespace cli {

// The models' names in one sentence's parentheses, wrapped at `width` behind `indent`; `start`: the columns the first
// line has taken already.
inline std::string model_names(std::span<const model::ModelFamily* const> families, size_t indent, size_t start,
                               size_t width = 100) {
  std::string out;
  size_t at = start;
  for (size_t i = 0; i < families.size(); ++i) {
    const std::string word = std::string(families[i]->info().name) + (i + 1 < families.size() ? "," : "");
    if (i && at + 1 + word.size() > width) {
      out += "\n" + std::string(indent, ' ');
      at = indent;
    } else if (i) {
      out += " ";
      ++at;
    }
    out += word;
    at += word.size();
  }
  return out;
}

inline std::string model_table(std::span<const model::ModelFamily* const> families) {
  const auto row = [](std::string_view name, std::string_view cards, std::string_view pairs, std::string_view drafters,
                      std::string_view takes, std::string_view int8, std::string_view loop) {
    std::string line = std::format("  {:<23}{:<7}{:<7}{:<21}{:<16}{:<14}{}", name, cards, pairs, drafters, takes, int8, loop);
    line.erase(line.find_last_not_of(' ') + 1);
    return line + "\n";
  };
  std::string out = "\nThe models of this build:\n\n" + row("model", "cards", "pairs", "drafters", "takes", "int8 faster", "loop");
  std::string repos, options;
  for (const model::ModelFamily* const f : families) {
    const model::FamilyInfo& info = f->info();
    const model::Settings& s = *info.settings;
    std::string cards, drafters, takes, int8 = "-", loop = "-", pairs = "-";
    for (const uint32_t n : s.cards()) cards += std::format("{}{:d}", cards.empty() ? "" : ", ", n);
    if (const model::Split* two = s.splits.find(2); two && two->pairs_from) pairs = std::format("{:d}", two->pairs_from);
    for (const uint32_t k : info.drafters)
      drafters += std::format("{}{}", drafters.empty() ? "" : ", ", common::enum_name(model::DrafterKind(k)));
    if (s.media.image) takes = "pictures";
    if (s.media.audio) takes += takes.empty() ? "sound" : ", sound";
    if (s.prompt.int8)
      int8 = std::string(s.prompt.int8->faster) + (s.prompt.int8->cache ? " *" : "");
    if (s.sampling.presence)
      loop = std::format("{:g} / {:g}", s.sampling.presence->thinking_off, s.sampling.presence->thinking_on);
    out += row(info.name, cards, pairs, drafters.empty() ? "-" : drafters, takes.empty() ? "-" : takes, int8, loop);
    for (const model::BlockDrafter& d : s.drafters)
      if (d.repos.size() != 0)
        repos += std::format("  {:<23}{:<8}{}\n", info.name, common::enum_name(d.kind), d.repos[0]);
    if (!info.options.empty()) {
      options += std::format("  {:<23}", info.name);
      for (const std::string_view o : info.options) options += std::format("--{} ", o);
      options.back() = '\n';
    }
  }
  out += "\n"
         "  cards: how many one copy of the model can be split over. pairs: from so many requests on, four\n"
         "  cards are two pairs. drafters: mtp and dspark come with the model, the others have a checkpoint\n"
         "  of their own. takes: beside text. int8 faster: how much faster --prefill-backend l0-int8 reads a\n"
         "  prompt (*: it turns on --kv-cache int8). loop: the presence_penalty of a sampled request that\n"
         "  names none, with thinking off / on.\n";
  if (!repos.empty()) out += "\nDrafter checkpoints (the first of a kind's that --spec takes from the HF cache):\n" + repos;
  if (!options.empty()) out += "\nFlags only these models take:\n" + options;
  return out;
}

}  // namespace cli
