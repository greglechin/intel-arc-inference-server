#pragma once
// A DFlash drafter's origin on its startup line: the release our export was made from and the day it was made (its
// dflash_recipe.json's `source` and `made`), or, for a release loaded as it is (no recipe), the release itself, read
// from its HF cache path. A drafter made from a release that has a newer replacement gets one more line naming the
// repo to download (the model's settings). A recipe without `source` adds nothing.
#include <fstream>
#include <sstream>
#include <string>

#include "common/json.h"
#include "model/settings.h"
#include "mqb/loader/snapshot.h"

namespace cli::drafter_origin {

struct Origin {
  std::string source;   // the release's repo id; "" when not known
  std::string made;     // the export's day (YYYY-MM-DD); "" for a release loaded as it is
};

// The repo id in a recipe's `source` or a snapshot path: an HF cache path (.../models--<org>--<name>/...),
// "<org>/<name>@<revision>", else the string itself.
inline std::string repo_of(const std::string& s) {
  const size_t m = s.find("models--");
  if (m != std::string::npos) {
    const size_t end = s.find('/', m);
    const std::string entry = s.substr(m + 8, end == std::string::npos ? std::string::npos : end - m - 8);
    const size_t sep = entry.find("--");
    return sep == std::string::npos ? entry : entry.substr(0, sep) + "/" + entry.substr(sep + 2);
  }
  return s.substr(0, s.find('@'));
}

// `recipe`: the snapshot's dflash_recipe.json text, "" when it has none; `snapshot_dir`: the drafter's directory.
inline Origin from(const std::string& recipe, const std::string& snapshot_dir) {
  if (recipe.empty())
    return {snapshot_dir.find("models--") != std::string::npos ? repo_of(snapshot_dir) : "", ""};
  const common::json::Value v = common::json::parse(recipe);
  const common::json::Value* source = v.find("source");
  if (!source || !source->is_string()) return {};
  const common::json::Value* made = v.find("made");
  return {repo_of(source->str()), made && made->is_string() ? made->str().substr(0, 10) : ""};
}

// The drafter `model` names (a snapshot directory or a repo id in the HF cache).
inline Origin read(const std::string& model) {
  const std::string dir = mqb::loader::resolve_snapshot(model);
  std::ifstream f(dir + (dir.ends_with('/') ? "" : "/") + "dflash_recipe.json");
  std::stringstream text;
  if (f) text << f.rdbuf();
  return from(text.str(), dir);
}

// The startup line's tail: ", made from <release> on <day>" for our export, "" otherwise.
inline std::string describe(const Origin& o) {
  return o.source.empty() || o.made.empty() ? "" : ", made from " + o.source + " on " + o.made;
}

// The line for a drafter of `model` of origin `o` when a newer one replaces it (the model's settings, a drafter's
// `outdated`), else "".
inline std::string warning(const model::Settings& model, const Origin& o) {
  for (const model::BlockDrafter& d : model.drafters)
    for (const model::Outdated& e : d.outdated)
      if (o.source == e.source)
        return "drafter: an older export (made from " + std::string(e.source.substr(0, e.source.find('/'))) + "'s drafter); " +
               std::string(e.newer) + ": hf download " + std::string(e.repo);
  return "";
}

}  // namespace cli::drafter_origin
