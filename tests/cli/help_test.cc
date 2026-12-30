// The --help of b70-serve and b70-decode: no flag's text names a model, its repo or its maker (the table at the end of
// both does, from the registry and the settings), and every model of the registry has its row there. Host only.
#include <cctype>
#include <cstdio>
#include <set>
#include <string>
#include <string_view>
#include <utility>

#include "check.h"
#include "cli/decode_flags.h"
#include "cli/model_table.h"
#include "cli/serve_flags.h"
#include "model/registry.h"
#include "model/settings.h"

namespace {

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = char(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

// `word` in `text` as a word of its own: no letter or digit on either side.
bool says(const std::string& text, const std::string& word) {
  const auto alnum = [&](size_t i) { return i < text.size() && std::isalnum(static_cast<unsigned char>(text[i])); };
  for (size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1))
    if (!(at && alnum(at - 1)) && !alnum(at + word.size())) return true;
  return false;
}

// What a text would name a model by: its name, the name's words that are a model's own ("Qwen3.8", "Qwen", "Inkling"),
// and its drafters' repos, their makers and leaves.
std::set<std::string> names() {
  std::set<std::string> out;
  for (const model::Settings* const s : model::kAllSettings) {
    const std::string name = lower(s->name);
    out.insert(name);
    const std::string first = name.substr(0, name.find_first_of(" -"));
    out.insert(first);
    if (const std::string stem = first.substr(0, first.find_first_of("0123456789")); stem.size() > 2) out.insert(stem);
    for (const std::string_view part : {"flash", "glimmer", "omni"})
      if (says(name, std::string(part))) out.insert(std::string(part));
    for (const model::BlockDrafter& d : s->drafters)
      for (const std::string_view repo : d.repos) {
        const size_t slash = repo.find('/');
        out.insert(lower(repo));
        out.insert(lower(repo.substr(0, slash)));
        out.insert(lower(repo.substr(slash + 1)));
      }
  }
  return out;
}

}  // namespace

int main() {
  const std::set<std::string> words = names();
  CHECK(words.contains("qwen") && words.contains("inkling") && words.contains("d1") && words.contains("urakozz"));
  int bad = 0;
  for (const auto& [program, help] : {std::pair{"b70-serve", cli::flags::help<cli::serve::Flags>(18)},
                                      std::pair{"b70-decode", cli::flags::help<cli::decode::Flags>(17)}}) {
    const std::string text = lower(help);
    for (const std::string& word : words)
      if (says(text, word)) {
        std::fprintf(stderr, "%s --help: a flag's text names '%s'\n", program, word.c_str());
        ++bad;
      }
  }
  CHECK_EQ(bad, 0);

  const std::string table = cli::model_table(model::families());
  for (const model::ModelFamily* const f : model::families())
    CHECK(table.contains("\n  " + std::string(f->info().name) + " "));
  for (size_t at = 0, next; at < table.size(); at = next + 1) {
    next = table.find('\n', at);
    CHECK(next - at <= 100);
  }
  std::fputs(table.c_str(), stdout);
  std::printf("help_test ok\n");
  return 0;
}
