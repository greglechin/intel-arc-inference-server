// host only: a tekken.json tokenizer (src/tokenizer/rs/src/tekken.rs) against mistral-common's ids
// (tools/oracle/nemochonk_tok_fixture.py):
//   tekken_test <tests/tokenizer> <the release's tekken.json>
//   - texts: words, digits past the length the reader groups itself, white space, scripts, emoji, and the special ids'
//     names written in text, which encode_plain keeps as text; every text decodes back;
//   - encode reads the names as their ids, encode_extending equals it, decode keeps [THINK] and [/THINK] when the
//     control ids are left out;
//   - bytes that are not UTF-8, and corpus.txt by count and hash, on one thread and in pieces.
// The cut-down mistral5_tekken.json is in the tree; without the release's file the cases on it are left out and the
// test says so and exits 77.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "tokenizer/streamer.h"
#include "tokenizer/tokenizer.h"

namespace {

using json = nlohmann::json;
using Ids = std::vector<uint32_t>;

std::string slurp(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  CHECK(file.good());
  std::ostringstream out;
  out << file.rdbuf();
  return out.str();
}

std::string fnv(const Ids& ids) {
  uint64_t h = 14695981039346656037ull;
  for (const uint32_t id : ids)
    for (int b = 0; b < 4; ++b) h = (h ^ (id >> (8 * b) & 0xFF)) * 1099511628211ull;
  char text[17];
  std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
  return text;
}

void texts(const tok::Tokenizer& t, const json& cases) {
  for (const json& c : cases) {
    const std::string text = c.at("text").get<std::string>();
    const Ids ids = t.encode_plain(text);
    if (ids != c.at("ids").get<Ids>()) std::fprintf(stderr, "text: %s\n", c.at("text").dump().c_str());
    CHECK(ids == c.at("ids").get<Ids>());
    CHECK(t.decode(ids) == text);
    tok::Streamer s(t);
    std::string streamed;
    for (const uint32_t id : ids) streamed += s.push(id);
    CHECK(streamed + s.flush() == text);
  }
  CHECK((t.encode("<s>[INST][/INST][THINK][/THINK]</s>") == Ids{1, 3, 4, 34, 35, 2}));
  const std::string turn = "<s>[INST]Say [IMG and 12345.[/INST]";
  Ids want = {1, 3};
  for (const uint32_t id : t.encode_plain("Say [IMG and 12345.")) want.push_back(id);
  want.push_back(4);
  CHECK(t.encode(turn) == want);
  tok::Tokenizer::Memo memo;
  CHECK(t.encode_extending(turn, memo) == want);
  CHECK(t.encode_extending(turn + "[THINK]so[/THINK]done</s>[INST]more[/INST]", memo) ==
        t.encode(turn + "[THINK]so[/THINK]done</s>[INST]more[/INST]"));
  CHECK(t.decode({1, 3, 34, 35, 2}) == "<s>[INST][THINK][/THINK]</s>");
  CHECK(t.decode({1, 3, 34, 35, 2}, true) == "[THINK][/THINK]");
  CHECK(t.leading_specials() == 1000 && t.byte_level());
  CHECK(t.token_to_id("[TOOL_CALLS]") == 9u && t.id_to_token(9) == "[TOOL_CALLS]" && t.id_to_token(1255) == "\xFF");
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 3);
  const std::string dir = argv[1];
  const json cases = json::parse(slurp(dir + "/tekken_cases.json"));
  texts(tok::Tokenizer(dir + "/mistral5_tekken.json"), cases.at("tiny"));
  if (!std::filesystem::exists(argv[2])) {
    std::printf("tekken_test: the cut-down file passed; SKIP the release's, not found\n");
    return 77;
  }
  tok::Tokenizer t(argv[2]);
  CHECK(t.vocab_size() == 262144);
  texts(t, cases.at("release"));
  for (const json& c : cases.at("bytes")) {
    std::string bytes;
    const std::string hex = c.at("hex").get<std::string>();
    for (size_t i = 0; i < hex.size(); i += 2) bytes += static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16));
    CHECK(t.encode(bytes, false, /*replace_invalid_utf8=*/true) == c.at("ids").get<Ids>());
  }
  const std::string corpus = slurp(dir + "/corpus.txt");
  for (const bool serial : {false, true}) {
    if (serial) t.serial();
    const Ids ids = t.encode_plain(corpus);
    CHECK_EQ(ids.size(), cases.at("corpus").at("n").get<size_t>());
    CHECK(fnv(ids) == cases.at("corpus").at("fnv").get<std::string>());
  }
  std::printf("tekken_test: ok\n");
  return 0;
}
