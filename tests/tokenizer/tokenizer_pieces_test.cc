// A long text's encode in pieces on several threads (the tokenizer crate's cut points) gives the ids of the encode on
// one thread (tok::Tokenizer::serial), through encode, encode_plain and encode_extending:
//   tokenizer_pieces_test <tests/tokenizer> <tests/golden/prompts> <tokenizer.json> ...
// "default" names Qwen3.8's (qwen38_snapshot.h). The texts: corpus.txt whole, a ~32k-id chat prompt (the
// template renders with corpus pieces between them, added tokens included) and each golden prompt repeated past
// 64 KiB. Prints the 32k prompt's encode time on one thread and in pieces. A tokenizer.json that does not exist is
// said and skipped; none at all: SKIP (77).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "qwen38_snapshot.h"
#include "tokenizer/tokenizer.h"

namespace {

std::string slurp(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::ostringstream out;
  out << file.rdbuf();
  return out.str();
}

// The largest UTF-8 character boundary <= n.
size_t boundary(const std::string& s, size_t n) {
  while (n > 0 && n < s.size() && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return n;
}

std::vector<std::string> files(const std::string& dir, const std::string& part) {
  std::vector<std::string> out;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    const std::string file = e.path().filename().string();
    if (file.find(part) != std::string::npos && file.ends_with(".txt")) out.push_back(e.path().string());
  }
  std::sort(out.begin(), out.end());
  return out;
}

// The best of three runs of f, in ms.
template <class F>
double best_ms(F&& f) {
  double best = 1e30;
  for (int i = 0; i < 3; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: tokenizer_pieces_test <tests/tokenizer> <tests/golden/prompts> <tokenizer.json> ...\n");
    return 2;
  }
  const std::string dir = argv[1];
  const std::string corpus = slurp(dir + "/corpus.txt");
  CHECK(corpus.size() > 256 * 1024);
  std::vector<std::string> texts = {corpus};
  std::string chat;
  size_t at = 0;
  for (const std::string& path : files(dir, "template_")) {   // a corpus piece, then a render, to ~32k ids
    if (chat.size() > 128 * 1024) break;
    const size_t end = boundary(corpus, std::min(corpus.size(), at + 6000));
    chat += corpus.substr(at, end - at) + slurp(path);
    at = end;
  }
  CHECK(chat.size() > 128 * 1024);
  texts.push_back(chat);
  for (const std::string& path : files(argv[2], "")) {
    const std::string prompt = slurp(path);
    std::string text;
    while (text.size() < 64 * 1024) text += prompt + "\n";
    texts.push_back(text);
  }
  int ran = 0;
  for (int a = 3; a < argc; ++a) {
    const std::string name = argv[a];
    const std::string json = name == "default" ? qwen38_tokenizer() : name;
    if (!std::filesystem::exists(json)) {
      std::printf("tokenizer_pieces_test: %s does not exist, skipped\n", json.c_str());
      continue;
    }
    const tok::Tokenizer pieces(json);
    tok::Tokenizer one(json);
    one.serial();
    size_t ids = 0;
    for (const std::string& text : texts) {
      const std::vector<uint32_t> want = one.encode(text);
      CHECK(pieces.encode(text) == want);
      CHECK(pieces.encode_plain(text) == one.encode_plain(text));
      tok::Tokenizer::Memo memo;
      CHECK(pieces.encode_extending(text, memo) == want);
      ids += want.size();
    }
    const double serial_ms = best_ms([&] { one.encode(chat); });
    const double pieces_ms = best_ms([&] { pieces.encode(chat); });
    std::printf("tokenizer_pieces_test: %s - %zu texts, %zu ids equal; the %zu-id chat prompt %.1f ms on one thread, "
                "%.1f ms in pieces\n",
                json.c_str(), texts.size(), ids, one.encode(chat).size(), serial_ms, pieces_ms);
    ++ran;
  }
  if (ran == 0) {
    std::printf("tokenizer_pieces_test: SKIP - no tokenizer.json\n");
    return 77;
  }
  std::printf("tokenizer_pieces_test OK: %d tokenizers\n", ran);
  return 0;
}
