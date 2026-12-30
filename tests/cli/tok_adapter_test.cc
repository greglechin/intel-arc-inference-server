// TokAdapter, the tokenizer behind b70-serve: several chats' prompts encoded at the same moment on threads of their
// own give the ids of one prompt after the other, turn by turn, for rendered prompts and prompts in pieces, also with
// more chats at once than there are memos; and a chat's next prompt goes on in its own memo (counted):
//   tok_adapter_test <tests/tokenizer>
// The tokenizer is Qwen3.8's (qwen38_snapshot.h); where it is not there: SKIP (77).
#include <barrier>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "cli/tok_adapter.h"
#include "qwen38_snapshot.h"

namespace {

using Ids = std::vector<uint32_t>;

std::string slurp(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::ostringstream out;
  out << file.rdbuf();
  return out.str();
}
// `n` bytes of the corpus from `at`, cut at UTF-8 character boundaries
std::string piece(const std::string& corpus, size_t at, size_t n) {
  const auto boundary = [&](size_t i) {
    while (i < corpus.size() && (static_cast<unsigned char>(corpus[i]) & 0xC0) == 0x80) ++i;
    return i;
  };
  const size_t a = boundary(at % (corpus.size() - n - 8));
  return corpus.substr(a, boundary(a + n) - a);
}

constexpr uint32_t kTurns = 6;

// chat `c`'s prompt at `turn`, as pieces: one system prompt for every chat, then the chat's own turns
std::vector<mqb::chat::PromptPiece> chat_pieces(const std::string& corpus, uint32_t c, uint32_t turn) {
  std::vector<mqb::chat::PromptPiece> p;
  p.push_back({"<|im_start|>", true});
  p.push_back({"system\n" + piece(corpus, 0, 6000), false});
  p.push_back({"<|im_end|>\n", true});
  for (uint32_t t = 0; t <= turn; ++t) {
    p.push_back({"<|im_start|>", true});
    p.push_back({"user\n" + piece(corpus, 7001 * (c + 1) + 1303 * t, 900 + 37 * c), false});
    p.push_back({"<|im_end|>\n<|im_start|>", true});
    if (t < turn) {
      p.push_back({"assistant\n" + piece(corpus, 5003 * (c + 1) + 977 * t, 1500), false});
      p.push_back({"<|im_end|>\n", true});
    } else {
      p.push_back({"assistant\n", false});
    }
  }
  return p;
}
std::string chat_text(const std::string& corpus, uint32_t c, uint32_t turn) {
  std::string text;
  for (const mqb::chat::PromptPiece& p : chat_pieces(corpus, c, turn)) text += p.text;
  return text;
}

// every chat's ids at every turn through `encode(chat, turn)`: the chats of a turn one after the other, or each on a
// thread of its own, started together
template <class Encode>
std::vector<std::vector<Ids>> run(uint32_t chats, bool together, Encode&& encode) {
  std::vector<std::vector<Ids>> ids(chats, std::vector<Ids>(kTurns));
  for (uint32_t turn = 0; turn < kTurns; ++turn) {
    if (!together) {
      for (uint32_t c = 0; c < chats; ++c) ids[c][turn] = encode(c, turn);
      continue;
    }
    std::barrier start(chats);
    std::vector<std::thread> threads;
    for (uint32_t c = 0; c < chats; ++c)
      threads.emplace_back([&, c] {
        start.arrive_and_wait();
        ids[c][turn] = encode(c, turn);
      });
    for (std::thread& t : threads) t.join();
  }
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: tok_adapter_test <tests/tokenizer>\n");
    return 2;
  }
  const std::string json = qwen38_tokenizer();
  if (!std::filesystem::exists(json)) {
    std::printf("SKIP: %s does not exist\n", json.c_str());
    return 77;
  }
  const std::string corpus = slurp(std::string(argv[1]) + "/corpus.txt");
  CHECK(corpus.size() > 64 * 1024);
  const tok::Tokenizer plain(json);   // the reference: every prompt encoded whole, no memo

  for (const uint32_t chats : {4u, 20u}) {   // 20: more chats at once than memos
    std::vector<std::vector<std::string>> texts(chats, std::vector<std::string>(kTurns));
    std::vector<std::vector<Ids>> want(chats, std::vector<Ids>(kTurns)), want_pieces = want;
    for (uint32_t c = 0; c < chats; ++c)
      for (uint32_t t = 0; t < kTurns; ++t) {
        texts[c][t] = chat_text(corpus, c, t);
        want[c][t] = plain.encode(texts[c][t], false);
        want_pieces[c][t] = mqb::chat::encode_pieces(plain, chat_pieces(corpus, c, t), nullptr);
        CHECK(want[c][t].size() > 1000);
      }
    for (const bool together : {false, true}) {
      TokAdapter rendered(json), pieces(json);
      const auto got = run(chats, together, [&](uint32_t c, uint32_t t) { return rendered.encode_prompt(texts[c][t]); });
      const auto got_pieces = run(chats, together, [&](uint32_t c, uint32_t t) {
        return pieces.encode_pieces(chat_pieces(corpus, c, t), /*reuse=*/true);
      });
      for (uint32_t c = 0; c < chats; ++c)
        for (uint32_t t = 0; t < kTurns; ++t) {
          CHECK(got[c][t] == want[c][t]);
          CHECK(got_pieces[c][t] == want_pieces[c][t]);
        }
      const uint64_t calls = uint64_t(chats) * kTurns;
      for (const auto* m : {&rendered.memos}) CHECK_EQ(m->hits() + m->copies() + m->misses(), calls);
      CHECK_EQ(pieces.piece_memos.hits() + pieces.piece_memos.copies() + pieces.piece_memos.misses(), calls);
      std::printf("tok_adapter_test: %u chats, %s: rendered %llu in their memo, %llu from another chat's, %llu without; "
                  "pieces %llu / %llu / %llu\n", chats, together ? "at the same moment" : "one after the other",
                  static_cast<unsigned long long>(rendered.memos.hits()),
                  static_cast<unsigned long long>(rendered.memos.copies()),
                  static_cast<unsigned long long>(rendered.memos.misses()),
                  static_cast<unsigned long long>(pieces.piece_memos.hits()),
                  static_cast<unsigned long long>(pieces.piece_memos.copies()),
                  static_cast<unsigned long long>(pieces.piece_memos.misses()));
      if (chats <= 16 && !together) {
        // one after the other, a memo a chat: the first chat finds nothing, the others start from its system prompt,
        // and every later turn goes on in its chat's own memo
        CHECK_EQ(rendered.memos.misses(), 1u);
        CHECK_EQ(rendered.memos.copies(), uint64_t(chats - 1));
        CHECK_EQ(rendered.memos.hits(), uint64_t(chats) * (kTurns - 1));
        CHECK_EQ(pieces.piece_memos.hits(), uint64_t(chats) * (kTurns - 1));
      }
      if (chats <= 16 && together)   // at the same moment each chat still goes on in its own memo from the second turn
        CHECK_EQ(rendered.memos.hits(), uint64_t(chats) * (kTurns - 1));
    }
  }
  std::printf("tok_adapter_test: ok\n");
  return 0;
}
