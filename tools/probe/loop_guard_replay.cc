// Replays a b70-serve --log-requests record's generated ids through the loop guard (server/loop_guard.h) as the
// server would have pushed them, and prints where the guard first acts: a looping record from a real session is a
// regression case for the guard without loading the model.
//   loop_guard_replay <record.json> <tokenizer.json> [qwen4|qwen38|inkling] [think|nothink]
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/chat_format.h"
#include "server/loop_guard.h"
#include "tokenizer/tokenizer.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <record.json> <tokenizer.json> [qwen4|qwen38|inkling] [think|nothink]\n", argv[0]);
    return 2;
  }
  const nlohmann::json rec = nlohmann::json::parse(std::ifstream(argv[1]));
  const std::vector<uint32_t> ids = rec.at("out_ids").get<std::vector<uint32_t>>();
  const tok::Tokenizer t(argv[2]);
  const std::string fmt = argc > 3 ? argv[3] : "qwen4";
  const bool think = argc <= 4 || std::string(argv[4]) == "think";
  const server::ChatFormat f = fmt == "inkling" ? server::ChatFormat::inkling()
                               : fmt == "qwen4" ? server::ChatFormat::qwen4()
                                                : server::ChatFormat{};
  // the prompt's end as each template writes it when the reasoning is open (Qwen4: no newline after <think>)
  const std::string open = fmt == "qwen4" ? "assistant\n<think>" : "assistant\n<think>\n";
  server::LoopGuard g(server::guard_tags(f, think ? open : "assistant\n"), true, -1);
  std::string prev;
  for (size_t i = 0; i < ids.size(); ++i) {
    const size_t from = i >= 8 ? i - 8 : 0;   // a piece is the text one id adds to the last few ids' text
    const std::vector<uint32_t> w(ids.begin() + from, ids.begin() + i), w1(ids.begin() + from, ids.begin() + i + 1);
    const std::string a = t.decode(w), b = t.decode(w1);
    const std::string piece = b.compare(0, a.size(), a) == 0 ? b.substr(a.size()) : t.decode({ids[i]});
    const server::GuardVerdict v = g.push(ids[i], piece);
    if (v.kind != server::GuardVerdict::None) {
      std::printf("guard acts at id %zu of %zu (verdict %d): %s\n", i + 1, ids.size(), int(v.kind),
                  v.kind == server::GuardVerdict::EndThinking ? "ends the reasoning" : "stops the request");
      return 0;
    }
  }
  std::printf("guard never acts over %zu ids\n", ids.size());
  return 1;
}
