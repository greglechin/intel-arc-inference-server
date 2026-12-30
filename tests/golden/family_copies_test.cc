// Two copies of a model of the registry in one process, as b70-serve starts them, whatever the model.
//   family_copies_test <snapshot> <ids of a prompt> and family_run.h's options (--cards: of one copy)
// Each copy has cards of its own where the machine has enough; else both take the same ones, half of each.
//   A  what the model keeps in host memory (tables, weights that found no room on the cards) is there once: the second
//      load takes at most a quarter of what the first one took
//   B  the second copy's logits behind the prompt are the first one's bit for bit, and so is its text
//   C  both write at once, each on a thread of its own, and each writes that text
#include <array>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "golden/family_run.h"

namespace {
using namespace family;
constexpr uint32_t kText = 48;
constexpr size_t kSmall = size_t(1) << 30;   // host memory a load moves by itself: staging, the driver's own

size_t host_available() {
  std::ifstream in("/proc/meminfo");
  for (std::string word; in >> word;)
    if (size_t kb = 0; word == "MemAvailable:" && in >> kb) return kb * 1024;
  CHECK(!"/proc/meminfo says what is available");
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  Args args(argc, argv);
  CHECK_EQ(args.files.size(), size_t(2));
  const Ids prompt = read_ids(args.files[1]);
  if (args.requests == 0) args.requests = 1;
  const uint32_t there = l0::Context::gpu_count();
  if (there < args.cards) {
    std::printf("SKIP: %u cards\n", args.cards);
    return 77;
  }
  const bool apart = there >= 2 * args.cards;
  l0::Context first(0);   // owns what the others share
  std::vector<std::unique_ptr<l0::Context>> views;
  std::array<std::vector<l0::Context*>, 2> on;
  for (uint32_t c = 0; c < 2; ++c)
    for (uint32_t r = 0; r < args.cards; ++r) {
      const uint32_t card = (apart ? c * args.cards : 0) + r;
      on[c].push_back(c == 0 && r == 0 ? &first : views.emplace_back(std::make_unique<l0::Context>(first, card)).get());
    }
  std::printf("two copies on %s\n", apart ? "cards of their own" : "the same cards, half of each");

  // A
  std::array<std::unique_ptr<Run>, 2> copy;
  std::array<size_t, 3> host{host_available(), 0, 0};
  for (uint32_t c = 0; c < 2; ++c) {
    copy[c] = std::make_unique<Run>(args, uint32_t(prompt.size()) + kText + 16, 1, false, 0, on[c], apart ? 1 : 2);
    host[c + 1] = host_available();
  }
  const auto took = [&](uint32_t c) { return host[c] > host[c + 1] ? host[c] - host[c + 1] : 0; };
  std::printf("A: host memory: the first copy took %.2f GB, the second %.2f GB\n", took(0) / 1e9, took(1) / 1e9);
  CHECK(took(1) <= took(0) / 4 + kSmall);

  // B
  std::array<std::vector<float>, 2> row;
  std::array<Ids, 2> text;
  const auto write = [&](uint32_t c, bool keep_row) {
    const uint32_t id = copy[c]->prompt(0, prompt);
    if (keep_row) {
      row[c].resize(copy[c]->cards().facts().vocab);
      copy[c]->conductor().read_head(0, row[c].data(), row[c].size());
    }
    return copy[c]->write(0, id, kText);
  };
  for (uint32_t c = 0; c < 2; ++c) text[c] = write(c, true);
  CHECK(std::memcmp(row[0].data(), row[1].data(), row[0].size() * sizeof(float)) == 0);
  same("B: the second copy's text", text[1], text[0]);

  // C
  std::array<Ids, 2> beside;
  std::array<std::exception_ptr, 2> failed;
  {
    std::array<std::jthread, 2> threads;
    for (uint32_t c = 0; c < 2; ++c)
      threads[c] = std::jthread([&, c] {
        try {
          beside[c] = write(c, false);
        } catch (...) {
          failed[c] = std::current_exception();
        }
      });
  }
  for (uint32_t c = 0; c < 2; ++c) {
    if (failed[c]) std::rethrow_exception(failed[c]);
    same("C: a copy's text beside the other", beside[c], text[0]);
  }
  copy[1].reset(), copy[0].reset();
  std::printf("family_copies_test ok\n");
}
