// When a copy of a model compares its card memory that is written once (B70_MEMORY_CHECK, l0/written_once.h), on the
// small test family: a byte changed between two prompt calls ends the process with code 1 behind the call the variable
// names, or when the copy goes, with a line that says between which calls; without damage the copy goes as ever. Each case
// is a process of its own. No card, no model.
#include <sys/wait.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <print>
#include <string>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/written_once.h"
#include "l0/ze_null.h"
#include "model/registry.h"
#include "model/small_family/small_family.h"
#include "mqb/engine/copy.h"

namespace {
constexpr int kCalls = 4;

// kCalls prompt calls on two cards, a byte of the second card changed behind call `at` (0: none).
void run(int at) {
  ze_null::cards(2);
  ze_null::whole(true);
  l0::Context first(0), second(first, 1);
  std::vector<l0::Context*> ctx{&first, &second};
  model::CheckpointFacts facts;
  facts.model_type = "small";
  const model::ModelFamily* family = model::family_of(facts);
  CHECK(family != nullptr);
  const std::vector<uint8_t> bytes(100, 7);
  l0::Mem held(second, l0::MemKind::Device, bytes.size());
  l0::CmdList::immediate(second).copy(held.ptr(), bytes.data(), bytes.size());
  l0::written_once::landed(second, "a table", held.ptr(), held.size());
  {
    const model::CopyAsk ask{.max_len = 80, .requests = 4, .pool_pages = 40, .kv = model::KvForm::Bf16};
    mqb::engine::Copy::Prompt prompt;
    prompt.cut.rows = {{0, small::kPromptRows}};
    prompt.cut.lanes = 2, prompt.cut.multiple = 8, prompt.cut.runs = 3, prompt.cut.even = 8;
    prompt.cut.block = small::kBlock, prompt.cut.grid = 8, prompt.cut.stride = small::kBlock;
    prompt.split = [](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(2, rows); };
    prompt.waits = model::Wait::Word;
    mqb::engine::Copy copy(ctx, *family, facts, ask, prompt, {});
    const std::vector<uint32_t> ids{3, 1, 4, 1, 5};
    for (int call = 1; call <= kCalls; ++call) {
      copy.conductor().reset(0);
      const mqb::prefill::Run read{.request = 0, .ids = ids, .last = true};
      CHECK(!copy.read({.runs = {&read, 1}}).lost);
      std::println("call {}", call);
      std::fflush(stdout);
      if (call == at) l0::CmdList::immediate(second).copy(held.as<uint8_t>() + 42, "\x55", 1);
    }
  }
  std::println("gone");
}

struct Ended {
  int code;
  std::string said;
};
Ended with(const std::string& self, const std::string& when, int at) {
  const std::string line = "B70_MEMORY_CHECK=" + when + " '" + self + "' " + std::to_string(at) + " 2>&1";
  FILE* const p = popen(line.c_str(), "r");
  CHECK(p != nullptr);
  Ended e{};
  char part[256];
  while (std::fgets(part, sizeof part, p)) e.said += part;
  const int status = pclose(p);
  CHECK(WIFEXITED(status));
  e.code = WEXITSTATUS(status);
  return e;
}
bool has(const Ended& e, const char* what) { return e.said.contains(what); }
}  // namespace

int main(int argc, char** argv) {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  if (argc > 1) return run(std::atoi(argv[1])), 0;
  const std::string self = argv[0], bad = "card memory that is written once holds other bytes: card 1: a table, bytes 0 to 100 of 100";

  for (const char* when : {"end", "2", "1", "0"}) {
    const Ended e = with(self, when, 0);
    CHECK(e.code == 0 && has(e, "gone") && !has(e, "other bytes"));
    CHECK_EQ(has(e, "memory check:"), when[0] != '0');
  }
  Ended e = with(self, "1", 2);   // changed behind call 2: call 3 finds it
  CHECK(e.code == 1 && has(e, bad.c_str()) && has(e, "call 2\n") && !has(e, "call 3\n"));
  CHECK(has(e, "found behind prompt call 3 and 0 steps, it was right behind prompt call 2") && has(e, "request 0: 5 rows at 0"));
  e = with(self, "2", 2);
  CHECK(e.code == 1 && has(e, "call 3\n") && !has(e, "call 4\n") && has(e, "found behind prompt call 4"));
  e = with(self, "end", 2);
  CHECK(e.code == 1 && has(e, "call 4\n") && !has(e, "gone"));
  CHECK(has(e, "found behind prompt call 4 and 0 steps, it was right behind prompt call 0"));
  e = with(self, "0", 2);
  CHECK(e.code == 0 && has(e, "gone"));
  e = with(self, "often", 0);
  CHECK(e.code == 2 && has(e, "B70_MEMORY_CHECK is"));
  return 0;
}
