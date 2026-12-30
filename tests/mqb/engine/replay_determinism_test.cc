// A recorded step, replayed, is a pure function of the state it reads: on a card, with a model's checkpoint, through the
// parts that serve it.
//
//   1. A short prompt, then 8 steps of one row. The chat as it stood behind the prompt is loaded again and the 8 steps
//      run again: the same ids, the same logits of every step to the last bit, the same state, keys and values at the end.
//      This rules out an order of summation, an atomic or a count of work-groups that follows arrival.
//   2. The request is reset, the prompt read and the steps run a third time: the same again. The scratch holds what the
//      runs before left in it, so no launch reads scratch it has not written.
//
// It says nothing about the text: docs/14-golden-gate.md compares that with the reference.
//   replay_determinism_test <snapshot>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "model/registry.h"
#include "mqb/engine/copy.h"
#include "mqb/loader/snapshot.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/serve/family_copy.h"

namespace {

constexpr uint32_t kLen = 16384, kSteps = 8;
constexpr uint32_t kPrompt[] = {760, 72103, 506, 37119, 557, 11012, 3213, 310, 6512, 279, 61789, 272, 1072, 2272, 279, 197616};

// A chat's bytes: its state, its keys and values.
struct Chat {
  std::vector<std::byte> state, rows;
};
struct Run {
  std::vector<uint32_t> ids;
  std::vector<std::vector<float>> logits;   // a step
  Chat end;
};

void same(const void* a, const void* b, size_t bytes, const char* what, uint32_t step) {
  if (std::memcmp(a, b, bytes) == 0) return;
  std::fprintf(stderr, "%s differs, step %u\n", what, step);
  CHECK(false);
}

}  // namespace

int main(int argc, char** argv) {
  CHECK_EQ(argc, 2);
  l0::Context card(0u);
  std::vector<l0::Context*> cards{&card};
  const cli::Checkpoint checkpoint(mqb::loader::resolve_snapshot(argv[1]));
  const model::ModelFamily* const family = model::family_of(checkpoint.facts());
  CHECK(family != nullptr);
  const bool int8 = mqb::mnemosyne::default_kv_cache() == mqb::mnemosyne::KvCache::Int8;
  const model::CopyAsk ask = model::settled(family->info(), {.max_len = kLen, .pool_pages = mqb::mnemosyne::kv_pages(kLen),
                                            .kv = int8 ? model::KvForm::Int8 : model::KvForm::Bf16}, 1);
  mqb::engine::Copy copy(cards, *family, checkpoint.facts(), ask, mqb::engine::Copy::prompt_of(*family->info().settings, 1, ask), {});
  mqb::engine::Conductor& conductor = copy.conductor();
  mqb::engine::BatchCards& batch = copy.batch();
  const uint32_t rows = uint32_t(std::size(kPrompt));

  const auto chat = [&] {
    Chat c{std::vector<std::byte>(conductor.state_bytes()), std::vector<std::byte>(conductor.kv_bytes(batch.pos(0)))};
    conductor.save_state(0, c.state.data());
    conductor.save_kv(0, 0, batch.pos(0), c.rows.data());
    conductor.copier().save_wait();
    return c;
  };
  const auto read = [&] {
    conductor.reset(0);
    const mqb::prefill::Run run{.request = 0, .ids = kPrompt, .last = true, .to_read = rows};
    CHECK(!copy.read({.runs = {&run, 1}}).lost);
    return copy.prompt().head(0);
  };
  const std::vector<mqb::berghain::ListFacts>& lists = batch.facts().lists;
  const auto plain = std::ranges::find_if(lists, [](const mqb::berghain::ListFacts& l) { return l.rows == 1 && !l.trees; });
  CHECK(plain != lists.end());
  const auto generate = [&](uint32_t id) {
    Run r;
    const uint32_t whole[] = {0};
    for (uint32_t s = 0; s < kSteps; ++s) {
      const mqb::berghain::Run run{0, {&id, 1}, {}};
      const uint32_t next = batch.verify(uint32_t(plain - lists.begin()), {&run, 1}, whole)[0];
      r.logits.emplace_back(family->info().vocab);
      batch.read_row(0, r.logits.back());
      const mqb::berghain::Keep keep{0, 0, next, {}};
      batch.commit({&keep, 1});
      r.ids.push_back(id = next);
    }
    r.end = chat();
    return r;
  };

  const uint32_t first = read();
  const Chat behind = chat();
  const Run a = generate(first);
  CHECK_EQ(batch.pos(0), rows + kSteps);
  std::printf("ids:");
  for (const uint32_t id : a.ids) std::printf(" %u", id);
  std::printf("\n");
  for (const uint32_t id : a.ids) CHECK(id < family->info().vocab_used);
  for (const std::vector<float>& l : a.logits)
    CHECK(std::ranges::all_of(l.begin(), l.begin() + family->info().vocab_used, [](float x) { return std::isfinite(x); }));

  const auto held = [&](const Run& b, const char* which) {
    std::printf("%s\n", which);
    for (uint32_t s = 0; s < kSteps; ++s) {
      CHECK_EQ(b.ids[s], a.ids[s]);
      same(b.logits[s].data(), a.logits[s].data(), a.logits[s].size() * sizeof(float), "the logits", s);
    }
    same(b.end.state.data(), a.end.state.data(), a.end.state.size(), "the state", kSteps);
    same(b.end.rows.data(), a.end.rows.data(), a.end.rows.size(), "keys and values", kSteps);
  };
  conductor.reset(0);
  CHECK(conductor.take_pages(0, rows));
  conductor.load_kv(0, 0, rows, behind.rows.data());
  conductor.load_state(0, behind.state.data(), rows);
  conductor.set_pending(0, first);
  held(generate(first), "from the chat behind the prompt");
  CHECK_EQ(read(), first);
  held(generate(first), "from the prompt");
  std::printf("replay_determinism_test OK: %u steps, three times the same\n", kSteps);
  return 0;
}
