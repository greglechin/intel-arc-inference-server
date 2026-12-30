// the request path with the prefix cache, over HTTP, on a
// mock engine whose output depends on its state AND its KV cache (tests/server/mock.h,
// StateMockEngine). Every sequence runs against two servers, the cache on and the cache
// off (--prefix-cache-gb 0: reset() + full prefill); the responses must be equal,
// and the cached run's `cached_tokens` must be what the plan says.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "model/inkling2/chat.h"
#include "model/qwen4/chat.h"
#include "mqb/chat/dialects/qwen_xml.h"
#include "mqb/chat/format.h"
#include "mqb/mnemosyne/prefix_cache.h"
#include "mqb/prefill/prefill_chunks.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;

constexpr size_t kStore = size_t(8) << 20;   // a place's head image and an entry's take 1 MB each

struct MallocAlloc : mqb::mnemosyne::HostAlloc {
  size_t live = 0;
  void* alloc(size_t n) override {
    live += n;
    return std::malloc(n);
  }
  void free(void* p, size_t n) override {
    live -= n;
    std::free(p);
  }
};

struct Fixture {
  // `grid` above 1: the engine's restore grid (StateMockEngine::grid) and a block of 8 times it, a multiple of the
  // grid as the engines' 2048 is of 64, wide enough that the grid point (mqb::prefill::kGridMargin ids before the prompt's
  // end) of these tests' prompts lies above their last block end
  explicit Fixture(size_t cache_bytes, bool split = true, const std::string& disk_dir = "", uint32_t grid = 1,
                   bool recompute = false, size_t state_extra = 0, uint32_t places = 1)
      : slots(models(places)) {
    engine.state_extra = state_extra;
    for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
    engine.grid = grid;
    if (grid > 1) engine.blk = 8 * grid;
    for (StateMockEngine& e : others) e.words = engine.words;
    options.chat_format = &mqb::chat::qwen_xml();
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.prefix_cache_bytes = cache_bytes;
    options.prefix_alloc = &alloc;
    options.prefix_split_last = split;   // the mechanism tests run the opt-in split
    options.recompute_answers = recompute;
    options.prefix_disk.dir = disk_dir;
    options.prefix_disk.cap_bytes = size_t(1) << 30;
    options.prefix_disk.model = "mock";
    server = std::make_unique<::server::Server>(::server::Deps{tok, tmpl}, options, slots);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }
  std::vector<MockModel*> models(uint32_t places) {
    std::vector<MockModel*> all{&engine};
    for (uint32_t i = 1; i < places; ++i) all.push_back(&others.at(i - 1));
    return all;
  }

  struct Reply {
    int status = 0;
    std::string content;
    uint32_t cached = 0, prompt_tokens = 0;
    std::vector<uint32_t> prompt_ids, out_ids;
  };
  Reply chat(const json& messages, uint32_t max_tokens, const json& extra = json::object()) {
    json body = {{"model", "mock-model"}, {"messages", messages}, {"max_tokens", max_tokens},
                 {"return_token_ids", true},
                 {"chat_template_kwargs", {{"enable_thinking", false}}}};
    body.update(extra);
    httplib::Client client("127.0.0.1", server->bound_port());
    const auto response = client.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(response);
    Reply r;
    r.status = response->status;
    if (r.status != 200) {
      r.content = response->body;
      return r;
    }
    const json j = json::parse(response->body);
    const json& msg = j.at("choices").at(0).at("message");
    r.content = msg.at("content").is_null() ? "" : msg.at("content").get<std::string>();
    r.cached = j.at("usage").at("prompt_tokens_details").at("cached_tokens").get<uint32_t>();
    r.prompt_tokens = j.at("usage").at("prompt_tokens").get<uint32_t>();
    r.prompt_ids = j.at("prompt_token_ids").get<std::vector<uint32_t>>();
    r.out_ids = j.at("choices").at(0).at("token_ids").get<std::vector<uint32_t>>();
    return r;
  }

  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine engine;
  std::array<StateMockEngine, 3> others;   // the further places of a server of several (`places`)
  EngineSlots slots;
  MallocAlloc alloc;
  ::server::Options options;
  std::unique_ptr<::server::Server> server;
};

json msg(const std::string& role, const std::string& content) {
  return {{"role", role}, {"content", content}};
}

std::string words(const std::string& stem, int n) {
  std::string s;
  for (int i = 0; i < n; ++i) s += (i ? " " : "") + stem + std::to_string(i % 7);
  return s;
}

// Runs the same request on both servers; the responses must agree.
struct Pair {
  Fixture on{kStore}, off{0};
  Fixture::Reply both(const json& messages, uint32_t max_tokens,
                      const json& extra = json::object()) {
    const Fixture::Reply a = on.chat(messages, max_tokens, extra);
    const Fixture::Reply b = off.chat(messages, max_tokens, extra);
    CHECK_EQ(a.status, b.status);
    if (a.status != 200) return a;
    if (a.content != b.content) {
      std::fprintf(stderr, "cache on:  '%s'\ncache off: '%s'\n", a.content.c_str(),
                   b.content.c_str());
      CHECK(a.content == b.content);
    }
    CHECK(a.out_ids == b.out_ids);
    CHECK_EQ(b.cached, 0u);
    return a;
  }
};

void test_conversation() {
  Pair t;
  const std::string system = words("sys", 37);
  json conv = json::array({msg("system", system), msg("user", "first question here")});
  const auto r1 = t.both(conv, 9);
  CHECK_EQ(r1.cached, 0u);   // cold
  const size_t len1 = r1.prompt_ids.size();

  // A side request (opencode's title generation) diverging at position 0.
  const auto side = t.both(json::array({msg("user", "make a title")}), 5);
  CHECK_EQ(side.cached, 0u);

  // Turn 2 resends turn 1 and its answer: restore from turn 1's request-end snapshot (the prompt and the generated ids
  // but the last, which no step has read), the side request having evicted the card.
  conv.push_back(msg("assistant", r1.content));
  conv.push_back(msg("user", "second question"));
  const auto r2 = t.both(conv, 7);
  CHECK_EQ(r2.cached, uint32_t(len1 + 8));
  CHECK(t.on.engine.state_loads == 1 && t.on.engine.kv_loaded == len1 + 8);

  // Turn 3 continues the resident session: nothing copied.
  conv.push_back(msg("assistant", r2.content));
  conv.push_back(msg("user", "third"));
  const size_t loads = t.on.engine.state_loads;
  const auto r3 = t.both(conv, 6);
  CHECK_EQ(r3.cached, uint32_t(r2.prompt_ids.size() + 6));
  CHECK_EQ(t.on.engine.state_loads, loads);

  // Turn 2 again after turn 3 (a client retry): restores below the resident pos.
  conv.erase(conv.end() - 2, conv.end());
  const auto r2b = t.both(conv, 7);
  CHECK(r2b.content == r2.content);
  CHECK(r2b.cached <= r2.prompt_ids.size());
  CHECK(r2b.cached > len1);
  CHECK_EQ(t.off.engine.resets, size_t(5));   // cache off: reset() per request
  CHECK(t.on.alloc.live <= kStore);
  std::printf("conversation: cold %u, side %u, turn 2 restore %u, turn 3 continue %u,"
              " retry %u; cache on == cache off OK\n",
              r1.cached, side.cached, r2.cached, r3.cached, r2b.cached);
}

void test_failure() {
  // a request that fails mid-prefill leaves the resident session unknown;
  // the next request cannot continue from the half-written state. Here the failing
  // request itself continues the resident session (turn 1's prompt + answer) and throws
  // after three ids, so a server that still trusted the resident ids would continue the
  // next turn from a card that has consumed "\n user: x".
  Pair t;
  json conv = json::array({msg("system", words("sys", 21)), msg("user", "hello there")});
  const auto r1 = t.both(conv, 6);
  const uint32_t bad = t.on.tok.id_of("BAD");
  CHECK_EQ(t.off.tok.id_of("BAD"), bad);
  t.on.engine.bad_id = bad;
  t.off.engine.bad_id = bad;
  conv.push_back(msg("assistant", r1.content));
  json failing = conv;
  failing.push_back(msg("user", "x BAD four"));
  const size_t loads = t.on.engine.state_loads;
  const auto f = t.both(failing, 4);
  CHECK_EQ(f.status, 500);
  CHECK_EQ(t.on.engine.state_loads, loads);          // it was a continuation
  json next = conv;
  next.push_back(msg("user", "y z"));
  const auto r2 = t.both(next, 5);                   // equal to the cold server's
  CHECK_EQ(t.on.engine.state_loads, loads + 1);      // a restore, not a continuation
  CHECK(r2.cached >= uint32_t(r1.prompt_ids.size() + 6));
  std::printf("failure: after a failed prefill the next request restores at %u, never"
              " continues (Review Focus 3) OK\n", r2.cached);
}

// A call whose second card came too late, at every call of a request (its prompt pass, its first step, a later one): the
// request is computed again and answers as a server where nothing happened, and what the failed pass's hooks stored is
// never restored. A second time it is a 500 that says what to do, and the next request is served.
void test_late_partner() {
  const json conv = json::array({msg("system", words("sys", 21)), msg("user", "hello there")});
  json next = conv;
  next.push_back(msg("assistant", "w1 w2"));
  next.push_back(msg("user", "y z"));
  Fixture plain{0};
  const auto want = plain.chat(conv, 9), after = plain.chat(next, 5);
  for (const size_t bytes : {size_t(0), kStore})
    for (const bool split : {false, true}) {
      Fixture whole{bytes, split};
      CHECK(whole.chat(conv, 9).out_ids == want.out_ids);
      const uint32_t calls = whole.engine.calls;   // the request's where nothing happens
      CHECK(calls >= 9);
      for (uint32_t n = 1; n <= calls; ++n) {
        Fixture f{bytes, split};
        f.engine.late_calls = {n};
        const auto r = f.chat(conv, 9);
        CHECK_EQ(r.status, 200);
        CHECK(r.out_ids == want.out_ids && r.content == want.content);
        // computed again; after the last call only where its id was not out yet (the id before a new page is sent
        // with the step that takes the page)
        CHECK(n < calls ? f.engine.calls > calls : f.engine.calls >= calls);
        CHECK(f.chat(conv, 9).out_ids == want.out_ids);
        CHECK(f.chat(next, 5).out_ids == after.out_ids);
      }
    }
  Fixture f{kStore};
  for (uint32_t n = 4; n < 20; ++n) f.engine.late_calls.insert(n);
  const auto bad = f.chat(conv, 9);
  CHECK_EQ(bad.status, 500);
  CHECK(bad.content.find("--prefix-cache-gb") != std::string::npos);
  f.engine.late_calls.clear();
  CHECK(f.chat(conv, 9).out_ids == want.out_ids);
  std::printf("late partner: a request computed again after each of its calls, the same answer; a second time a 500 "
              "that says what to do OK\n");
}

// A client that hangs up during its prompt pass stops it at the next snapshot point (every 4 ids here), not at the
// prompt's end: the same request again restores from the last block the pass stored and answers as a server with no
// cache does, and the request after it runs normally.
void test_hang_up_mid_prompt() {
  Pair t;
  const json conv = json::array({msg("system", words("sys", 60)), msg("user", "a long question")});
  std::atomic<bool> hung_up{false};
  t.on.engine.on_prefill_id = [&](uint32_t pos) {
    if (pos != 10 || hung_up) return;
    while (!hung_up) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::seconds(1));   // the server looks for a client's close every 200 ms
  };
  {
    httplib::Client client("127.0.0.1", t.on.server->bound_port());
    client.set_read_timeout(1);   // the pass is at id 10 by then
    const json body = {{"model", "mock-model"}, {"messages", conv}, {"max_tokens", 5},
                       {"chat_template_kwargs", {{"enable_thinking", false}}}};
    CHECK(!client.Post("/v1/chat/completions", body.dump(), "application/json"));
  }   // the connection closed
  hung_up = true;
  const auto again = t.both(conv, 5);   // waits for the cancelled request's turn to end
  CHECK_EQ(again.cached, 12u);          // the pass stopped at 12: its snapshot there is the deepest stored
  CHECK(again.prompt_ids.size() > 40);
  const auto next = t.both(json::array({msg("user", "a short one")}), 5);
  CHECK_EQ(next.status, 200);
  std::printf("hang-up mid-prompt: the pass stopped at 12 of %zu ids, the retry restores there and answers as the "
              "cold server OK\n", again.prompt_ids.size());
}

void test_sampling() {
  // the stored state is the prefill's, the request-end snapshot covers
  // the ids actually generated (sampled), not the argmax.
  Pair t;
  json conv = json::array({msg("system", words("sys", 30)), msg("user", "sample please")});
  const json sampled = {{"temperature", 0.8}, {"seed", 3}};
  const auto r1 = t.both(conv, 8, sampled);
  const auto g1 = t.on.chat(conv, 8);   // greedy: the argmax continuation differs
  (void)t.off.chat(conv, 8);
  CHECK(g1.content != r1.content);
  (void)t.both(json::array({msg("user", "side")}), 3);
  conv.push_back(msg("assistant", r1.content));
  conv.push_back(msg("user", "next"));
  const auto r2 = t.both(conv, 6);
  CHECK_EQ(r2.cached, uint32_t(r1.prompt_ids.size() + 7));
  std::printf("sampling: turn 2 restores the sampled turn 1 at %u and matches the cold run"
              " (Review Focus 4) OK\n", r2.cached);
}

void test_same_prompt() {
  // the same prompt twice. The second restores at len - 1 from the
  // prompt-end snapshot and feeds exactly one id; cached_tokens == len - 1.
  Pair t;
  const json conv = json::array({msg("system", words("sys", 13)), msg("user", "again")});
  const auto a = t.both(conv, 6);
  const size_t prefilled = t.on.engine.prefilled, ingested = t.on.engine.ingested;
  const auto b = t.both(conv, 6);
  CHECK(a.content == b.content);
  CHECK_EQ(b.cached, uint32_t(b.prompt_ids.size() - 1));
  CHECK_EQ(t.on.engine.prefilled, prefilled);
  CHECK_EQ(t.on.engine.ingested, ingested + 1);
  // After a side request: the same restore, with the KV from the host.
  (void)t.both(json::array({msg("user", "side")}), 2);
  const auto c = t.both(conv, 6);
  CHECK(c.content == a.content);
  CHECK_EQ(c.cached, uint32_t(c.prompt_ids.size() - 1));
  std::printf("same prompt: the second restores at %u of %zu and feeds one id (Review Focus 5)"
              " OK\n", b.cached, b.prompt_ids.size());
}

void test_history_drops_last_id() {
  // The next turn's history does not carry the generated ids (a client that re-renders
  // the answer): it diverges right after the previous prompt. After a side request the
  // prompt-end snapshot at len - 1 is the deepest hit.
  Pair t;
  json conv = json::array({msg("system", words("sys", 25)), msg("user", "go")});
  const auto a = t.both(conv, 5);
  (void)t.both(json::array({msg("user", "side")}), 2);
  conv.push_back(msg("assistant", "something else entirely"));
  conv.push_back(msg("user", "next"));
  const auto b = t.both(conv, 5);
  CHECK_EQ(b.cached, uint32_t(a.prompt_ids.size() - 1));
  std::printf("history diverging at the previous prompt's end restores at %u (len - 1) OK\n",
              b.cached);
}

void test_completions_unsplit() {
  // /v1/completions (and chat with --prefix-no-split) prefill the whole tail: no decode
  // replay, the prompt-end snapshot at len with its head image; the same prompt again restores there.
  Pair t;
  const json body = {{"model", "mock-model"}, {"prompt", words("p", 22)}, {"max_tokens", 4},
                     {"return_token_ids", true}};
  std::vector<std::string> texts;
  for (Fixture* f : {&t.on, &t.off}) {
    for (int i = 0; i < 2; ++i) {
      httplib::Client client("127.0.0.1", f->server->bound_port());
      const auto r = client.Post("/v1/completions", body.dump(), "application/json");
      CHECK(r && r->status == 200);
      const json j = json::parse(r->body);
      texts.push_back(j.at("choices").at(0).at("text").get<std::string>());
    }
  }
  CHECK(texts[0] == texts[2] && texts[1] == texts[3] && texts[0] == texts[1]);
  CHECK_EQ(t.on.engine.ingested, size_t(0));
  CHECK_EQ(t.on.engine.state_loads, size_t(1));   // the second restored
  std::printf("completions: no split, the repeat restores at the prompt end OK\n");
}

void test_chat_unsplit() {
  // The default (no split): the same chat prompt again restores at its end and draws its first id from the stored head;
  // without head images at the block end below, and prefills the rest. No decode replay of a prompt id.
  for (const bool heads : {true, false}) {
    Fixture on(kStore, false), off(0, false);
    on.slots.copy().heads = heads;
    const json conv = json::array({msg("system", words("sys", 13)), msg("user", "again")});
    const auto a = on.chat(conv, 6);
    (void)off.chat(conv, 6);
    const auto b = on.chat(conv, 6);
    const auto c = off.chat(conv, 6);
    CHECK(a.content == b.content && b.content == c.content);
    const uint32_t len = uint32_t(b.prompt_ids.size());
    CHECK_EQ(b.cached, heads ? len : (len - 1) / 4 * 4);
    CHECK_EQ(on.engine.ingested, size_t(0));
    std::printf("chat without the split: the repeat restores at %u of %u OK\n", b.cached, len);
  }
}

// An engine with a restore grid (8 here; the gated delta rule's 64): a prompt that holds an earlier prompt whole
// restores at that prompt's grid point - the prompt pass stores a snapshot there - and prefills from it as a cold run
// does, so it answers as the server without a cache. Its prompt-end snapshot, off the grid, is a restore point only
// for the same prompt whole; continuing a prefill from there gives the mock (as the engines) another state. A prompt
// that resends the earlier answer restores the request end, the state decode wrote: the one hit that keeps no such
// promise (not compared).
void test_grid() {
  constexpr uint32_t kGrid = 8;
  Fixture on(kStore, false, "", kGrid), off(0, false, "", kGrid);
  const auto both = [&](const json& conv) {
    const auto a = on.chat(conv, 6), b = off.chat(conv, 6);
    CHECK(a.status == 200 && b.status == 200);
    CHECK(a.out_ids == b.out_ids);
    return a;
  };
  json first;
  Fixture::Reply r1;
  for (int n = 30;; ++n) {   // a prompt whose end is off the grid
    first = json::array({msg("system", words("sys", n)), msg("user", "first question here")});
    r1 = both(first);
    if (r1.prompt_ids.size() % kGrid != 0) break;
  }
  const uint32_t len = uint32_t(r1.prompt_ids.size());
  // the first prompt whole, then an assistant turn the model did not write and a new question
  json second = first;
  second.push_back(msg("assistant", "zzz yyy"));
  second.push_back(msg("user", "second question"));
  const auto r2 = both(second);
  CHECK_EQ(r2.cached, mqb::prefill::restore_grid_point(len, kGrid));
  // the first answer resent: the request end (decode's state) restores off the grid
  json third = first;
  third.push_back(msg("assistant", r1.content));
  third.push_back(msg("user", "third"));
  const auto r3 = on.chat(third, 6);
  CHECK_EQ(r3.status, 200);
  CHECK_EQ(r3.cached, len + 5);
  std::printf("grid %u: a prompt of %u ids held whole restores at %u, as the cold server answers; an answer resent "
              "restores its request end at %u OK\n", kGrid, len, r2.cached, r3.cached);
}

// recompute_answers on the same grid: the answer resent restores the grid point below the first prompt's end and the
// prompt pass computes the answer again, so the follow-up answers as the server without a cache - the hit the default
// leaves to decode's state. With --prefix-split-last (its last prompt id through decode, outside the promise) the
// restore is the grid point below len - 1, never the len - 1 snapshot.
void test_grid_recompute() {
  constexpr uint32_t kGrid = 8;
  for (const bool split : {false, true}) {
    Fixture on(kStore, split, "", kGrid, true), off(0, split, "", kGrid);
    json first;
    Fixture::Reply r1;
    for (int n = 30;; ++n) {   // a prompt whose end is off the grid
      first = json::array({msg("system", words("sys", n)), msg("user", "first question here")});
      r1 = on.chat(first, 6);
      CHECK_EQ(r1.status, 200);
      if (r1.prompt_ids.size() % kGrid != 0) break;
    }
    const uint32_t len = uint32_t(r1.prompt_ids.size());
    json second = first;
    second.push_back(msg("assistant", r1.content));
    second.push_back(msg("user", "third"));
    const auto a = on.chat(second, 6), b = off.chat(second, 6);
    CHECK(a.status == 200 && b.status == 200);
    CHECK(split || a.out_ids == b.out_ids);
    const uint32_t pass_end = split ? len - 1 : len;
    CHECK_EQ(a.cached, mqb::prefill::restore_grid_point(pass_end, kGrid));
    // and its own follow-up again: the second prompt's grid point (split last: its prompt end len - 1, a restore point
    // wherever it sits)
    json third = second;
    third.push_back(msg("assistant", a.content));
    third.push_back(msg("user", "fourth"));
    const auto c = on.chat(third, 6), d = off.chat(third, 6);
    CHECK(c.status == 200 && d.status == 200);
    CHECK(split || c.out_ids == d.out_ids);
    CHECK_EQ(c.cached, split ? a.prompt_ids.size() - 1 : mqb::prefill::restore_grid_point(a.prompt_ids.size(), kGrid));
    std::printf("grid %u, recompute answers%s: an answer resent restores at %u of %u (the first prompt's %u), the next "
                "at %u%s OK\n", kGrid, split ? " (split last)" : "", a.cached,
                uint32_t(a.prompt_ids.size()), len, c.cached, split ? "" : ", both as the cold server answers");
  }
}

void test_small_budget() {
  // A budget below one session's entries: requests still succeed and agree.
  Fixture tiny(96);
  Fixture off(0);
  json conv = json::array({msg("system", words("sys", 40)), msg("user", "q")});
  for (int turn = 0; turn < 4; ++turn) {
    const auto a = tiny.chat(conv, 5);
    const auto b = off.chat(conv, 5);
    if (!(a.status == 200 && a.content == b.content))
      std::fprintf(stderr, "turn %d: %d on '%s' off '%s'\n", turn, a.status, a.content.c_str(), b.content.c_str());
    CHECK(a.status == 200 && a.content == b.content);
    CHECK(tiny.alloc.live <= 96);
    conv.push_back(msg("assistant", a.content));
    conv.push_back(msg("user", "more " + std::to_string(turn)));
    if (turn == 1) {   // both servers: the MockTok ids depend on the words seen
      (void)tiny.chat(json::array({msg("user", "side")}), 2);
      (void)off.chat(json::array({msg("user", "side")}), 2);
    }
  }
  std::printf("small budget: 4 turns under a 96-byte budget agree with the cold server OK\n");
}

// Sixteen chats, one after the other, on a cache with room for three snapshots of each (every prompt takes one at each
// block end): each chat's next turn starts where its first ended and answers as the server without a cache.
void test_sixteen_chats() {
  constexpr size_t kExtra = 248, kState = kExtra + sizeof(uint64_t), kKv = sizeof(uint32_t);
  constexpr uint32_t kChats = 16, kAnswer = 9;
  const auto first = [](uint32_t i) {
    return json::array({msg("system", words("s" + std::to_string(i) + "x", 40)), msg("user", "first question")});
  };
  Fixture off(0, false);
  std::vector<Fixture::Reply> want;
  size_t room = 0, all = 0;
  for (uint32_t i = 0; i < kChats; ++i) {
    want.push_back(off.chat(first(i), kAnswer));
    const size_t n = want.back().prompt_ids.size() + kAnswer;
    room += n * kKv + 3 * (kState + 4 * kKv);
    all += n * kKv + n / 4 * kState;
  }
  CHECK(all > 3 * room);
  Fixture on(room, false, "", 1, false, kExtra);
  for (uint32_t i = 0; i < kChats; ++i) CHECK(on.chat(first(i), kAnswer).out_ids == want[i].out_ids);
  for (uint32_t i = 0; i < kChats; ++i) {
    json next = first(i);
    next.push_back(msg("assistant", want[i].content));
    next.push_back(msg("user", "more"));
    const auto a = on.chat(next, kAnswer), b = off.chat(next, kAnswer);
    CHECK(a.status == 200 && b.status == 200);
    CHECK(a.out_ids == b.out_ids);
    CHECK_EQ(a.cached, uint32_t(want[i].prompt_ids.size()) + kAnswer - 1);   // no step has read the last id
    CHECK(on.alloc.live <= room);
  }
  std::printf("sixteen chats: every next turn starts where its chat ended, in %zu B for %zu B of entries OK\n", room,
              all);
}

// Thinking budget 0 without the split: the close is fed before the first id, after the prompt's end whose snapshot
// stores its state and KV only after the first id is out. That snapshot must still hold the state at the prompt's end -
// a prompt that continues the first one restores there and answers as the cold server does, which it could not if the
// stored state had already read the close.
void test_budget_zero_unsplit() {
  Fixture on(kStore, /*split=*/false), off(0, false);
  on.tmpl.think_tag = off.tmpl.think_tag = true;
  const json think = {{"chat_template_kwargs", {{"enable_thinking", true}}}, {"reasoning_budget_tokens", 0}};
  const auto a1 = on.chat(json::array({msg("user", "hi")}), 9, think);
  const auto b1 = off.chat(json::array({msg("user", "hi")}), 9, think);
  CHECK_EQ(a1.status, 200);
  const std::vector<uint32_t> close = on.tok.encode("\n</think>\n\n");
  CHECK(a1.out_ids.size() > close.size() && std::equal(close.begin(), close.end(), a1.out_ids.begin()));
  CHECK(a1.out_ids == b1.out_ids);
  // the first prompt's ids, then more: its prompt-end snapshot is the deepest restore point
  const json conv = json::array({msg("user", "hi\nassistant:\n<think>\n more")});
  const auto a2 = on.chat(conv, 9, think);
  const auto b2 = off.chat(conv, 9, think);
  CHECK(std::equal(a1.prompt_ids.begin(), a1.prompt_ids.end(), a2.prompt_ids.begin()));
  CHECK_EQ(a2.cached, uint32_t(a1.prompt_ids.size()));
  CHECK(a2.out_ids == b2.out_ids);
  std::printf("thinking budget 0 without the split: the next prompt restores at %u, the reply a cache-off server's OK\n",
              a2.cached);
}

// A restarted server (a new Server over the same disk directory) restores turn 2 of a conversation from the files its
// first life wrote, and answers as a server with no cache does. `long_prompt`:
// the system prompt is long enough that its pass stores more entries (a block and a snapshot every 4 ids) than
// the write queue takes (64): every one of them must still reach the disk, and the request end's snapshot after them.
void test_disk_restart(bool long_prompt) {
  const char* tmp = std::getenv("TMPDIR");
  std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/prefix_server_disk.XXXXXX";
  CHECK(::mkdtemp(dir.data()) != nullptr);
  const std::string system = words("sys", long_prompt ? 150 : 37);
  json conv = json::array({msg("system", system), msg("user", "first question here")});
  Fixture::Reply r1;
  {
    Fixture first(kStore, true, dir);
    r1 = first.chat(conv, 9);
    CHECK_EQ(r1.cached, 0u);
  }
  conv.push_back(msg("assistant", r1.content));
  conv.push_back(msg("user", "second question"));
  Fixture off{0};
  const auto expected = off.chat(conv, 7);
  Fixture::Reply r2;
  {
    Fixture second(kStore, true, dir);
    r2 = second.chat(conv, 7);
    CHECK_EQ(second.engine.state_loads, size_t(1));
  }   // its writer finishes before the directory goes
  CHECK(r2.content == expected.content && r2.out_ids == expected.out_ids);
  CHECK_EQ(r2.cached, uint32_t(r1.prompt_ids.size() + 8));
  std::filesystem::remove_all(dir);
  std::printf("disk restart%s: a new server over the directory restores turn 2 at %u ids from disk, the reply a "
              "cache-off server's\n", long_prompt ? " (a prompt of more entries than the queue takes)" : "", r2.cached);
}

// The end of the system prompt and tools in a prompt's ids (mqb::chat::SystemEnd), each format's markers one id each.
void test_system_end() {
  using mqb::chat::SystemEnd;
  MockTok tok;
  const auto end = [&](const mqb::chat::Format& f, const std::string& prompt) -> uint32_t {
    if (!SystemEnd::opens(f, prompt)) return 0;
    const std::vector<uint32_t> ids = tok.encode(prompt);
    return SystemEnd(f, tok)(ids);
  };
  const mqb::chat::Format &qwen = mqb::chat::qwen_xml(), &qwen4 = model::qwen4::chat_format(),
                          &inkling = model::inkling2::chat_format();
  const std::string sys = "<|im_start|> system \n a b c <|im_end|> \n ";
  const std::string user = "<|im_start|> user \n hi <|im_end|> \n ";
  CHECK_EQ(end(qwen, sys + user), 8u);
  CHECK_EQ(end(qwen4, sys + sys + user), 16u);   // Qwen4's effort turn, then the request's system turn
  CHECK_EQ(end(qwen, user + sys + user), 0u);    // the prompt opens with a user turn
  CHECK_EQ(end(qwen, "user: hi"), 0u);           // another template
  const std::string effort = "<|message_system|> effort <|end_message|> ", ask = "<|message_user|> hi <|end_message|> ";
  const std::string tools = "<|message_system|> tools <|end_message|> <|message_system|> a b <|end_message|> ";
  CHECK_EQ(end(inkling, tools + effort + ask), 7u);   // before the effort
  CHECK_EQ(end(inkling, effort + ask), 0u);
  std::printf("system end: each format's markers OK\n");
}

// Chats with the same system prompt and tools and different user texts: the first takes no snapshot of its own for them,
// the second stores one at their end (on the engine's grid), the third starts there - by either API - and all answer as
// the server without a cache. Other tools start cold. A system prompt under a quarter of a block gets no point, and a chat's
// next turn, which restores past the point, takes none.
void test_system_prompt() {
  constexpr uint32_t kGrid = 8;
  // `recompute`: a next turn restores prompt-pass state alone, what the server without a cache computes (the mock's decode
  // writes an answer's ids without their place in a call's grid)
  Fixture on(kStore, false, "", kGrid, /*recompute=*/true), off(0, false, "", kGrid, /*recompute=*/true);
  on.tmpl.chatml = off.tmpl.chatml = true;
  const auto both = [&](const json& conv, const json& extra) {
    const auto a = on.chat(conv, 6, extra), b = off.chat(conv, 6, extra);
    CHECK(a.status == 200 && b.status == 200);
    CHECK(a.prompt_ids == b.prompt_ids);
    CHECK(a.out_ids == b.out_ids);
    return a;
  };
  const auto tool = [](const std::string& name) {
    return json::parse(R"({"tools": [{"type": "function", "function": {"name": ")" + name +
                       R"(", "parameters": {"type": "object"}}}]})");
  };
  const std::string system = words("sys", 100);
  // user texts long enough that a prompt's own grid point lies inside them
  const auto chat = [&](const std::string& user) {
    return json::array({msg("system", system), msg("user", words(user, 12))});
  };
  const auto a = both(chat("alpha"), tool("read"));
  CHECK_EQ(a.cached, 0u);
  const uint32_t open = on.tok.id_of("<|im_start|>");
  const auto point = [&](const Fixture::Reply& r) {   // the end of the system prompt and tools, on the grid
    return uint32_t(std::find(r.prompt_ids.begin() + 1, r.prompt_ids.end(), open) - r.prompt_ids.begin()) / kGrid * kGrid;
  };
  const auto stops = [&](uint32_t p) { return std::ranges::count(on.slots.copy().stops, p); };   // the prompt calls that end there
  const uint32_t at = point(a);
  CHECK(at % on.engine.blk != 0);   // no block end: the point is its own
  CHECK_EQ(stops(at), 0);   // the first chat with them pays nothing
  json turn = chat("alpha");
  turn.push_back(msg("assistant", a.content));
  turn.push_back(msg("user", words("more", 12)));
  CHECK(both(turn, tool("read")).cached > at);
  CHECK_EQ(stops(at), 0);
  const auto second = both(chat("omega"), tool("read"));
  CHECK(second.cached < at);
  CHECK_EQ(stops(at), 1);
  const auto b = both(chat("beta"), tool("read"));
  CHECK_EQ(b.cached, at);
  CHECK_EQ(stops(at), 1);   // stored already
  const auto c = both(chat("alpha"), tool("write"));
  CHECK_EQ(c.cached, 0u);
  CHECK_EQ(stops(point(c)), point(c) == at ? 1 : 0);

  // the Messages API: the same system text, no tools, after two chat completions with it
  const auto g = both(chat("gamma"), json::object());
  CHECK_EQ(g.cached, 0u);
  const uint32_t bare = point(g);
  const auto bare0 = stops(bare);
  both(chat("epsilon"), json::object());
  CHECK_EQ(stops(bare), bare0 + 1);
  httplib::Client client("127.0.0.1", on.server->bound_port());
  const json body = {{"model", "m"}, {"max_tokens", 6}, {"system", system},
                     {"messages", json::array({msg("user", words("delta", 12))})}};
  const auto response = client.Post("/v1/messages", body.dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  // to the other server too: the mock tokenizers number words in the order they meet them
  CHECK(httplib::Client("127.0.0.1", off.server->bound_port()).Post("/v1/messages", body.dump(), "application/json"));
  const json usage = json::parse(response->body).at("usage");
  CHECK_EQ(usage.at("cache_read_input_tokens").get<uint32_t>(), bare);
  CHECK_EQ(stops(bare), bare0 + 1);

  const auto small = [&](const std::string& user) {
    return json::array({msg("system", words("few", 10)), msg("user", words(user, 12))});
  };
  const uint32_t few = point(both(small("alpha"), json::object()));
  both(small("omega"), json::object());
  CHECK_EQ(both(small("beta"), json::object()).cached, 0u);
  CHECK_EQ(stops(few), 0);
  std::printf("system prompt: a new chat with the same system prompt and tools restores at %u of %u, by either API; "
              "other tools and a short system prompt start cold OK\n", at, uint32_t(b.prompt_ids.size()));
}

// The end of the system prompt a grid step before the prompt's own point: the first alone parts the pass, and the chat's
// next turn is a hit there, answered as the server without a cache.
void test_close_points() {
  constexpr uint32_t kGrid = 8;
  for (int k = 0;; ++k) {   // lengths of the system prompt and the question, until the two points lie so
    const int n = 100 + k % 64, asks = 1 + k / 64;
    CHECK(asks < 16);
    Fixture on(kStore, false, "", kGrid, /*recompute=*/true), off(0, false, "", kGrid, /*recompute=*/true);
    on.tmpl.chatml = off.tmpl.chatml = true;
    const auto both = [&](const json& conv) {
      const auto a = on.chat(conv, 6), b = off.chat(conv, 6);
      CHECK(a.status == 200 && b.status == 200);
      CHECK(a.out_ids == b.out_ids);
      return a;
    };
    const auto chat = [&](const std::string& user) {
      return json::array({msg("system", words("sys", n)), msg("user", words(user, asks))});
    };
    const auto first = both(chat("alpha"));
    const uint32_t open = on.tok.id_of("<|im_start|>"), end = uint32_t(first.prompt_ids.size());
    const uint32_t at = uint32_t(std::find(first.prompt_ids.begin() + 1, first.prompt_ids.end(), open) -
                                 first.prompt_ids.begin()) / kGrid * kGrid;
    const uint32_t own = uint32_t(mqb::prefill::restore_grid_point(end, kGrid));
    // far enough behind a block end that the second chat, which starts there, takes the point (prefill::system_point)
    if (end % kGrid == 0) continue;   // such a prompt's end is a point of its own
    if (own != at + kGrid || at % on.engine.blk < on.engine.blk / 4 || own % on.engine.blk == 0) continue;
    // the first chat's own point lies in its own text, so the second is no hit there
    if (std::ranges::find(first.prompt_ids, on.tok.id_of("alpha0")) - first.prompt_ids.begin() >= own) continue;
    const auto stops = [&](uint32_t p) { return std::ranges::count(on.slots.copy().stops, p); };
    CHECK_EQ(stops(at), 0);
    CHECK_EQ(stops(own), 1);   // the first chat's own point stands alone
    const auto second = both(chat("omega"));
    CHECK_EQ(stops(at), 1);
    CHECK_EQ(stops(own), 1);
    json turn = chat("omega");
    turn.push_back(msg("assistant", second.content));
    turn.push_back(msg("user", words("more", 12)));
    both(json::array({msg("user", words("another", 30))}));   // takes the place: the turn finds its chat in the store alone
    CHECK_EQ(both(turn).cached, at);
    std::printf("points a grid step apart: a prompt of %u ids is parted at %u alone, and its next turn is a hit there OK\n",
                end, at);
    return;
  }
}

// A prompt that waits for its turn: the copy is told of it once, from where its chat is in the store on, and what it
// started is let go when the client hangs up, and for one that is read, once its rows are in.
void test_waiting_prompt() {
  Fixture t(kStore, false);
  const auto count = [&] { return t.slots.copy().expected().size(); };
  const auto until = [&](const auto& so) {
    for (int i = 0; i < 5000 && !so(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(so());
  };
  const json conv = json::array({msg("system", words("sys", 40)), msg("user", "first")});
  CHECK_EQ(t.chat(conv, 4).status, 200);
  json next = conv;
  next.push_back(msg("assistant", "zzz"));
  next.push_back(msg("user", "second"));
  t.engine.step_us = 3000;
  size_t before = count();
  std::thread ahead([&] { CHECK_EQ(t.chat(json::array({msg("user", "goes first")}), 200).status, 200); });
  until([&] { return count() > before && t.slots.copy().expected().back().held.expired(); });   // its prompt is read
  before = count() - 1;   // told of twice where it came between a tick's grants and its look at the queue
  std::thread behind([&] { CHECK_EQ(t.chat(next, 4).status, 200); });
  until([&] { return count() == before + 2; });
  const MockCopy::Expected waits = t.slots.copy().expected().back();
  CHECK(waits.from > 0 && waits.from < waits.ids);   // its chat's ids are in the store
  CHECK(!waits.held.expired());
  {
    httplib::Client client("127.0.0.1", t.server->bound_port());
    client.set_read_timeout(std::chrono::milliseconds(100));
    const json body = {{"model", "mock-model"}, {"max_tokens", 4}, {"messages", json::array({msg("user", "gives up")})}};
    CHECK(!client.Post("/v1/chat/completions", body.dump(), "application/json"));
  }
  until([&] { return count() == before + 3; });
  until([&] { return t.slots.copy().expected().back().held.expired(); });
  CHECK(!waits.held.expired());   // the other one still waits
  ahead.join();
  behind.join();
  for (const MockCopy::Expected& e : t.slots.copy().expected()) CHECK(e.held.expired());
  std::printf("a waiting prompt of %u ids is told of from %u on, and let go with its request OK\n", waits.ids, waits.from);
}

// While one request writes, a new one takes the other place as soon as the copies of the chat that lay there have ended,
// though the writing chat's own copies still run; and it waits as long as copies read that place.
void test_place_after_copies() {
  using namespace std::chrono;
  Fixture t(kStore, false, "", 1, false, 0, /*places=*/2);
  std::atomic<uint32_t>& copying = t.slots.copy().copying;
  const auto ask = [&](const std::string& stem) { return json::array({msg("user", words(stem, 12))}); };
  copying = 1;   // the first place's, from its prompt on
  t.engine.step_us = t.others[0].step_us = 2000;
  std::atomic<bool> writes{true};
  std::thread long_one([&] {
    CHECK_EQ(t.chat(ask("long"), 900).status, 200);
    writes = false;
  });
  while (t.slots.copy().expected().empty()) std::this_thread::sleep_for(milliseconds(1));   // it has its place
  CHECK_EQ(t.chat(ask("a"), 4).status, 200);
  const auto t0 = steady_clock::now();
  CHECK_EQ(t.chat(ask("b"), 4).status, 200);
  const double free_ms = duration<double, std::milli>(steady_clock::now() - t0).count();
  CHECK(writes);
  CHECK(free_ms < 1000 * mqb::scheduler::kPlaceWaitS / 2);
  copying = 3;
  CHECK_EQ(t.chat(ask("c"), 4).status, 200);   // its own copies run on behind it
  const size_t before = t.slots.copy().expected().size();
  std::atomic<bool> answered{false};
  std::thread next([&] {
    CHECK_EQ(t.chat(ask("d"), 4).status, 200);
    answered = true;
  });
  while (t.slots.copy().expected().size() == before) std::this_thread::sleep_for(milliseconds(1));   // it waits
  std::this_thread::sleep_for(milliseconds(int(1000 * mqb::scheduler::kPlaceWaitS / 3)));
  CHECK(!answered && writes);
  copying = 1;
  next.join();
  long_one.join();
  std::printf("a place is taken once its own copies have ended (%.0f ms for an answer beside another chat's), and not "
              "while they read it OK\n", free_ms);
}

// Requests that arrive while places still copy their chats to the store: a new chat takes a free place that does not, one
// that goes on with its chat waits for its own, and where every place copies each request waits at another: they start
// together once the copies have ended.
void test_places_that_copy() {
  using namespace std::chrono;
  Fixture t(kStore, false, "", 1, false, 0, /*places=*/4);
  MockCopy& copy = t.slots.copy();
  const auto ask = [&](const std::string& stem, int n = 12) { return json::array({msg("user", words(stem, n))}); };
  t.engine.step_us = 2000;
  std::atomic<bool> writes{true};
  std::thread long_one([&] {
    CHECK_EQ(t.chat(ask("long"), 900).status, 200);
    writes = false;
  });
  while (copy.expected().empty()) std::this_thread::sleep_for(milliseconds(1));   // it has the first place
  copy.copying = 2;   // the second place's
  const auto a = t.chat(ask("a", 8), 4);
  CHECK_EQ(a.status, 200);
  const auto timed = [&](const json& conv, uint32_t* cached = nullptr) {
    const auto t0 = steady_clock::now();
    const auto r = t.chat(conv, 4);
    CHECK_EQ(r.status, 200);
    if (cached) *cached = r.cached;
    return duration<double, std::milli>(steady_clock::now() - t0).count();
  };
  const double wait_ms = 1000 * mqb::scheduler::kPlaceWaitS, soon_ms = wait_ms / 2;
  for (const char* const stem : {"b", "c", "d"}) CHECK(timed(ask(stem)) < soon_ms);   // the places three and four
  json next = ask("a", 8);
  next.push_back(msg("assistant", a.content));
  next.push_back(msg("user", "more"));
  uint32_t cached = 0;
  std::thread own([&] { (void)timed(next, &cached); });
  std::this_thread::sleep_for(milliseconds(int(wait_ms / 5)));
  copy.copying = 0;
  own.join();
  CHECK(cached > a.prompt_ids.size());   // its answer's rows too: it went on where it lay

  copy.copying = 14;   // every free place's
  for (const char* const stem : {"e", "f", "g"}) CHECK(timed(ask(stem)) < 2 * wait_ms);
  std::vector<std::thread> three;
  std::atomic<int> answered{0};
  for (const char* const stem : {"h", "i", "k"})
    three.emplace_back([&, stem] {
      CHECK_EQ(t.chat(ask(stem), 4).status, 200);
      ++answered;
    });
  std::this_thread::sleep_for(milliseconds(int(wait_ms / 5)));
  CHECK_EQ(answered.load(), 0);
  copy.copying = 0;
  const auto t0 = steady_clock::now();
  for (std::thread& x : three) x.join();
  const double after = duration<double, std::milli>(steady_clock::now() - t0).count();
  CHECK(after < soon_ms && writes);
  long_one.join();
  std::printf("places that copy: a new chat takes one that does not, a next turn waits for its own, three that wait start "
              "together (%.0f ms) OK\n", after);
}

}  // namespace

int main() {
  test_places_that_copy();
  test_place_after_copies();
  test_close_points();
  test_waiting_prompt();
  test_system_end();
  test_system_prompt();
  test_conversation();
  test_failure();
  test_late_partner();
  test_hang_up_mid_prompt();
  test_sampling();
  test_same_prompt();
  test_history_drops_last_id();
  test_completions_unsplit();
  test_chat_unsplit();
  test_grid();
  test_grid_recompute();
  test_small_budget();
  test_sixteen_chats();
  test_budget_zero_unsplit();
  test_disk_restart(false);
  test_disk_restart(true);
  std::printf("prefix_server_test OK\n");
  return 0;
}
