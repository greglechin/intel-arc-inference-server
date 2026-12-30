// b70-serve's reconfigure in place (POST /v1/control/reconfigure, cli/serve_reconfigure.h), host only: the route's
// refusals (a non-object body, a server that switches nothing), each key applied or refused with its reason, the
// drafter switched off and back on in every copy, and every arm's reply the same bytes as before the switch.
// POST /v1/control/reset: the engine's reset_to_load, the next reply the same bytes, refused while a request runs.
// A server of two requests: the drafter and the prefix cache's size switched once the running request has finished, the
// copy back to its loaded state, the reply the same bytes; reset there; a cache on a server that started without one
// refused.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/flags.h"
#include "cli/serve_reconfigure.h"
#include "mqb/chat/dialects/qwen_xml.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/normalise.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;
using cli::flags::Arg;
using cli::flags::Help;

// The flags the test names (b70-serve's own, by name).
struct Flags {
  [[=Help("S", "")]] std::string spec = "auto";
  [[=Help("K", "")]] Arg<uint32_t> spec_max;
  [[=Help("bf16|int8", "")]] std::string kv_cache;
  [[=Help("auto|L", "")]] std::string max_len = "auto";
  [[=Help("auto|gpu|cpu", "")]] std::string host_experts = "auto";
  [[=Help("N", "")]] Arg<uint32_t> max_num_seqs{1};
  [[=Help("l0|l0-int8", "")]] Arg<std::string> prefill_backend;
  [[=Help("auto|N", "")]] Arg<std::string> prefill_chunk;
};

server::Options base() {
  server::Options o;
  o.chat_format = &mqb::chat::qwen_xml();
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  return o;
}

httplib::Result post(server::Server& s, const std::string& path, const std::string& body) {
  httplib::Client client("127.0.0.1", s.bound_port());
  return client.Post(path, body, "application/json");
}

std::string complete(server::Server& s, const std::string& prompt = "one two three") {
  const json body = {{"model", "mock-model"}, {"prompt", prompt}, {"max_tokens", 12}};
  const auto r = post(s, "/v1/completions", body.dump());
  CHECK(r);
  CHECK_EQ(r->status, 200);
  json j = json::parse(normalise(r->body, false));
  j.erase("id");   // the server's request counter
  return j.dump();
}

// What b70-serve switches in place, over a test's copy.
cli::InPlace in_place(EngineSlots& slots, const std::string& spec, uint32_t most, bool is_auto = false) {
  return {.spec = spec, .spec_auto = is_auto, .spec_max = most, .set = [&slots](uint32_t k, bool on, server::Options&) {
            for (uint32_t c = 0; c < slots.copies(); ++c) slots.copy(c).draft_with(on ? k : 0, false);
          }};
}

void loopback() {
  CHECK(server::is_loopback("127.0.0.1"));
  CHECK(server::is_loopback("127.1.2.3"));
  CHECK(server::is_loopback("::1"));
  CHECK(server::is_loopback("::ffff:127.0.0.1"));
  CHECK(!server::is_loopback("10.0.0.1"));
  CHECK(!server::is_loopback("::ffff:10.0.0.1"));
  CHECK(!server::is_loopback("fe80::1"));
  CHECK(!server::is_loopback(""));
  std::printf("loopback: 127.0.0.0/8, ::1 and the IPv4-mapped form only\n");
}

void nothing_in_place() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots s_slots(engine);
  server::Server s({tok, tmpl}, base(), s_slots);
  CHECK(s.start());
  const auto bad = post(s, "/v1/control/reconfigure", "[1]");
  CHECK(bad);
  CHECK_EQ(bad->status, 400);
  const auto none = post(s, "/v1/control/reconfigure", R"({"spec": "off"})");
  CHECK(none);
  CHECK_EQ(none->status, 409);
  CHECK(none->body.find("restart it with the new flags") != std::string::npos);
  s.stop();
  std::printf("refusals: a non-object body 400, a server without reconfigure 409\n");
}

void switch_spec() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12");
  engine.mtp = 3;
  engine.bursts = {4, 1, 3};
  EngineSlots s_slots(engine);
  server::Options o = base();
  o.reconfigure = cli::reconfigure<Flags>(in_place(s_slots, "mtp", 3, true));
  server::Server s({tok, tmpl}, o, s_slots);
  CHECK(s.start());
  const std::string mtp = complete(s);
  CHECK(engine.drafts > 0);

  const auto r = post(s, "/v1/control/reconfigure",
                      R"({"spec": "off", "spec-max": 2, "kv-cache": "int8", "max-len": 4096, "host-experts": "cpu",
                          "model": "other", "no-such-flag": 1, "spec-max-x": true})");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  const json j = json::parse(r->body);
  CHECK_EQ(j.at("applied").size(), size_t(2));
  CHECK(j.at("applied")[0] == (json{{"setting", "spec"}, {"from", "mtp"}, {"to", "off"}}));
  CHECK(j.at("applied")[1] == (json{{"setting", "spec-max"}, {"from", "3"}, {"to", "2"}}));
  std::vector<std::string> refused;
  for (const json& x : j.at("refused")) refused.push_back(x.at("setting").get<std::string>() + ": " +
                                                          x.at("reason").get<std::string>());
  CHECK_EQ(refused.size(), size_t(6));
  // nlohmann::json's objects iterate in key order
  CHECK(refused[0] == "host-experts: needs a restart: it changes what is loaded");
  CHECK(refused[1] == "kv-cache: needs a restart: it changes the memory plan");
  CHECK(refused[2] == "max-len: needs a restart: it changes the memory plan");
  CHECK(refused[3] == "model: serving another model needs a restart");
  CHECK(refused[4] == "no-such-flag: not a b70-serve flag");
  CHECK(refused[5] == "spec-max-x: not a b70-serve flag");
  engine.drafts = engine.widest = 0;
  CHECK(complete(s) == mtp);
  CHECK_EQ(engine.drafts, size_t(0));   // off: plain steps only

  const auto back = post(s, "/v1/control/reconfigure", R"({"spec": "auto"})");
  CHECK(back);
  CHECK_EQ(back->status, 200);
  CHECK(json::parse(back->body).at("applied")[0] == (json{{"setting", "spec"}, {"from", "off"}, {"to", "mtp"}}));
  CHECK(complete(s) == mtp);
  CHECK(engine.drafts > 0);
  CHECK_EQ(engine.widest, 2U);   // the K the last request set

  const auto other = post(s, "/v1/control/reconfigure", R"({"spec": "dflash", "spec-max": 4})");
  CHECK(other);
  const json oj = json::parse(other->body);
  CHECK(oj.at("applied").empty());
  CHECK(oj.at("refused")[0].at("reason") == "--spec dflash needs a restart: this server switches between mtp and off");
  CHECK(oj.at("refused")[1].at("reason") == "--spec-max 4: this server's mtp runs K 1..3; a larger K needs a restart");
  s.stop();
  std::printf("spec: mtp -> off -> mtp (auto) in the copy, K 3 -> 2, every reply the same bytes; restart "
              "flags, unknown keys and another drafter refused with their reasons\n");
}

// system_fingerprint: every reply carries it, two servers of the same setup give the same string, a switched drafter
// another one, and switched back the started one again (the change names --spec auto as mtp); a server without a setup
// gives none.
void fingerprint() {
  const auto of = [](server::Server& s) {
    const auto r = post(s, "/v1/completions", json{{"model", "mock-model"}, {"prompt", "one"}, {"max_tokens", 2}}.dump());
    CHECK(r);
    CHECK_EQ(r->status, 200);
    const json j = json::parse(r->body);
    return j.contains("system_fingerprint") ? j.at("system_fingerprint").get<std::string>() : std::string();
  };
  const auto serve = [](MockTok& tok, MockTemplate& tmpl, MockEngine& engine, EngineSlots& slots, bool setup) {
    engine.script = tok.encode("w1 w2 w3 w4");
    server::Options o = base();
    o.parallel_desc = "1 card";
    if (setup) o.fingerprint_setup = {{"export", "0123"}, {"spec", "auto"}, {"spec-max", ""}, {"kv-cache", ""}};
    o.reconfigure = cli::reconfigure<Flags>(in_place(slots, "mtp", 3, true));
    return std::make_unique<server::Server>(server::Deps{tok, tmpl}, o, slots);
  };
  MockTok tok;
  MockTemplate tmpl;
  MockEngine e1, e2, e3;
  for (MockEngine* e : {&e1, &e2, &e3}) e->mtp = 3;
  EngineSlots s1(e1), s2(e2), s3(e3);
  auto a = serve(tok, tmpl, e1, s1, true), b = serve(tok, tmpl, e2, s2, true), none = serve(tok, tmpl, e3, s3, false);
  CHECK(a->start() && b->start() && none->start());
  const std::string started = of(*a);
  CHECK(started.starts_with("b70-"));
  CHECK(of(*a) == started);
  CHECK(of(*b) == started);
  CHECK(of(*none).empty());
  CHECK(post(*a, "/v1/control/reconfigure", R"({"spec": "off"})"));
  const std::string off = of(*a);
  CHECK(!off.empty() && off != started);
  CHECK(post(*a, "/v1/control/reconfigure", R"({"spec": "auto"})"));
  CHECK(of(*a) == started);
  a->stop();
  b->stop();
  none->stop();
  // the export's digest: config.json and the weights index; another index another digest, no config.json none
  const auto dir = std::filesystem::temp_directory_path() / ("fingerprint_test_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") << R"({"model_type": "qwen4_moe"})";
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map": {"a": "model-1.safetensors"}})";
  const std::string d1 = server::export_digest(dir.string());
  CHECK_EQ(d1.size(), size_t(64));
  CHECK(server::export_digest(dir.string()) == d1);
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map": {"a": "model-2.safetensors"}})";
  CHECK(server::export_digest(dir.string()) != d1);
  std::filesystem::remove(dir / "config.json");
  CHECK(server::export_digest(dir.string()).empty());
  std::filesystem::remove_all(dir);
  std::printf("system_fingerprint: %s on both servers of one setup, another with the drafter off, the started one "
              "back on; none without a setup\n", started.c_str());
}

void reset_to_load() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12");
  EngineSlots s_slots(engine);
  server::Server s({tok, tmpl}, base(), s_slots);
  CHECK(s.start());
  const std::string first = complete(s);
  const auto r = post(s, "/v1/control/reset", "");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  CHECK_EQ(engine.load_resets, size_t(1));
  CHECK(complete(s) == first);
  engine.step_us = 40 * 1000;   // a request of 12 steps runs ~0.5 s
  std::thread running([&] { (void)complete(s); });
  while (engine.active.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  const auto busy = post(s, "/v1/control/reset", "");
  CHECK(busy);
  CHECK_EQ(busy->status, 409);
  CHECK(busy->body.find("a request is running") != std::string::npos);
  running.join();
  CHECK_EQ(engine.load_resets, size_t(1));
  s.stop();
  std::printf("reset: the engine's reset_to_load, the next reply the same bytes; refused (409) while a request runs\n");
}

struct MallocAlloc : mqb::mnemosyne::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

json reconfigure(server::Server& s, const std::string& body) {
  const auto r = post(s, "/v1/control/reconfigure", body);
  CHECK(r);
  CHECK_EQ(r->status, 200);
  return json::parse(r->body);
}

// Two requests at once as b70-serve runs them, MTP K 3, a 1 GiB prefix cache.
void several_requests() {
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine e[2];
  for (StateMockEngine& x : e) {
    x.mtp = 3;
    for (int i = 0; i < 24; ++i) x.words.push_back(tok.id_of("v" + std::to_string(i)));
  }
  EngineSlots slots{{&e[0], &e[1]}};
  MallocAlloc alloc;
  server::Options o = base();
  o.prefix_cache_bytes = size_t(1) << 30;
  o.prefix_alloc = &alloc;
  o.reconfigure = cli::reconfigure<Flags>(in_place(slots, "mtp", 3));
  server::Server s({tok, tmpl}, o, slots);
  CHECK(s.start());
  std::string prompt;
  for (int i = 0; i < 600; ++i) prompt += "w" + std::to_string(i % 40) + " ";
  const std::string drafted = complete(s, prompt);
  const auto drafts = [&] { return e[0].drafts + e[1].drafts; };
  CHECK(drafts() > 0);

  // the turn: a running request finishes first, the next one waits for the switch
  const auto runs = [&] {
    const auto r = httplib::Client("127.0.0.1", s.bound_port()).Get("/v1/status");
    CHECK(r);
    return json::parse(r->body).at("running").get<uint32_t>();
  };
  for (StateMockEngine& x : e) x.step_us = 20000;
  std::atomic<bool> ended{false};
  std::thread running([&] {
    CHECK(complete(s, prompt) == drafted);
    ended = true;
  });
  while (runs() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  CHECK(!ended);
  const json j = reconfigure(s, R"({"spec": "off", "prefill-chunk": 64, "prefix-cache-gb": 0, "max-num-seqs": 4,
                                    "prefill-backend": "l0-int8"})");
  CHECK_EQ(runs(), 0u);
  running.join();
  for (StateMockEngine& x : e) x.step_us = 0;
  CHECK_EQ(j.at("applied").size(), size_t(2));
  CHECK(j.at("applied")[0] == (json{{"setting", "spec"}, {"from", "mtp"}, {"to", "off"}}));
  CHECK(j.at("applied")[1] == (json{{"setting", "prefix-cache-gb"}, {"from", "1"}, {"to", "0"}}));
  CHECK_EQ(j.at("refused").size(), size_t(3));
  CHECK(j.at("refused")[0].at("reason") == "needs a restart: it changes the memory plan");
  CHECK(j.at("refused")[1].at("setting") == "prefill-backend");
  CHECK(j.at("refused")[2] == (json{{"setting", "prefill-chunk"},
                                    {"reason", "needs a restart: the prompt pass's buffers are planned at startup"}}));
  CHECK_EQ(slots.copy().resets_to_load, 1u);
  CHECK(e[0].pos() == 0 && e[1].pos() == 0);
  const size_t before = drafts();
  CHECK(complete(s, prompt) == drafted);
  CHECK_EQ(drafts(), before);   // off: plain steps

  const json on = reconfigure(s, R"({"spec": "mtp"})");
  CHECK_EQ(on.at("applied").size(), size_t(1));
  CHECK_EQ(slots.copy().resets_to_load, 2u);
  CHECK(complete(s, prompt) == drafted);
  CHECK(drafts() > before);

  const json bad = reconfigure(s, R"({"prefix-cache-gb": 2})");
  CHECK(bad.at("applied").empty());
  CHECK_EQ(bad.at("refused").size(), size_t(1));
  CHECK(bad.at("refused")[0].at("reason") == "this server set aside 1 GiB of pinned host memory at startup; a larger "
                                             "cache needs a restart");
  CHECK_EQ(slots.copy().resets_to_load, 2u);

  const auto r = post(s, "/v1/control/reset", "");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  CHECK_EQ(slots.copy().resets_to_load, 3u);
  CHECK(e[0].pos() == 0 && e[1].pos() == 0);
  CHECK(complete(s, prompt) == drafted);
  s.stop();
  std::printf("several requests: spec mtp -> off -> mtp, the prefix cache 1 -> 0 GiB, after the running request and with "
              "the copy as loaded, every reply the same bytes; reset; restart keys and bad values refused\n");
}

// A server that started without a prefix cache has set no memory aside for one.
void no_cache() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("w1 w2 w3");
  EngineSlots slots(engine);
  server::Options o = base();
  o.reconfigure = cli::reconfigure<Flags>(in_place(slots, "off", 0));
  server::Server s({tok, tmpl}, o, slots);
  CHECK(s.start());
  const json j = reconfigure(s, R"({"prefix-cache-gb": 4, "spec": "mtp", "spec-max": 2})");
  CHECK(j.at("applied").empty());
  CHECK_EQ(j.at("refused").size(), size_t(3));
  for (const json& x : j.at("refused")) {
    const std::string key = x.at("setting"), why = x.at("reason");
    CHECK(why == (key == "spec"       ? "--spec mtp needs a restart: this server drafts with nothing; it stays off"
                  : key == "spec-max" ? "this server started without a drafter"
                                      : "this server started with the prefix cache off and set aside no pinned host memory "
                                        "for it; a cache needs a restart"));
  }
  s.stop();
  std::printf("a server without a prefix cache or a drafter gets neither in place\n");
}

// The disk tier's cap switches in place (the cache is rebuilt over the same directory, as for prefix-cache-gb); a
// server started without the tier refuses the key.
void disk_cap() {
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine e[2], other;
  MallocAlloc alloc;
  const char* tmp = std::getenv("TMPDIR");
  std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/reconfigure_disk.XXXXXX";
  CHECK(::mkdtemp(dir.data()) != nullptr);
  server::Options without = base();
  without.prefix_cache_bytes = size_t(1) << 30;
  without.prefix_alloc = &alloc;
  server::Options o = without;
  o.prefix_disk.dir = dir;
  o.prefix_disk.cap_bytes = size_t(4) << 30;
  o.prefix_disk.model = "mock";
  EngineSlots slots{{&e[0], &e[1]}};
  o.reconfigure = cli::reconfigure<Flags>(in_place(slots, "off", 0));
  {
    server::Server s({tok, tmpl}, o, slots);
    CHECK(s.start());
    const json j = reconfigure(s, R"({"prefix-cache-disk-gb": 2})");
    CHECK_EQ(j.at("applied").size(), size_t(1));
    CHECK(j.at("applied")[0] == (json{{"setting", "prefix-cache-disk-gb"}, {"from", "4"}, {"to", "2"}}));
    const json back = reconfigure(s, R"({"prefix-cache-disk-gb": "auto"})");
    CHECK(back.at("applied")[0] == (json{{"setting", "prefix-cache-disk-gb"}, {"from", "2"}, {"to", "4"}}));
    const json bad = reconfigure(s, R"({"prefix-cache-disk-gb": 0})");
    CHECK(bad.at("applied").empty());
    CHECK(bad.at("refused")[0].at("reason") == "expects auto or a whole number of GiB above 0, as on the command line");
    s.stop();
  }   // its writer and pruner finish before the directory goes
  std::filesystem::remove_all(dir);
  EngineSlots other_slots(other);
  without.reconfigure = cli::reconfigure<Flags>(in_place(other_slots, "off", 0));
  server::Server n({tok, tmpl}, without, other_slots);
  CHECK(n.start());
  const json off = reconfigure(n, R"({"prefix-cache-disk-gb": 2})");
  CHECK(off.at("refused")[0].at("reason") ==
        "this server started without --prefix-cache-disk; the disk tier needs a restart");
  n.stop();
  std::printf("disk cap: prefix-cache-disk-gb switches in place, refused without the tier or at 0\n");
}

// The disk tier's directory replaced by a file after the start: a reset and a reconfigure cannot start the tier again, keep the prefix cache in RAM, say so, and the next request is served.
void disk_gone() {
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine engine, two[2];
  for (int i = 0; i < 24; ++i)
    for (StateMockEngine* e : {&engine, &two[0], &two[1]}) e->words.push_back(tok.id_of("w" + std::to_string(i)));
  MallocAlloc alloc;
  const char* tmp = std::getenv("TMPDIR");
  std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/reconfigure_gone.XXXXXX";
  CHECK(::mkdtemp(dir.data()) != nullptr);
  // The live server's writer may be renaming a file into the directory meanwhile: delete until it is gone.
  const auto gone = [&dir] {
    std::error_code renamed;
    while (std::filesystem::exists(dir)) std::filesystem::remove_all(dir, renamed);
    std::ofstream(dir) << "not a directory";
  };
  server::Options o = base();
  o.prefix_cache_bytes = size_t(1) << 30;
  o.prefix_alloc = &alloc;
  o.prefix_disk.dir = dir;
  o.prefix_disk.cap_bytes = size_t(4) << 30;
  o.prefix_disk.model = "mock";
  const std::string warning = "the disk tier did not start again";
  {
    EngineSlots s_slots(engine);
    server::Server s({tok, tmpl}, o, s_slots);
    CHECK(s.start());
    const std::string first = complete(s);
    gone();
    const auto r = post(s, "/v1/control/reset", "");
    CHECK(r);
    CHECK_EQ(r->status, 200);
    CHECK(json::parse(r->body).at("warning").get<std::string>().starts_with(warning));
    CHECK(complete(s) == first);
    s.stop();
  }
  std::filesystem::remove_all(dir);
  CHECK(std::filesystem::create_directory(dir));
  EngineSlots slots{{&two[0], &two[1]}};
  o.reconfigure = cli::reconfigure<Flags>(in_place(slots, "off", 0));
  {
    server::Server s({tok, tmpl}, o, slots);
    CHECK(s.start());
    const std::string first = complete(s);
    gone();
    const json j = reconfigure(s, R"({"prefix-cache-disk-gb": 2})");
    CHECK_EQ(j.at("applied").size(), size_t(1));
    CHECK(j.at("warning").get<std::string>().starts_with(warning));
    CHECK(complete(s) == first);
    s.stop();
  }
  std::filesystem::remove_all(dir);
  std::printf("disk gone: a reset and a reconfigure keep the prefix cache in RAM, say so, and serve the next "
              "request\n");
}

}  // namespace

int main() {
  loopback();
  nothing_in_place();
  switch_spec();
  fingerprint();
  reset_to_load();
  several_requests();
  no_cache();
  disk_cap();
  disk_gone();
  return 0;
}
