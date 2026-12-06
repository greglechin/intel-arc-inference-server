// host only: the llama.cpp-style `timings` object every completion response carries with --request-timings (what
// llama-swap's Activity page reads for prefill and decode speed, cached tokens and draft acceptance). On the serial
// server (a scripted engine, the prefix cache, MTP and prompt lookup) and on a server of several requests
// (server::Scheduler over MockBatchEngine), for /v1/chat/completions and /v1/completions, as a body, as a stream with
// the usage chunk and as a stream without it: the counts follow the usage block, the rates follow the milliseconds,
// and the time a request waits behind others is not in prompt_ms. Without the flag no response has `timings`.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

server::Options options(bool timings = true) {
  server::Options o;
  o.request_timings = timings;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  return o;
}

enum class Mode { Body, StreamUsage, Stream };   // a body, a stream with stream_options.include_usage, a bare stream

struct Reply {
  json frame;           // the body, or the one stream frame that carries `timings`
  json usage;           // null when the response has none
  double wall_ms = 0;
  std::string finish;
};

json chat_request(const std::string& text, uint32_t max_tokens) {
  return {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", text}}})},
          {"max_tokens", max_tokens}};
}

json completion_request(const std::string& text, uint32_t max_tokens) {
  return {{"model", "mock-model"}, {"prompt", text}, {"max_tokens", max_tokens}};
}

// POSTs `request` as `mode` asks. A stream's `timings` must be on one frame and it must be the last JSON frame before
// [DONE] (llama.cpp's place for it, and the one a client reading the last chunk finds it in).
Reply post(server::Server& s, const std::string& path, json request, Mode mode) {
  request["stream"] = mode != Mode::Body;
  if (mode == Mode::StreamUsage) request["stream_options"] = {{"include_usage", true}};
  httplib::Client client("127.0.0.1", s.bound_port());
  std::string raw;
  const auto t0 = std::chrono::steady_clock::now();
  const auto response = client.Post(path, httplib::Headers(), request.dump(), "application/json",
                                    [&raw](const char* d, size_t n) {
                                      raw.append(d, n);
                                      return true;
                                    },
                                    nullptr);
  CHECK(response);
  CHECK_EQ(response->status, 200);
  Reply r;
  r.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (mode == Mode::Body) {
    r.frame = json::parse(raw);
    r.usage = r.frame.at("usage");
    r.finish = r.frame.at("choices").at(0).at("finish_reason");
    return r;
  }
  std::vector<json> frames;
  for (size_t begin = 0; begin < raw.size();) {
    const size_t end = raw.find("\n\n", begin);
    if (end == std::string::npos) break;
    const std::string frame = raw.substr(begin, end - begin);
    begin = end + 2;
    if (frame != "data: [DONE]") frames.push_back(json::parse(frame.substr(6)));
  }
  CHECK(raw.size() >= 14 && raw.compare(raw.size() - 14, 14, "data: [DONE]\n\n") == 0);
  size_t with_timings = 0;
  for (const json& f : frames) {
    if (f.contains("timings")) ++with_timings;
    if (f.contains("usage")) r.usage = f.at("usage");
    if (!f.at("choices").empty() && !f.at("choices").at(0).at("finish_reason").is_null())
      r.finish = f.at("choices").at(0).at("finish_reason");
  }
  CHECK_EQ(with_timings, size_t(1));
  CHECK(frames.back().contains("timings"));
  CHECK_EQ(frames.back().contains("usage"), mode == Mode::StreamUsage);
  r.frame = frames.back();
  return r;
}

double number(const json& t, const char* key) { return t.at(key).get<double>(); }

void near(double got, double want) { CHECK_NEAR(got, want, 1e-9 * std::max(1.0, std::fabs(want))); }

// llama.cpp's fields and their meanings: prompt_n + cache_n the whole prompt, predicted_n the generated ids, the rates
// the counts over the milliseconds (the decode rate over the ids after the first, which the prompt pass produced).
void check_timings(const json& t, uint32_t prompt_tokens, uint32_t completion_tokens, uint32_t cached) {
  CHECK_EQ(t.at("cache_n").get<uint32_t>(), cached);
  CHECK_EQ(t.at("prompt_n").get<uint32_t>(), prompt_tokens - cached);
  CHECK_EQ(t.at("predicted_n").get<uint32_t>(), completion_tokens);
  const double prompt_ms = number(t, "prompt_ms"), predicted_ms = number(t, "predicted_ms");
  const double steps = completion_tokens - 1.0, prompt_n = prompt_tokens - cached;
  CHECK(prompt_ms > 0 && predicted_ms > 0);
  near(number(t, "prompt_per_token_ms"), prompt_ms / prompt_n);
  near(number(t, "prompt_per_second"), prompt_n / prompt_ms * 1000);
  near(number(t, "predicted_per_token_ms"), predicted_ms / steps);
  near(number(t, "predicted_per_second"), steps / predicted_ms * 1000);
  for (const auto& [key, value] : t.items()) {
    (void)value;
    CHECK(key == "cache_n" || key == "prompt_n" || key == "prompt_ms" || key == "prompt_per_token_ms" ||
          key == "prompt_per_second" || key == "predicted_n" || key == "predicted_ms" ||
          key == "predicted_per_token_ms" || key == "predicted_per_second" || key == "draft_n" ||
          key == "draft_n_accepted");
  }
}

// One request in every route and mode: the counts of the usage block (a bare stream has none: the first request's
// stand in) and no draft fields.
void check_routes(server::Server& s, uint32_t prompt_chat, uint32_t prompt_text, uint32_t completion_tokens,
                  const std::string& chat_text, const std::string& text) {
  for (const bool chat : {true, false}) {
    const uint32_t prompt = chat ? prompt_chat : prompt_text;
    for (const Mode mode : {Mode::Body, Mode::StreamUsage, Mode::Stream}) {
      const Reply r = chat ? post(s, "/v1/chat/completions", chat_request(chat_text, completion_tokens), mode)
                           : post(s, "/v1/completions", completion_request(text, completion_tokens), mode);
      const json& t = r.frame.at("timings");
      if (mode == Mode::Stream) {
        CHECK(r.usage.is_null());
      } else {
        CHECK_EQ(r.usage.at("prompt_tokens").get<uint32_t>(), prompt);
        CHECK_EQ(r.usage.at("completion_tokens").get<uint32_t>(), completion_tokens);
        CHECK_EQ(r.usage.contains("prompt_tokens_details"), chat);   // the usage block as it was
      }
      check_timings(t, prompt, completion_tokens, 0);
      CHECK(!t.contains("draft_n") && !t.contains("draft_n_accepted"));
    }
  }
}

uint32_t tokens_of(server::Server& s, const json& request) {
  httplib::Client client("127.0.0.1", s.bound_port());
  const auto response = client.Post("/tokenize", request.dump(), "application/json");
  CHECK(response);
  return json::parse(response->body).at("count").get<uint32_t>();
}

// The serial server: every route and mode, the decode time is the engine's, and no drafts are reported.
void case_serial() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.step_ms = 3;
  engine.script = tok.encode("one two three four five six");
  server::Server s({tok, tmpl, engine}, options());
  CHECK(s.start());
  const uint32_t prompt_chat = tokens_of(s, chat_request("tell me", 1));
  const uint32_t prompt_text = tokens_of(s, completion_request("tell me", 1));
  check_routes(s, prompt_chat, prompt_text, 6, "tell me", "tell me");
  const Reply r = post(s, "/v1/completions", completion_request("tell me", 6), Mode::Body);
  CHECK(number(r.frame.at("timings"), "predicted_ms") >= 5 * 3.0);   // five decode steps of 3 ms
  s.stop();
  std::printf("serial: chat and completions, body / stream with usage / bare stream: timings on the last frame\n");
}

// MTP: draft_n is the drafts each iteration verified, draft_n_accepted the ids it kept beyond its first. Seven ids are
// consumed (six words and the EOS) in bursts of four: two iterations of three drafts each, 7 - 2 kept.
void case_serial_mtp() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.mtp = 3;
  engine.bursts = {4};
  engine.script = tok.encode("one two three four five six");
  server::Server s({tok, tmpl, engine}, options());
  CHECK(s.start());
  for (const Mode mode : {Mode::Body, Mode::StreamUsage, Mode::Stream}) {
    const Reply r = post(s, "/v1/completions", completion_request("tell me", 100), mode);
    const json& t = r.frame.at("timings");
    CHECK_EQ(t.at("predicted_n").get<uint32_t>(), 6U);
    CHECK_EQ(t.at("draft_n").get<uint32_t>(), 6U);
    CHECK_EQ(t.at("draft_n_accepted").get<uint32_t>(), 5U);
  }
  s.stop();
  std::printf("serial mtp: draft_n 6, draft_n_accepted 5 on every route\n");
}

// Prompt lookup: the drafts are the proposals the engine verified, the kept ones its ids less one per iteration.
void case_serial_lookup() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.lookup_k = 3;
  const std::string prompt = "a b c d e f a b c d e f a b";
  engine.script = tok.encode("c d e f a b c d e f");
  server::Options o = options();
  o.spec_lookup = true;
  o.lookup_min_match = 2;
  o.lookup_adaptive.max_k = 3;
  o.lookup_adaptive.cost = server::MtpCost::int8_head().with_free_drafts();
  server::Server s({tok, tmpl, engine}, o);
  CHECK(s.start());
  const Reply r = post(s, "/v1/completions", completion_request(prompt, 100), Mode::Body);
  const json& t = r.frame.at("timings");
  size_t proposed = 0;
  for (const auto& d : engine.proposals) proposed += d.size();
  CHECK(proposed > 0);
  CHECK_EQ(t.at("draft_n").get<size_t>(), proposed);
  // the ten words and the EOS are consumed, the first of each iteration is not a kept draft
  CHECK_EQ(t.at("draft_n_accepted").get<size_t>(), size_t(11) - engine.proposals.size());
  s.stop();
  std::printf("serial lookup: draft_n %zu over %zu iterations\n", proposed, engine.proposals.size());
}

// The prefix cache: the second turn restores part of its prompt: cache_n is what usage reports as cached.
void case_serial_cache() {
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine engine;
  for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
  MallocAlloc alloc;
  server::Options o = options();
  o.prefix_cache_bytes = size_t(1) << 20;
  o.prefix_alloc = &alloc;
  o.prefix_split_last = true;
  server::Server s({tok, tmpl, engine}, o);
  CHECK(s.start());
  std::string text;
  for (int i = 0; i < 40; ++i) text += "w" + std::to_string(i % 7) + " ";
  const Reply cold = post(s, "/v1/chat/completions", chat_request(text, 6), Mode::Body);
  CHECK_EQ(cold.frame.at("timings").at("cache_n").get<uint32_t>(), 0U);
  for (const Mode mode : {Mode::Body, Mode::StreamUsage, Mode::Stream}) {
    const Reply r = post(s, "/v1/chat/completions", chat_request(text, 6), mode);
    const json& t = r.frame.at("timings");
    const uint32_t prompt = cold.usage.at("prompt_tokens").get<uint32_t>();
    const uint32_t cached = t.at("cache_n").get<uint32_t>();
    CHECK(cached > 0);
    if (mode != Mode::Stream)
      CHECK_EQ(r.usage.at("prompt_tokens_details").at("cached_tokens").get<uint32_t>(), cached);
    check_timings(t, prompt, 6, cached);
  }
  s.stop();
  std::printf("serial prefix cache: cache_n = usage cached_tokens, prompt_n the rest\n");
}

// A request that waits for the engine does not count the wait: the second request's prompt_ms is its own work.
void case_serial_queue() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.step_ms = 25;
  engine.script = tok.encode("one two three four five six");
  server::Server s({tok, tmpl, engine}, options());
  CHECK(s.start());
  Reply first, second;
  std::thread a([&] { first = post(s, "/v1/completions", completion_request("tell me", 6), Mode::Body); });
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  second = post(s, "/v1/completions", completion_request("tell me", 6), Mode::Body);
  a.join();
  CHECK(second.wall_ms > 100);   // it waited for the first
  CHECK(number(second.frame.at("timings"), "prompt_ms") < 50);
  s.stop();
  std::printf("serial queue: waited %.0f ms behind another request, prompt_ms %.1f\n", second.wall_ms,
              number(second.frame.at("timings"), "prompt_ms"));
}

// A server of several requests over the mock batch engine, which says what it is before the server reads it.
struct Batched {
  struct Engine : MockBatchEngine {
    Engine(MockTok& tok, uint32_t slots, uint32_t spec_k, int step_micros) : MockBatchEngine(slots, 2048) {
      spec = spec_k;
      step_us = step_micros;
      peek = true;
      words.clear();
      for (int i = 0; i < 24; ++i) words.push_back(tok.id_of("w" + std::to_string(i)));
    }
  };
  explicit Batched(uint32_t slots, uint32_t spec = 0, size_t cache_bytes = 0, int step_us = 0, bool timings = true)
      : batch(tok, slots, spec, step_us),
        server({tok, tmpl, serial_view}, make_options(cache_bytes, timings), &batch) {
    CHECK(server.start());
  }
  ~Batched() { server.stop(); }
  server::Options make_options(size_t cache_bytes, bool timings) {
    server::Options o = options(timings);
    o.prefix_cache_bytes = cache_bytes;
    o.prefix_alloc = &alloc;
    o.prefix_split_last = true;
    return o;
  }
  MockTok tok;
  MockTemplate tmpl;
  MockEngine serial_view;
  MallocAlloc alloc;
  Engine batch;
  server::Server server;
};

// Without --request-timings no response, in any route or mode, mentions `timings`: the bodies are what they were.
void check_absent(server::Server& s) {
  for (const bool chat : {true, false}) {
    for (const Mode mode : {Mode::Body, Mode::StreamUsage, Mode::Stream}) {
      json request = chat ? chat_request("tell me", 6) : completion_request("tell me", 6);
      request["stream"] = mode != Mode::Body;
      if (mode == Mode::StreamUsage) request["stream_options"] = {{"include_usage", true}};
      httplib::Client client("127.0.0.1", s.bound_port());
      const auto response = client.Post(chat ? "/v1/chat/completions" : "/v1/completions", request.dump(),
                                        "application/json");
      CHECK(response);
      CHECK_EQ(response->status, 200);
      CHECK(response->body.find("timings") == std::string::npos);
      CHECK_EQ(response->body.find("\"usage\"") != std::string::npos, mode != Mode::Stream);
    }
  }
}

void case_off() {
  {
    MockTok tok;
    MockTemplate tmpl;
    MockEngine engine;
    engine.mtp = 3;
    engine.script = tok.encode("one two three four five six");
    server::Server s({tok, tmpl, engine}, options(false));
    CHECK(s.start());
    check_absent(s);
    s.stop();
  }
  Batched b(2, /*spec=*/3, 0, 0, /*timings=*/false);
  check_absent(b.server);
  std::printf("without --request-timings: no `timings` in any route or mode, serial and batched\n");
}

void case_batched() {
  Batched b(2);
  const uint32_t prompt_chat = tokens_of(b.server, chat_request("tell me", 1));
  const uint32_t prompt_text = tokens_of(b.server, completion_request("tell me", 1));
  check_routes(b.server, prompt_chat, prompt_text, 6, "tell me", "tell me");
  std::printf("batched: chat and completions, body / stream with usage / bare stream: timings on the last frame\n");
}

// Speculative decoding under the scheduler: one fixed K of 3 per iteration, 3 drafts asked for each; the ids the
// iterations kept beyond their first are the accepted drafts.
void case_batched_spec() {
  Batched b(2, /*spec=*/3);
  for (const Mode mode : {Mode::Body, Mode::StreamUsage, Mode::Stream}) {
    b.batch.spec_log.clear();
    const Reply r = post(b.server, "/v1/completions", completion_request("tell me", 20), mode);
    const json& t = r.frame.at("timings");
    CHECK_EQ(t.at("predicted_n").get<uint32_t>(), 20U);
    size_t iterations = 0;
    for (const auto& [slot, log] : b.batch.spec_log) {
      (void)slot;
      iterations += log.size();
    }
    CHECK(iterations > 0);
    CHECK_EQ(t.at("draft_n").get<size_t>(), 3 * iterations);
    // every id is consumed but the last iteration's, which a max_tokens cut: draft_n_accepted = ids - iterations
    CHECK_EQ(t.at("draft_n_accepted").get<size_t>(), 20 - iterations);
  }
  std::printf("batched spec: draft_n = 3 per iteration, draft_n_accepted = ids - iterations\n");
}

void case_batched_cache() {
  Batched b(2, 0, size_t(1) << 20);
  std::string text;
  for (int i = 0; i < 40; ++i) text += "w" + std::to_string(i % 7) + " ";
  const Reply cold = post(b.server, "/v1/chat/completions", chat_request(text, 6), Mode::Body);
  CHECK_EQ(cold.frame.at("timings").at("cache_n").get<uint32_t>(), 0U);
  for (const Mode mode : {Mode::Body, Mode::StreamUsage, Mode::Stream}) {
    const Reply r = post(b.server, "/v1/chat/completions", chat_request(text, 6), mode);
    const json& t = r.frame.at("timings");
    const uint32_t cached = t.at("cache_n").get<uint32_t>();
    CHECK(cached > 0);
    if (mode != Mode::Stream)
      CHECK_EQ(r.usage.at("prompt_tokens_details").at("cached_tokens").get<uint32_t>(), cached);
    check_timings(t, cold.usage.at("prompt_tokens").get<uint32_t>(), 6, cached);
  }
  std::printf("batched prefix cache: cache_n = usage cached_tokens, prompt_n the rest\n");
}

// Three requests on two slots, each decoding for ~300 ms: the one that waits for a slot has waited ~240 ms and its
// prompt_ms is still its own work (one step in flight and its prefill).
void case_batched_queue() {
  Batched b(2, 0, 0, /*step_us=*/50000);
  std::vector<Reply> replies(3);
  std::vector<std::thread> threads;
  for (size_t i = 0; i < replies.size(); ++i) {
    threads.emplace_back([&, i] {
      replies[i] = post(b.server, "/v1/completions", completion_request("tell me", 6), Mode::Body);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }
  for (std::thread& t : threads) t.join();
  double waited = 0, longest_prompt = 0;
  for (const Reply& r : replies) {
    waited = std::max(waited, r.wall_ms);
    longest_prompt = std::max(longest_prompt, number(r.frame.at("timings"), "prompt_ms"));
  }
  CHECK(waited > 400);   // the third started after one of the others finished
  CHECK(longest_prompt < 150);
  std::printf("batched queue: slowest request %.0f ms, longest prompt_ms %.1f\n", waited, longest_prompt);
}

}  // namespace

int main() {
  case_off();
  case_serial();
  case_serial_mtp();
  case_serial_lookup();
  case_serial_cache();
  case_serial_queue();
  case_batched();
  case_batched_spec();
  case_batched_cache();
  case_batched_queue();
  return 0;
}
