// tool_choice without a grammar (mqb/chat/format.h ToolOpener, Sampling::banned), host only:
//   1. each format's opener: the text written where the answer starts - after the reasoning's close and what the
//      template writes after it, or before the first id with no reasoning - and the format's own parser reading the
//      forced text and the model's arguments as a call to the forced name (Qwen / Qwen3.8, Qwen4, Inkling);
//   2. a banned id is never drawn, greedy or sampled, and the candidate rows are not used while one is banned;
//   3. tool_choice as both APIs send it, and the refusals;
//   4. the server over a made-up model, one request and two at once, with drafts and without: the forced ids land right
//      after the reasoning's end (or first, with thinking off), the reply holds the forced call; with none the call
//      opener is never drawn, wherever it would stand in a run;
//   5. a call the thinking ends in, never closed: a call with auto, reasoning with none.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "model/inkling2/chat.h"
#include "model/inkling2/chat_output.h"
#include "model/qwen4/chat.h"
#include "mqb/chat/dialects/qwen_xml.h"
#include "mqb/chat/format.h"
#include "mqb/chat/opener.h"
#include "mqb/speculation/spec_accept.h"
#include "server/anthropic.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using mqb::chat::ToolOpener;

const json kTools = json::array({{{"type", "function"},
                                  {"function", {{"name", "get_weather"},
                                                {"parameters", {{"type", "object"},
                                                                {"properties", {{"city", {{"type", "string"}}}}}}}}}},
                                 {{"type", "function"}, {"function", {{"name", "get_time"}, {"parameters", {{"type", "object"}}}}}}});

// The opener fed `pieces` one by one; the text it writes once it is due (empty: never due).
std::string opened(ToolOpener& o, const std::vector<std::string>& pieces) {
  for (const std::string& p : pieces) {
    if (o.due()) break;
    o.push(p);
  }
  return o.due() ? o.take() : "";
}

void check_one_call(const mqb::chat::ParsedOutput& p, const std::string& name) {
  CHECK_EQ(p.tool_calls.size(), size_t(1));
  CHECK_EQ(p.tool_calls[0].name, name);
  CHECK_EQ(p.tool_calls[0].arguments, ojson({{"city", "Paris"}}));
}

// ---- 1. the openers ----

void qwen() {
  const mqb::chat::Format& f = mqb::chat::qwen_xml();
  const std::string prompt = "<|im_start|>assistant\n<think>\n";
  ToolOpener named(f, prompt, "get_weather");
  CHECK(!named.due());
  const std::string text = opened(named, {"Plan", " it.", "\n", "</think>"});
  CHECK_EQ(text, std::string("\n\n<tool_call>\n<function=get_weather>\n"));
  CHECK(!named.due());
  const std::string out = "Plan it.\n</think>" + text + "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
  const mqb::chat::ParsedOutput p = mqb::chat::parse_output(out, true, kTools);
  CHECK_EQ(p.reasoning, std::string("Plan it."));
  CHECK(p.content.empty());
  check_one_call(p, "get_weather");
  // the model wrote the template's newlines with the close: only the call is left
  ToolOpener any(f, prompt, "");
  CHECK_EQ(opened(any, {"x", "</think>\n\n"}), std::string("<tool_call>\n"));
  // thinking off: before the first id
  ToolOpener off(f, "<|im_start|>assistant\n<think>\n\n</think>\n\n", "get_time");
  CHECK(off.due());
  CHECK_EQ(off.take(), std::string("<tool_call>\n<function=get_time>\n"));
  CHECK(any.banned().empty());
  std::printf("qwen: the call after </think> and its newlines, the parser reads get_weather; thinking off: first\n");
}

void qwen4() {
  const mqb::chat::Format& f = model::qwen4::chat_format();
  const std::string prompt = "<|im_start|>assistant\n<think>";
  ToolOpener named(f, prompt, "get_weather");
  const std::string text = opened(named, {"Plan it.", "</think>"});
  CHECK_EQ(text, std::string("<tool_call>\n<function=get_weather>\n"));   // the encoder writes nothing between
  const auto parser = mqb::chat::output_parser(f, prompt, kTools);
  const mqb::chat::ParsedOutput p = mqb::chat::fold_output(
      *parser, "Plan it.</think>" + text + "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>");
  CHECK_EQ(p.reasoning, std::string("Plan it."));
  check_one_call(p, "get_weather");
  ToolOpener off(f, "<|im_start|>assistant\n<think></think>", "");
  CHECK(off.due());
  CHECK_EQ(off.take(), std::string("<tool_call>\n"));
  std::printf("qwen4: the call right after </think>; effort off: first\n");
}


void inkling() {
  const mqb::chat::Format& f = model::inkling2::chat_format();
  const std::string prompt = "<|message_user|><|content_text|>hi<|end_message|>";
  ToolOpener named(f, prompt, "get_weather");
  const std::string text =
      opened(named, {"<|message_model|>", "<|content_thinking|>", "Plan it.", "<|end_message|>"});
  CHECK_EQ(text, std::string("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":"));
  const std::string out = "<|message_model|><|content_thinking|>Plan it.<|end_message|>" + text + "{\"city\":\"Paris\"}}<|end_message|>";
  const mqb::chat::ParsedOutput p = model::inkling2::parse_output_inkling2(out, kTools);
  CHECK_EQ(p.reasoning, std::string("Plan it."));
  CHECK(p.content.empty());
  check_one_call(p, "get_weather");
  // thinking off: the prompt's open text block is closed empty first
  const std::string off_prompt = prompt + "<|message_model|><|content_text|>";
  ToolOpener off(f, off_prompt, "get_weather");
  CHECK(off.due());
  const std::string off_text = off.take();
  CHECK_EQ(off_text, "<|end_message|>" + text);
  const auto parser = mqb::chat::output_parser(f, off_prompt, kTools);
  const mqb::chat::ParsedOutput q = mqb::chat::fold_output(*parser, off_text + "{\"city\":\"Paris\"}}<|end_message|>");
  CHECK(q.content.empty());
  check_one_call(q, "get_weather");
  // required: the block header, the markers of every block but a call banned from there on
  ToolOpener any(f, prompt, "");
  CHECK_EQ(opened(any, {"<|message_model|>", "<|content_text|>"}), std::string("<|end_message|><|message_model|>"));
  CHECK_EQ(any.banned().size(), size_t(4));
  CHECK(std::ranges::find(any.banned(), std::string("<|content_text|>")) != any.banned().end());
  CHECK(f.call_markers() == std::vector<std::string>{"<|content_invoke_tool_json|>"});
  CHECK(mqb::chat::qwen_xml().call_markers() == std::vector<std::string>{"<tool_call>"});
  std::printf("inkling: the call block after the thinking block; thinking off: the text block closed first\n");
}

// ---- 2. the ban ----

void banned_never_drawn() {
  std::vector<float> row(64, 0.0f);
  row[7] = 9.0f;   // the leader
  row[3] = 5.0f;
  const std::vector<uint32_t> ban{7};
  server::Sampling greedy;
  greedy.ban(ban);
  CHECK(!greedy.greedy);
  CHECK_EQ(greedy.top_k, 1u);
  CHECK(!mqb::speculation::top_rows_exact(greedy, 64));
  const mqb::speculation::FilteredProbs g = mqb::speculation::filter_probs(row.data(), uint32_t(row.size()), greedy);
  CHECK(g.ids == std::vector<uint32_t>{3});
  server::Sampling sampled;
  sampled.greedy = false;
  sampled.top_k = 0;
  sampled.top_p = 1.0f;
  sampled.ban(ban);
  CHECK(!sampled.greedy);
  CHECK_EQ(sampled.top_k, 0u);
  const mqb::speculation::FilteredProbs s = mqb::speculation::filter_probs(row.data(), uint32_t(row.size()), sampled);
  CHECK_EQ(s.prob(7), 0.0);
  for (uint32_t at = 0; at < 200; ++at) CHECK(mqb::speculation::draw(s, mqb::speculation::Noise{1234, at}) != 7);
  std::printf("ban: the leader is never drawn (greedy takes the next, 200 sampled draws miss it)\n");
}

// ---- 3. parsing ----

template <typename F>
void expect_refused(F parse, const std::string& want) {
  try {
    parse();
    CHECK(false);
  } catch (const server::BadRequest& e) {
    if (std::string(e.what()).find(want) == std::string::npos) std::fprintf(stderr, "refused: %s\n", e.what());
    CHECK(std::string(e.what()).find(want) != std::string::npos);
  }
}

void parsing() {
  using C = server::Request::ToolChoice;
  const auto openai = [](json choice, json tools = kTools) {
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"tools", tools}};
    if (!choice.is_null()) body["tool_choice"] = choice;
    return server::parse_request(body.dump(), true);
  };
  CHECK(openai(nullptr).tool_choice == C::Auto);
  CHECK(openai("auto").tool_choice == C::Auto);
  CHECK(openai("none").tool_choice == C::None);
  CHECK_EQ(openai("none").tools.size(), size_t(2));   // the tools stay in the prompt
  CHECK(openai("required").tool_choice == C::Required);
  const server::Request named = openai({{"type", "function"}, {"function", {{"name", "get_time"}}}});
  CHECK(named.tool_choice == C::Named);
  CHECK_EQ(named.tool_choice_name, std::string("get_time"));
  expect_refused([&] { openai({{"type", "function"}, {"function", {{"name", "nope"}}}}); }, "not in tools");
  expect_refused([&] { openai("required", nullptr); }, "tools is empty");
  expect_refused([&] { openai("sometimes"); }, "tool_choice must be");

  const auto messages = [](json choice) {
    json body = {{"max_tokens", 64},
                 {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                 {"tools", json::array({{{"name", "get_weather"}, {"input_schema", {{"type", "object"}}}}})}};
    if (!choice.is_null()) body["tool_choice"] = choice;
    return server::parse_messages(body.dump(), server::Sampling{}, nullptr);
  };
  CHECK(messages({{"type", "auto"}}).tool_choice == C::Auto);
  CHECK(messages({{"type", "any"}}).tool_choice == C::Required);
  CHECK(messages({{"type", "none"}}).tool_choice == C::None);
  CHECK_EQ(messages({{"type", "none"}}).tools.size(), size_t(1));
  const server::Request tool = messages({{"type", "tool"}, {"name", "get_weather"}, {"disable_parallel_tool_use", true}});
  CHECK(tool.tool_choice == C::Named);
  CHECK_EQ(tool.tool_choice_name, std::string("get_weather"));
  expect_refused([&] { messages({{"type", "tool"}, {"name", "get_time"}}); }, "not in tools");
  expect_refused([&] { messages({{"type", "tool"}}); }, "needs a string name");
  expect_refused([&] { messages({{"type", "maybe"}}); }, "auto, any, tool or none");
  std::printf("parsing: both APIs' forms; a name not in tools, a forced call with no tools and unknown forms refused\n");
}

// ---- 4. the server ----

// Every text encodes to one id a byte (scripted text decodes byte-exact), the same ids for the same text.
struct ExactTok : MockTok {
  std::map<std::string, std::vector<uint32_t>, std::less<>> cache;
  std::vector<uint32_t> encode(std::string_view text) override {
    std::lock_guard<std::recursive_mutex> lock(mu);
    auto it = cache.find(text);
    if (it == cache.end()) it = cache.emplace(std::string(text), raw(std::string(text), 1)).first;
    return it->second;
  }
};

template <typename Tok>
struct Fixture {
  // `places` requests at once, `mtp` drafts a round at most, with a prefix cache or without.
  explicit Fixture(uint32_t places = 1, uint32_t mtp = 0, bool cache = false) {
    tmpl.think_tag = true;
    engine.mtp = other.mtp = mtp;
    slots.reset(places == 1 ? new EngineSlots(engine) : new EngineSlots{{&engine, &other}});
    ::server::Options o;
    o.chat_format = &mqb::chat::qwen_xml();
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "mock-model";
    o.eos_ids = {248046};
    if (cache) {
      o.prefix_cache_bytes = size_t(1) << 24;
      o.prefix_alloc = &alloc;
    }
    server = std::make_unique<::server::Server>(::server::Deps{tok, tmpl}, std::move(o), *slots);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }
  json post(const std::string& path, json body) {
    httplib::Client client("127.0.0.1", server->bound_port());
    client.set_read_timeout(60);
    const auto r = client.Post(path, body.dump(), "application/json");
    CHECK(r);
    if (r->status != 200) std::fprintf(stderr, "%s\n", r->body.c_str());
    CHECK_EQ(r->status, 200);
    return json::parse(r->body);
  }
  Tok tok;
  MockTemplate tmpl;
  // Its state for the prefix cache is where its script stands, and its prompt.
  struct Scripted : MockEngine {
    uint32_t block() override { return 1024; }   // no prompt here fills one
    size_t state_bytes() override { return sizeof(uint64_t) + 1024 * sizeof(uint32_t); }
    size_t kv_bytes(uint32_t) override { return sizeof(uint32_t); }
    void save_state(void* host) override {
      const uint64_t n = last_prompt.size();
      std::memcpy(host, &n, sizeof n);
      std::memcpy(static_cast<uint8_t*>(host) + sizeof n, last_prompt.data(), n * sizeof(uint32_t));
    }
    void load_state(const void* host, uint32_t) override {
      uint64_t n = 0;
      std::memcpy(&n, host, sizeof n);
      begin();
      last_prompt.resize(n);
      std::memcpy(last_prompt.data(), static_cast<const uint8_t*>(host) + sizeof n, n * sizeof(uint32_t));
    }
    void save_kv(uint32_t, uint32_t, void*) override {}
    void load_kv(uint32_t, uint32_t, const void*) override {}
  };
  Scripted engine, other;   // the first place a request takes is `engine`'s
  std::unique_ptr<EngineSlots> slots;
  struct : mqb::mnemosyne::HostAlloc {
    void* alloc(size_t n) override { return std::malloc(n); }
    void free(void* p, size_t) override { std::free(p); }
  } alloc;
  std::unique_ptr<::server::Server> server;
};

const std::string kArgs = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
const json kHi = json::array({{{"role", "user"}, {"content", "hi there"}}});

std::vector<uint32_t> cat(std::vector<uint32_t> a, const std::vector<uint32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

json chat_body(json choice, bool think = true) {
  json body = {{"messages", kHi}, {"tools", kTools}, {"tool_choice", choice}, {"max_tokens", 200},
               {"return_token_ids", true}};
  if (!think) body["chat_template_kwargs"] = {{"enable_thinking", false}};
  return body;
}

void check_call(const json& reply, const std::string& name) {
  const json& c = reply.at("choices")[0];
  CHECK_EQ(c.at("finish_reason"), json("tool_calls"));
  const json& calls = c.at("message").at("tool_calls");
  CHECK_EQ(calls.size(), size_t(1));
  CHECK_EQ(calls[0].at("function").at("name"), json(name));
  CHECK_EQ(json::parse(calls[0].at("function").at("arguments").get<std::string>()), (json{{"city", "Paris"}}));
}

// The call's ids go in right after the id that closed the reasoning; the model's arguments follow. With drafts the round's
// ids past the close go back first.
void forced(uint32_t places, uint32_t mtp) {
  Fixture<ExactTok> f(places, mtp);
  const std::vector<uint32_t> thinking = f.tok.raw("Plan it.\n</think>", 1), filler = f.tok.raw("ignored", 1),
                              args = f.tok.raw(kArgs, 1);
  const std::vector<uint32_t> call = f.tok.encode("\n\n<tool_call>\n<function=get_weather>\n");
  f.engine.script = cat(thinking, filler);
  f.engine.after_ingest = cat(args, {248046});
  json reply = f.post("/v1/chat/completions", chat_body({{"type", "function"}, {"function", {{"name", "get_weather"}}}}));
  CHECK_EQ(f.engine.ingested.size(), size_t(1));
  CHECK(f.engine.ingested[0] == call);
  CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == cat(cat(thinking, call), args));
  check_call(reply, "get_weather");
  CHECK_EQ(reply.at("choices")[0].at("message").at("reasoning_content"), json("Plan it."));

  // thinking off: the call before the first id
  Fixture<ExactTok> off(places, mtp);
  off.engine.script = off.tok.raw("ignored", 1);
  const std::vector<uint32_t> named_args = off.tok.raw("<function=get_time>\n" + kArgs, 1),
                              opener = off.tok.encode("<tool_call>\n");
  off.engine.after_ingest = cat(named_args, {248046});
  reply = off.post("/v1/chat/completions", chat_body("required", false));
  CHECK_EQ(off.engine.ingested.size(), size_t(1));
  CHECK(off.engine.ingested[0] == opener);
  CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == cat(opener, named_args));
  check_call(reply, "get_time");
  std::printf("%u places%s: the named call written right after </think>, the reply's call is get_weather; "
              "thinking off: required's opener first\n", places, mtp ? " (with drafts)" : "");
}

// The Messages API on the same path: tool choice tool -> a tool_use block of that name.
void messages() {
  Fixture<ExactTok> f;
  f.engine.script = cat(f.tok.raw("Plan it.\n</think>", 1), f.tok.raw("ignored", 1));
  f.engine.after_ingest = cat(f.tok.raw(kArgs, 1), {248046});
  const json reply = f.post("/v1/messages", {{"max_tokens", 200},
                                             {"messages", kHi},
                                             {"tools", json::array({{{"name", "get_weather"},
                                                                     {"input_schema", {{"type", "object"}}}}})},
                                             {"tool_choice", {{"type", "tool"}, {"name", "get_weather"}}}});
  CHECK_EQ(reply.at("stop_reason"), json("tool_use"));
  const json& blocks = reply.at("content");
  CHECK_EQ(blocks.back().at("type"), json("tool_use"));
  CHECK_EQ(blocks.back().at("name"), json("get_weather"));
  CHECK_EQ(blocks.back().at("input"), (json{{"city", "Paris"}}));
  CHECK_EQ(blocks.front().at("type"), json("thinking"));
  std::printf("messages: tool_choice tool -> a get_weather tool_use after the thinking block\n");
}

// The model ending inside its thinking on a complete call.
void open_thinking(uint32_t mtp) {
  const std::string call = "<tool_call>\n<function=get_weather>\n" + kArgs;
  for (const char* choice : {"auto", "none"}) {
    Fixture<ExactTok> f(2, mtp);
    f.engine.script = f.tok.raw("Plan it.\n" + call, 1);
    const json reply = f.post("/v1/chat/completions", chat_body(choice));
    const json& c = reply.at("choices")[0];
    if (choice == std::string("auto")) {
      check_call(reply, "get_weather");
      CHECK_EQ(c.at("message").at("reasoning_content"), json("Plan it."));
    } else {
      CHECK_EQ(c.at("finish_reason"), json("stop"));
      CHECK(!c.at("message").contains("tool_calls"));
      CHECK_EQ(c.at("message").at("reasoning_content"), json("Plan it.\n" + call));
    }
  }
  std::printf("a call the open thinking ends in%s is a call with auto, reasoning with none\n", mtp ? " (with drafts)" : "");
}

// none: the call opener (one id) is never drawn. At each of several positions, some inside a run of drafts and some its
// first, the row's second best id stands in its place and the answer goes on behind it; with auto it stays.
void banned_in_the_answer(uint32_t places, uint32_t mtp) {
  for (size_t at = 0; at < 9; ++at) {
    Fixture<MockTok> f(places, mtp);
    std::vector<uint32_t> script = f.tok.encode("Plan it. </think> a b c d e f g h i j");
    script[at] = f.tok.id_of("<tool_call>");
    std::vector<uint32_t> want = script;
    want[at] = f.engine.masked_alt = f.tok.id_of("instead");
    f.engine.script = f.other.script = script;   // the second request may take the other place
    const json reply = f.post("/v1/chat/completions", chat_body("none"));
    CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == want);
    CHECK(!reply.at("choices")[0].at("message").contains("tool_calls"));
    if (mtp) CHECK(f.engine.drafts > 1);
    const json own = f.post("/v1/chat/completions", chat_body("auto"));
    CHECK(own.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == script);
  }
  std::printf("none (%u places%s): <tool_call> at 9 positions gives way to the row's second best id\n", places,
              mtp ? ", with drafts" : "");
}

// The same prompt twice, its first id banned: the second answer starts from the prompt's stored head, which is drawn
// under the ban too.
void banned_first_id_again(uint32_t mtp) {
  Fixture<MockTok> f(1, mtp, /*cache=*/true);
  std::vector<uint32_t> want = f.tok.encode("<tool_call> a b c d e f g");
  f.engine.script = want;
  want[0] = f.engine.masked_alt = f.tok.id_of("instead");
  for (const bool again : {false, true}) {
    const json reply = f.post("/v1/chat/completions", chat_body("none"));
    CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == want);
    CHECK_EQ(reply.at("usage").at("prompt_tokens_details").at("cached_tokens").get<size_t>(),
             again ? reply.at("prompt_token_ids").size() : 0);
  }
  std::printf("banned first id%s: behind the prompt pass and from the prompt's stored head\n", mtp ? " (with drafts)" : "");
}

}  // namespace

int main() {
  qwen();
  qwen4();
  inkling();
  banned_never_drawn();
  parsing();
  messages();
  for (const uint32_t mtp : {0u, 3u}) {
    for (const uint32_t places : {1u, 2u}) {
      forced(places, mtp);
      banned_in_the_answer(places, mtp);
    }
    open_thinking(mtp);
    banned_first_id_again(mtp);
  }
  std::printf("tool_choice_test: OK\n");
  return 0;
}
