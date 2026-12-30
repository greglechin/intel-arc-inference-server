// host only: Mistral's chat format (model/mistral5/chat.h) - the prompt's ids against
// mistral-common's (tools/oracle/nemochonk_chat_fixture.py), and the output read back:
//   1. every case through POST /tokenize on the cut-down tekken.json: each effort, tools, tool results reordered, past
//      reasoning, joined messages, response_format's schema, control names in text, images as one pad; what the encoder
//      refuses is a 400;
//   2. two chats with one system prompt and tool list, at different efforts too: SystemEnd ends at the settings, the
//      ids below it the same; 0 without either;
//   3. the output parser, whole and id by id: reasoning, text, several calls, a call id, calls in open reasoning, a
//      call that is not JSON, one the length cut, markers spelled out in text;
//   4. the server over a scripted engine: reasoning and calls streamed and not, tool_choice none / required / a named
//      tool, thinking off, a strict tool;
//   5. with the calibration data (<dir>/prompts.jsonl, answers.jsonl) and the release's tekken.json: the ids of its
//      1,228 prompts, and every answer the model ended parsed into the calls its ids hold.
//   mistral_chat_test <tests/tokenizer> <the release's tekken.json> <calibration dir>     (5 left out: exit 77)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/tok_adapter.h"
#include "model/mistral5/chat.h"
#include "model/mistral5/chat_mistral.h"
#include "model/mistral5/chat_output.h"
#include "model/registry.h"
#include "mqb/chat/json_exact.h"
#include "mqb/media_tower/units.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kEos = 2, kImg = 10;

ojson read_json(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  CHECK(file.good());
  std::stringstream s;
  s << file.rdbuf();
  return ojson::parse(s.str());
}

// every image 6 tokens
struct FakeVision : mqb::media_tower::Encoder {
  static constexpr uint32_t kTokens = 6;
  const mqb::media_tower::Info* info(mqb::media_tower::Kind kind) const override {
    static const mqb::media_tower::Info image = [] {
      mqb::media_tower::Info i;
      i.width = 8;
      i.layout.pad = kImg;
      return i;
    }();
    return kind == mqb::media_tower::Kind::Image ? &image : nullptr;
  }
  mqb::media_tower::Probed probe(const mqb::media_tower::File&) override {
    mqb::media_tower::Probed p;
    p.grid = {1, 1, kTokens};
    return p;
  }
  mqb::media_tower::Rows encode(const mqb::media_tower::File&, const mqb::media_tower::Probed&,
                                const std::function<bool()>&) override {
    throw std::logic_error("no request here runs the tower");
  }
};

struct NoTemplate : mqb::chat::TemplateIface {
  std::string render(const ojson&, const ojson&, bool) override { throw std::logic_error("the format has no template"); }
};

struct RoomyEngine : MockEngine {
  uint32_t max_len() override { return 16384; }
};

struct Fixture {
  explicit Fixture(const std::string& tokenizer) : tok(tokenizer), server({tok, tmpl}, options(), slots) {
    CHECK(server.start());
  }
  ~Fixture() { server.stop(); }
  static ::server::Options options() {
    ::server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "mistral";
    o.chat_format = &model::chat_format("mistral");
    o.eos_ids = {kEos};
    o.media = std::make_shared<FakeVision>();
    return o;
  }
  httplib::Client client() { return httplib::Client("127.0.0.1", server.bound_port()); }
  TokAdapter tok;
  NoTemplate tmpl;
  RoomyEngine engine;
  EngineSlots slots{engine};
  ::server::Server server;
};

int tokenize(Fixture& f, const ojson& body, Ids& ids, std::string& error) {
  const auto r = f.client().Post("/tokenize", body.dump(), "application/json");
  CHECK(r);
  const json answer = json::parse(r->body);
  if (r->status == 200) ids = answer.at("tokens").get<Ids>();
  else error = answer.at("error").at("message").get<std::string>();
  return r->status;
}

int failures = 0;

void compare(const std::string& name, const Ids& got, const Ids& want) {
  if (got == want) return;
  size_t at = 0;
  while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
  std::fprintf(stderr, "%s: %zu ids, the encoder's %zu, first difference at %zu\n", name.c_str(), got.size(),
               want.size(), at);
  ++failures;
}

void fold(mqb::chat::ParsedOutput& out, const std::vector<mqb::chat::Delta>& deltas) {
  for (const mqb::chat::Delta& d : deltas) {
    if (d.kind == mqb::chat::Delta::Reasoning) out.reasoning += d.text;
    else if (d.kind == mqb::chat::Delta::Content) out.content += d.text;
    else out.tool_calls.push_back(d.call);
  }
}

// `text`, its markers as codes already, in pieces of `piece` bytes (no code split).
mqb::chat::ParsedOutput parse(const std::string& text, const json& tools, size_t piece, bool eos) {
  model::mistral5::MistralOutputStream stream(tools);
  stream.set_parse_calls(!tools.empty());
  mqb::chat::ParsedOutput out;
  for (size_t at = 0; at < text.size();) {
    size_t n = std::min(piece, text.size() - at);
    if (text[at + n - 1] == model::mistral5::mistral_mark::kLead) ++n;
    fold(out, stream.push(text.substr(at, n)));
    at += n;
  }
  fold(out, stream.finish(eos));
  return out;
}

const json kTools = json::parse(R"([
  {"type":"function","function":{"name":"grep","strict":true,"parameters":{"type":"object","additionalProperties":false,
    "properties":{"pattern":{"type":"string"},"limit":{"type":"integer"}},"required":["pattern"]}}},
  {"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}
])");

std::string calls_text(const mqb::chat::ParsedOutput& p) {
  std::string out;
  for (const mqb::chat::ToolCall& c : p.tool_calls) out += c.name + mqb::chat::dump_exact(c.arguments) + ";";
  return out;
}

void parser_cases() {
  // reasoning | content | calls
  const auto check = [](const std::string& coded, const std::string& want, bool eos = true, const json& tools = kTools) {
    for (const size_t piece : {size_t(1), size_t(3), coded.size() + 1}) {
      const mqb::chat::ParsedOutput p = parse(coded, tools, piece, eos);
      const std::string got = p.reasoning + "|" + p.content + "|" + calls_text(p);
      if (got != want) std::fprintf(stderr, "in pieces of %zu: %s\n   want: %s\n", piece, got.c_str(), want.c_str());
      CHECK(got == want);
    }
  };
  const auto m = [](const char* text) { return mqb::chat::coded(model::mistral5::mistral_mark::kMarkers, text); };
  const std::string grep = R"([TOOL_CALLS]grep[ARGS]{"pattern": "a", "limit": 3})", now = "[TOOL_CALLS]now[ARGS]{}";
  const std::string grep_read = R"(grep{"pattern":"a","limit":3};)";
  check(m("[THINK] Hm.\n[/THINK]\nYes. "), " Hm.\n|\nYes. |");
  check(m("Yes."), "|Yes.|");
  check(m(("[THINK]x[/THINK]" + grep + now).c_str()), "x||" + grep_read + "now{};");
  check(m(("So:" + grep).c_str()), "|So:|" + grep_read);
  check(m("[TOOL_CALLS]now[CALL_ID]abc123def[ARGS]{}"), "||now{};");
  check(m("[TOOL_CALLS]now[ARGS]"), "||now{};");
  check(m("[TOOL_CALLS]grep[ARGS]{\"pattern\": \"a\nb\"}"), R"(||grep{"pattern":"a\nb"};)");
  check(m("[THINK]a[/THINK]b[/THINK]c"), "a|bc|");
  // calls in open reasoning: calls when the reply ends in them, reasoning otherwise
  check(m(("[THINK]x" + grep + now).c_str()), "x||" + grep_read + "now{};");
  check(m(("[THINK]x" + grep).c_str()), "x" + grep + "||", false);
  check(m(("[THINK]x" + grep + "[/THINK]y").c_str()), "x" + grep + "|y|");
  check(m("[THINK]x[TOOL_CALLS]other[ARGS]{}"), "x[TOOL_CALLS]other[ARGS]{}||");
  // no JSON object: content when the model ended it, nothing when the length did; a whole object is a call either way
  check(m("[TOOL_CALLS]grep[ARGS]{\"pattern\": \"a"), "|[TOOL_CALLS]grep[ARGS]{\"pattern\": \"a|");
  check(m("[TOOL_CALLS]grep[ARGS]{\"pattern\": \"a"), "||", false);
  check(m("[TOOL_CALLS]now[ARGS]"), "||", false);
  check(m(("[TOOL_CALLS]grep" + now).c_str()), "|[TOOL_CALLS]grep|now{};");
  check(m(grep.c_str()), "||" + grep_read, false);
  // markers spelled out are text; a request without tools reads no call
  check(m("[THINK]") + "say [/THINK]" + m("[/THINK]") + "[TOOL_CALLS]now[ARGS]{}", "say [/THINK]|[TOOL_CALLS]now[ARGS]{}|");
  check(m("[TOOL_CALLS]grep[ARGS]") + R"({"pattern":"[TOOL_CALLS]x[ARGS]"})", R"(||grep{"pattern":"[TOOL_CALLS]x[ARGS]"};)");
  check(m("x[TOOL_CALLS]now[ARGS]{}"), "|x[TOOL_CALLS]now[ARGS]{}|", true, json::array());
}

// The server's reading of a reply the engine writes.
void server_cases(Fixture& f) {
  const auto post = [&](const std::string& script, json extra, bool stream = false) {
    f.engine.script = f.tok.encode(script);
    f.engine.script.push_back(kEos);
    f.engine.ingested.clear();
    json body = {{"messages", {{{"role", "user"}, {"content", "Find a."}}}}, {"tools", kTools}, {"max_tokens", 200},
                 {"temperature", 0}, {"stream", stream}};
    body.update(extra);
    const auto r = f.client().Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(r);
    if (r->status != 200) std::fprintf(stderr, "%s\n", r->body.c_str());
    CHECK_EQ(r->status, 200);
    CHECK(r->body.find('\xFF') == std::string::npos);
    std::string reasoning, content, calls, finish;
    const auto add = [&](const json& m) {
      if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) reasoning += m.at("reasoning_content").get<std::string>();
      if (m.contains("content") && m.at("content").is_string()) content += m.at("content").get<std::string>();
      if (m.contains("tool_calls"))
        for (const json& c : m.at("tool_calls"))
          calls += c.at("function").at("name").get<std::string>() + c.at("function").at("arguments").get<std::string>() + ";";
    };
    if (!stream) {
      const json c = json::parse(r->body).at("choices").at(0);
      add(c.at("message"));
      finish = c.at("finish_reason");
    } else {
      for (size_t at = 0, end; (end = r->body.find("\n\n", at)) != std::string::npos; at = end + 2) {
        const std::string frame = r->body.substr(at + 6, end - at - 6);
        if (frame == "[DONE]") break;
        const json j = json::parse(frame);
        if (j.at("choices").empty()) continue;
        add(j.at("choices").at(0).at("delta"));
        if (const json& why = j.at("choices").at(0).at("finish_reason"); why.is_string()) finish = why;
      }
    }
    return reasoning + "|" + content + "|" + calls + "|" + finish;
  };
  const auto expect = [](const std::string& got, const std::string& want) {
    if (got != want) std::fprintf(stderr, "server: %s\n  want: %s\n", got.c_str(), want.c_str());
    CHECK(got == want);
  };
  const std::string reply = "[THINK]Look.[/THINK]Now:[TOOL_CALLS]grep[ARGS]{\"pattern\": \"a\"}[TOOL_CALLS]now[ARGS]{}";
  const std::string read = "Look.|Now:|grep{\"pattern\":\"a\"};now{};|tool_calls";
  for (const bool stream : {false, true}) expect(post(reply, json::object(), stream), read);
  // the text of a marker, written as ordinary ids
  f.engine.script.clear();
  expect(post("", json::object()), "|||stop");
  // none: the call marker is masked, the scripted engine goes on with `instead`
  f.engine.instead = f.tok.encode("No.");
  f.engine.instead.push_back(kEos);
  expect(post("[THINK]Look.[/THINK][TOOL_CALLS]now[ARGS]{}", {{"tool_choice", "none"}}), "Look.|No.||stop");
  f.engine.instead.clear();
  // required and named: the server writes the call after the reasoning, the model its rest
  expect(post("[THINK]Look.[/THINK]now[ARGS]{}", {{"tool_choice", "required"}}), "Look.||now{};|tool_calls");
  expect(post("[TOOL_CALLS]now[ARGS]{}", {{"tool_choice", "required"}}), "||now{};|tool_calls");
  const json named = {{"type", "function"}, {"function", {{"name", "grep"}}}};
  expect(post("[THINK]Look.[/THINK]{\"pattern\": \"b\"}", {{"tool_choice", named}}), "Look.||grep{\"pattern\":\"b\"};|tool_calls");
  // thinking off: the reasoning is closed as it opens
  expect(post("[THINK]Done.", {{"chat_template_kwargs", {{"enable_thinking", false}}}}), "|Done.||stop");
}

void system_end(Fixture& f) {
  const mqb::chat::SystemEnd end_of(*Fixture::options().chat_format, f.tok);
  std::string error;
  ojson body = ojson::parse(R"({"messages": [{"role": "system", "content": "Be terse. [MODEL_SETTINGS]"},
      {"role": "user", "content": "Name a prime."}]})");
  Ids a, b;
  for (const bool tools : {true, false}) {
    if (tools) body["tools"] = kTools;
    else body.erase("tools");
    body["reasoning_effort"] = "low";
    body["messages"][1]["content"] = "Name a prime.";
    CHECK_EQ(tokenize(f, body, a, error), 200);
    body["reasoning_effort"] = "max";
    body["messages"][1]["content"] = "Read the loader.";
    CHECK_EQ(tokenize(f, body, b, error), 200);
    const uint32_t end = end_of(a);
    CHECK(end != 0 && end == end_of(b) && std::equal(a.begin(), a.begin() + end, b.begin()));
    CHECK_EQ(a[end], 36u);
    CHECK_EQ(a[end - 1], tools ? 6u : 18u);
  }
  CHECK_EQ(tokenize(f, ojson::parse(R"({"messages": [{"role": "user", "content": "Hi"}]})"), a, error), 200);
  CHECK_EQ(end_of(a), 0u);
}

// The calibration prompts were encoded with mistral-common's own default effort, high.
void calibration(const std::string& tokenizer, const std::string& dir) {
  TokAdapter tok(tokenizer);
  std::map<int, json> tools_of;
  std::string line;
  size_t n = 0, with_tools = 0, calls = 0, answers = 0;
  for (std::ifstream in(dir + "/prompts.jsonl"); std::getline(in, line); ++n) {
    ojson row = ojson::parse(line);
    ojson body = {{"messages", row.at("messages")}};
    if (row.at("tools").is_array()) body["tools"] = row.at("tools");
    const server::Request r = server::parse_request(body.dump(), true);
    const json effort = row.at("reasoning_effort").is_null() ? json("high") : json(row.at("reasoning_effort"));
    const auto pieces = model::mistral5::mistral_prompt(r.messages, r.tools, model::mistral5::mistral_controls(json(), effort));
    compare("prompt " + row.at("id").dump(), tok.encode_pieces(pieces, true), row.at("prompt_ids").get<Ids>());
    with_tools += body.contains("tools");
    tools_of[row.at("id").get<int>()] = body.contains("tools") ? json(body.at("tools")) : json::array();
  }
  const Ids open = tok.encode("[TOOL_CALLS]");
  for (std::ifstream in(dir + "/answers.jsonl"); std::getline(in, line);) {
    const json row = json::parse(line);
    const json& tools = tools_of.at(row.at("id").get<int>());
    if (row.at("finish_reason") != "stop" || tools.empty()) continue;
    const Ids ids = row.at("token_ids").get<Ids>();
    model::mistral5::MistralOutputStream stream(tools);
    mqb::chat::ParsedOutput p;
    const auto text = tok.streamer();
    for (const uint32_t id : ids) {
      if (id == kEos) break;
      const std::string piece = text->push(id);
      const bool marker = std::ranges::any_of(model::mistral5::mistral_mark::kMarkers, [&](const auto& m) { return id < 1000 && m.text == piece; });
      fold(p, stream.push(marker ? mqb::chat::coded(model::mistral5::mistral_mark::kMarkers, piece) : piece));
    }
    fold(p, stream.finish(true));
    const size_t want = size_t(std::ranges::count(ids, open[0]));
    if (p.tool_calls.size() != want) {
      std::fprintf(stderr, "answer %s: %zu calls, its ids hold %zu\n", row.at("id").dump().c_str(), p.tool_calls.size(), want);
      ++failures;
    }
    calls += want;
    ++answers;
  }
  std::printf("calibration: %zu prompts (%zu with tools), %zu ended answers, %zu calls\n", n, with_tools, answers, calls);
  CHECK(n == 1228 && calls > 300);
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 4);
  const std::string dir = argv[1];
  const ojson fixture = read_json(dir + "/mistral_chat_cases.json");
  parser_cases();
  size_t matched = 0, refused = 0;
  {
    Fixture f(dir + "/mistral5_tekken.json");
    for (const ojson& c : fixture.at("cases")) {
      const std::string name = c.at("name").get<std::string>();
      Ids ids;
      std::string error;
      const int status = tokenize(f, c.at("request"), ids, error);
      if (status != (c.contains("error") ? 400 : 200)) {
        std::fprintf(stderr, "%s: %d %s\n", name.c_str(), status, error.c_str());
        ++failures;
        continue;
      }
      if (c.contains("error")) {
        ++refused;
        continue;
      }
      Ids want;
      for (const uint32_t id : c.at("ids").get<Ids>()) want.insert(want.end(), id == kImg ? FakeVision::kTokens : 1, id);
      compare(name, ids, want);
      ++matched;
    }
    system_end(f);
    server_cases(f);
  }
  const std::string calib = argv[3];
  const bool data = std::filesystem::exists(argv[2]) && std::filesystem::exists(calib + "/prompts.jsonl");
  if (data) calibration(argv[2], calib);
  std::printf("mistral_chat_test: %zu prompts equal the encoder's, %zu refused as it refuses, %d failures\n", matched,
              refused, failures);
  if (failures != 0) return 1;
  if (!data) std::printf("SKIP: the calibration prompts or the release's tekken.json are not there\n");
  return data ? 0 : 77;
}
