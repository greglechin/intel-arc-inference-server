// Host only: --resid-dump's request field through the server (server::Options::resid_dump), over the mock engine. A
// /v1/completions request with a "resid_dump" object reaches the hook with the object as sent, the hook's `run`
// serves it as it would be served otherwise (its prompt prefilled, its ids returned), and the reply carries what the
// hook returns; a server without the hook, a chat request and a streamed one are refused before the engine.
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;

server::Options options() {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  return o;
}

httplib::Result post(server::Server& s, const char* route, const json& body) {
  httplib::Client client("127.0.0.1", s.bound_port());
  return client.Post(route, body.dump(), "application/json");
}

const json kField = {{"name", "stuck-seed26"}, {"from", 2}, {"labels", {{"stuck", true}}}};

void case_without_the_flag() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  server::Server s({tok, tmpl, engine}, options());
  CHECK(s.start());
  const auto r = post(s, "/v1/completions", {{"prompt", "alpha beta"}, {"max_tokens", 1}, {"resid_dump", kField}});
  CHECK(r && r->status == 400);
  CHECK(r->body.find("--resid-dump") != std::string::npos);
  CHECK(engine.last_prompt.empty());   // refused before the engine
  s.stop();
}

void case_dumped() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = {tok.id_of("gamma")};
  server::Options o = options();
  json seen;
  std::vector<uint32_t> ran;
  o.resid_dump = [&](const nlohmann::ordered_json& field, const std::function<std::vector<uint32_t>()>& run) {
    seen = json(field);
    CHECK(engine.last_prompt.empty());   // armed before the prompt pass
    ran = run();
    return json{{"positions", 1}};
  };
  server::Server s({tok, tmpl, engine}, o);
  CHECK(s.start());
  const auto r =
      post(s, "/v1/completions", {{"prompt", "alpha beta delta"}, {"max_tokens", 1}, {"resid_dump", kField}});
  CHECK(r && r->status == 200);
  CHECK(seen == kField);
  const std::vector<uint32_t> prompt = {tok.id_of("alpha"), tok.id_of("beta"), tok.id_of("delta")};
  CHECK(ran == prompt && engine.last_prompt == prompt);
  const json reply = json::parse(r->body);
  CHECK_EQ(reply.at("resid_dump").at("positions").get<int>(), 1);
  CHECK_EQ(reply.at("usage").at("prompt_tokens").get<size_t>(), prompt.size());

  // a request without the field never calls the hook, and its reply has no resid_dump
  seen = nullptr;
  const auto plain = post(s, "/v1/completions", {{"prompt", "alpha"}, {"max_tokens", 1}});
  CHECK(plain && plain->status == 200 && seen.is_null());
  CHECK(!json::parse(plain->body).contains("resid_dump"));

  // only on /v1/completions, not streamed
  const auto chat = post(s, "/v1/chat/completions",
                         {{"messages", {{{"role", "user"}, {"content", "alpha"}}}}, {"resid_dump", kField}});
  CHECK(chat && chat->status == 400 && chat->body.find("/v1/completions") != std::string::npos);
  const auto streamed =
      post(s, "/v1/completions", {{"prompt", "alpha"}, {"stream", true}, {"resid_dump", kField}});
  CHECK(streamed && streamed->status == 400 && seen.is_null());
  s.stop();
}

}  // namespace

int main() {
  case_without_the_flag();
  case_dumped();
  std::puts("resid_dump_server_test: ok");
  return 0;
}
