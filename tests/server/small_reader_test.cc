// A model that does not write, served (tests/model/small_family/small_reader.h): its own route through the one server, the
// scheduler, Berghain's prompt calls and XMXCaesar, on one card and two of the driver that is not there. Every answer is
// the one its rows give alone (small::SmallReading), whatever was read beside it:
//   - no list, no page and no state on the cards; three requests' runs share one call
//   - one request, an array of them, several runs of one, rows of the state handed back, a file's rows ahead of the state
//   - many requests at once from as many clients
//   - what the model refuses is a 400 with its words (in an array with the request's number), a body past the route's limit
//     a 413, a file without room a 503; the chat routes are not there and say which are
//   - the queue's limit counts a request once, whatever its runs; /health, /ready, the keys and the metrics are the server's
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "model/small_family/small_reader.h"
#include "model/small_family/small_settings.h"
#include "mqb/media_tower/media.h"
#include "mqb/media_tower/units.h"
#include "mqb/scheduler/mqb_scheduler.h"
#include "mqb/serve/mqb_served.h"
#include "server/api_key.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::ordered_json;

// The files' flow, made up: a file's bytes are its rows.
struct Files final : mqb::media_tower::Encoder {
  mqb::media_tower::Info image{.name = "made-up tower", .width = small::kReaderWidth, .identity = {}};
  const mqb::media_tower::Info* info(mqb::media_tower::Kind kind) const override { return kind == mqb::media_tower::Kind::Image ? &image : nullptr; }
  mqb::media_tower::Probed probe(const mqb::media_tower::File& file) override {
    const std::string text(file.bytes.begin(), file.bytes.end());
    if (text == "refuse") throw std::invalid_argument("it is no picture");
    if (text == "no room") throw std::bad_alloc();
    return {.grid = {.w = uint32_t(file.bytes.size())}};
  }
  mqb::media_tower::Rows encode(const mqb::media_tower::File& file, const mqb::media_tower::Probed& probed, const std::function<bool()>&) override {
    auto rows = std::make_shared<std::vector<uint16_t>>();
    for (const uint8_t b : file.bytes) rows->insert(rows->end(), small::kReaderWidth, b);
    return {.grid = probed.grid, .bf16 = std::move(rows), .tower_s = 0.001};
  }
};

struct Copy {
  small::SmallReader family;
  std::unique_ptr<mqb::serve::MqbServed> served;
  Copy(std::span<l0::Context* const> cards, uint32_t requests) {
    served = std::make_unique<mqb::serve::MqbServed>(cards, family, small::kSettings.value,
                                              model::CheckpointFacts{.hidden = small::kReaderWidth},
                                              model::CopyAsk{.max_len = small::kReaderRows, .requests = requests, .chunk_rows = small::kReaderRows, .media = true});
    served->copy().conductor().set_bounds_ms(2000);
    served->warm();
  }
};

// The answer the model gives a request, from its rows alone.
json want(const json& ask) {
  const std::string file = ask.value("file", std::string());
  std::vector<uint32_t> state(file.size(), small::kReaderPad), values;
  for (const char c : file) values.push_back(small::file_in(uint8_t(c)));
  for (const auto& id : ask.at("state")) state.push_back(id.get<uint32_t>());
  json answers = json::array(), prefix = json::array();
  const uint32_t a_run = ask.value("a_run", 2u);
  for (size_t q = 0; q < ask.at("questions").size(); ++q) {   // a question sees the state and itself, whatever its run holds
    std::vector<uint32_t> ids = state;
    std::vector<int32_t> sets(state.size(), -1);
    for (const auto& id : ask.at("questions")[q]) ids.push_back(id.get<uint32_t>()), sets.push_back(0);
    const small::SmallReading read(ids, sets, values);
    const uint32_t last = uint32_t(ids.size()) - 1;
    uint32_t best = 0;
    for (uint32_t k = 1; k < small::kAsked.size(); ++k)
      if (read.logit(last, small::kAsked[k]) > read.logit(last, small::kAsked[best])) best = k;
    answers.push_back({{"id", small::kAsked[best]}, {"hidden", read.hidden(last, 0)}});
    if (ask.value("prefix", false) && q % a_run == 0)
      for (uint32_t row = 0; row < state.size(); ++row)
        for (uint32_t k = 0; k < small::kReaderWidth; ++k) prefix.push_back(read.hidden(row, k));
  }
  json out{{"model", "small"}, {"answers", std::move(answers)}};
  if (!prefix.empty()) out["prefix"] = std::move(prefix);
  return out;
}

json ask_of(uint32_t seed, uint32_t state, uint32_t questions) {
  json ids = json::array(), asked = json::array();
  for (uint32_t i = 0; i < state; ++i) ids.push_back((seed * 13 + i * 7 + 1) % 60);
  for (uint32_t q = 0; q < questions; ++q) {
    json one = json::array();
    for (uint32_t i = 0; i <= (seed + q) % 4; ++i) one.push_back((seed * 5 + q * 11 + i * 3) % 60);
    asked.push_back(std::move(one));
  }
  return {{"state", std::move(ids)}, {"questions", std::move(asked)}};
}

// ---- the scheduler alone, ticked here ---------------------------------------------------------------------------------

struct Read {
  mqb::prefill::RunRead rows;
  mqb::scheduler::Finish fin;
  uint32_t reads = 0, done = 0;
};

mqb::scheduler::SchedRequest run_of(const std::vector<uint32_t>& ids, const std::vector<int32_t>& sets, std::shared_ptr<Read> into) {
  mqb::scheduler::SchedRequest r;
  r.prompt = ids;
  const uint32_t last = uint32_t(ids.size()) - 1;
  r.reads = mqb::scheduler::SchedRequest::Reads{.sets = sets, .hidden = {last}, .head = {last}, .head_ids = {{}}, .prefix = 1};
  r.on_read = [into](mqb::prefill::RunRead&& rows) { into->rows = std::move(rows), ++into->reads; };
  r.on_done = [into](const mqb::scheduler::Finish& fin) { into->fin = fin, ++into->done; };
  return r;
}

void scheduled(std::span<l0::Context* const> cards) {
  Copy copy(cards, 3);
  CHECK(copy.served->copy().share(0).lists().empty());
  CHECK_EQ(copy.served->pages().ceiling, 0u);
  mqb::serve::ServedCopy* const one = copy.served.get();
  mqb::serve::Places places(std::span(&one, 1));
  mqb::scheduler::MQBScheduler sched(places, {.queue_depth = 1, .kv_usage = true, .pool_status = true});

  std::vector<std::vector<uint32_t>> ids;
  std::vector<std::vector<int32_t>> sets;
  std::vector<std::shared_ptr<Read>> got;
  const auto submit = [&](uint32_t n, bool further) {
    const uint32_t seed = uint32_t(ids.size());
    ids.emplace_back(), sets.emplace_back();
    for (uint32_t i = 0; i < n; ++i) ids.back().push_back((seed * 17 + i * 5) % 60), sets.back().push_back(i < n / 2 ? -1 : 3);
    got.push_back(std::make_shared<Read>());
    mqb::scheduler::SchedRequest r = run_of(ids.back(), sets.back(), got.back());
    r.further = further;
    return sched.submit(std::move(r)) != nullptr;
  };
  const auto right = [&](size_t k) {
    const small::SmallReading alone(ids[k], sets[k]);
    const uint32_t last = uint32_t(ids[k].size()) - 1;
    CHECK(got[k]->reads == 1 && got[k]->done == 1);
    CHECK_EQ(int(got[k]->fin.reason), int(mqb::scheduler::Finish::Stop));
    CHECK_EQ(got[k]->fin.prompt_tokens, uint32_t(ids[k].size()));
    CHECK(got[k]->fin.completion_tokens == 0 && got[k]->fin.cached_tokens == 0);
    CHECK_EQ(got[k]->rows.logits.size(), size_t(small::kReaderVocab));   // the head is split over the cards: every id's
    for (uint32_t id = 0; id < small::kReaderVocab; ++id) CHECK_EQ(got[k]->rows.logits[id], alone.logit(last, id));
    for (uint32_t w = 0; w < small::kReaderWidth; ++w) {
      CHECK_EQ(got[k]->rows.hidden.at(w), alone.hidden(last, w));
      CHECK_EQ(got[k]->rows.prefix.at(w), alone.hidden(0, w));
    }
  };

  // three places: three runs in one call of one walk, in one chunk where the cards have one in flight
  CHECK(submit(9, false) && submit(6, false) && submit(12, false));
  CHECK(sched.tick());
  const mqb::prefill::Plan& plan = copy.served->copy().prompt().last_plan();
  CHECK_EQ(plan.walks.size(), size_t(1));
  CHECK_EQ(plan.parts.size(), size_t(3));
  if (cards.size() == 1) CHECK_EQ(plan.chunks.size(), size_t(1));
  while (sched.tick()) {
  }
  for (size_t k = 0; k < 3; ++k) right(k);
  CHECK(sched.active() == 0 && sched.waiting() == 0 && sched.kv_usage() == 0.0);

  // the places and one that waits; further runs of a request the queue holds are no more requests
  CHECK(submit(5, false) && submit(5, false) && submit(5, false) && submit(5, false));
  CHECK(sched.full() && !submit(5, false));
  got.pop_back(), ids.pop_back(), sets.pop_back();
  CHECK(submit(8, true) && submit(7, true));
  while (sched.active() + sched.waiting() != 0) (void)sched.tick();
  for (size_t k = 3; k < got.size(); ++k) right(k);
  CHECK(!sched.full());

  // a run as long as a request may be; one more is refused, as an id the model has no row for
  CHECK(submit(small::kReaderRows, false));
  while (sched.active() + sched.waiting() != 0) (void)sched.tick();
  right(got.size() - 1);
  for (const std::vector<uint32_t>& bad : {std::vector<uint32_t>(small::kReaderRows + 1, 1u), std::vector<uint32_t>{1, 64}}) {
    bool refused = false;
    try {
      (void)sched.submit(run_of(bad, {}, std::make_shared<Read>()));
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }
}

// ---- over HTTP ------------------------------------------------------------------------------------------------------

struct Served {
  Copy copy;
  MockTok tok;
  MockTemplate tmpl;
  std::unique_ptr<model::Routes> routes;
  mqb::serve::ServedCopy* one;
  mqb::serve::Places places;
  std::unique_ptr<::server::Server> server;
  Served(std::span<l0::Context* const> cards, const std::string& key = "")
      : copy(cards, small::kReaderRequests), routes(copy.family.routes({}, {})), one(copy.served.get()),
        places(std::span(&one, 1)) {
    ::server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "small";
    o.queue_depth = 64;
    o.routes = routes.get();
    o.route_width = small::kReaderWidth;
    o.media = std::make_shared<Files>();
    o.route_files_most = 32;
    o.metrics = true;
    if (!key.empty()) o.api_keys = ::server::ApiKeys::single(key);
    server = std::make_unique<::server::Server>(::server::Deps{tok, tmpl}, o, places);
    CHECK(server->start());
  }
  ~Served() { server->stop(); }
  httplib::Client client() const { return httplib::Client("127.0.0.1", server->bound_port()); }
};

std::pair<int, json> post(httplib::Client client, const std::string& path, const std::string& body) {
  const auto r = client.Post(path, body, "application/json");
  CHECK(r);
  return {r->status, json::parse(r->body, nullptr, false)};
}

void answered(const Served& s, const json& ask) {
  const auto [status, body] = post(s.client(), "/v1/small", ask.dump());
  if (status != 200 || body != want(ask))
    std::fprintf(stderr, "%d %s\nwanted %s\n", status, body.dump().c_str(), want(ask).dump().c_str());
  CHECK_EQ(status, 200);
  CHECK(body == want(ask));
}

void refused(const Served& s, const std::string& body, int status, const std::string& why) {
  const auto [got, j] = post(s.client(), "/v1/small", body);
  const std::string said = j.is_object() ? j.at("error").at("message").get<std::string>() : "";
  if (got != status || !said.contains(why)) std::fprintf(stderr, "%d '%s', wanted %d '%s'\n", got, said.c_str(), status, why.c_str());
  CHECK_EQ(got, status);
  CHECK(said.contains(why));
}

void served(std::span<l0::Context* const> cards) {
  const Served s(cards);
  answered(s, ask_of(1, 9, 1));
  json many_runs = ask_of(2, 12, 7);   // four runs of one request
  answered(s, many_runs);
  many_runs["a_run"] = 3;
  many_runs["prefix"] = true;
  answered(s, many_runs);
  json file = ask_of(3, 5, 3);
  file["file"] = "a file";
  answered(s, file);

  const json all = json::array({ask_of(4, 6, 2), many_runs, file});
  const auto [status, body] = post(s.client(), "/v1/small", all.dump());
  CHECK_EQ(status, 200);
  CHECK(body == json::array({want(all[0]), want(all[1]), want(all[2])}));
  CHECK(post(s.client(), "/v1/small", "[]").second == json::array());

  std::vector<std::thread> clients;
  for (uint32_t c = 0; c < 24; ++c)
    clients.emplace_back([&s, c] {
      for (uint32_t k = 0; k < 4; ++k) answered(s, ask_of(10 + 4 * c + k, 3 + (c * 7 + k) % 20, 1 + (c + k) % 8));
    });
  for (std::thread& t : clients) t.join();

  refused(s, "{", 400, "the body is no JSON object");
  refused(s, "[{]", 400, "the body is no JSON request");
  refused(s, R"({"state": [1]})", 400, "\"questions\" is a list of questions");
  refused(s, json::array({ask_of(1, 4, 1), {{"state", {64}}, {"questions", {{1}}}}}).dump(), 400,
          "request 1: \"state\" holds what is no id");
  refused(s, ask_of(1, 60, 2).dump(), 400, "max_model_len is 64");
  refused(s, R"({"state": [1], "questions": [[1]], "file": "refuse"})", 400, "file 1 of 1: it is no picture");
  refused(s, R"({"state": [1], "questions": [[1]], "file": "no room"})", 503, "retry later");
  file["file"] = std::string(33, 'f');   // Options::route_files_most: 32
  refused(s, file.dump(), 503, "server busy: the requests being answered hold");
  file["file"] = "a file";
  answered(s, file);   // what a refused request held is given back
  refused(s, std::string(5000, ' '), 413, "/v1/small takes 4096 at most");
  const auto [none, why] = post(s.client(), "/v1/chat/completions", "{}");
  CHECK_EQ(none, 404);
  CHECK(why.at("error").at("message").get<std::string>().contains("/v1/small"));

  httplib::Client client = s.client();
  CHECK_EQ(client.Get("/health")->status, 200);
  CHECK_EQ(client.Get("/ready")->status, 200);
  CHECK(client.Get("/v1/models")->body.contains("\"small\""));
  const std::string metrics = client.Get("/metrics")->body;
  const auto has = [&](const std::string& line) {
    if (!metrics.contains(line)) std::fprintf(stderr, "no '%s' in\n%s\n", line.c_str(), metrics.c_str());
    CHECK(metrics.contains(line));
  };
  const std::string at = R"(model_name="small",engine="0",route="small",status=)";
  has("b70:small_reader_requests_total{" + at + "\"200\"} 103");   // 5 alone, two arrays and 24 x 4
  has("b70:small_reader_requests_total{" + at + "\"400\"} 6");
  has("b70:small_reader_requests_total{" + at + "\"413\"} 1");
  has("b70:small_reader_requests_total{" + at + "\"503\"} 2");
  has("b70:small_questions_total{");
  has(R"(vllm:request_success_total{model_name="small",engine="0",finished_reason="stop"} 103)");
}

void keyed(std::span<l0::Context* const> cards) {
  const Served s(cards, "a key");
  httplib::Client client = s.client();
  const json ask = ask_of(5, 8, 2);
  CHECK_EQ(client.Post("/v1/small", ask.dump(), "application/json")->status, 401);
  const auto r = client.Post("/v1/small", {{"Authorization", "Bearer a key"}}, ask.dump(), "application/json");
  CHECK(r && r->status == 200 && json::parse(r->body) == want(ask));
  CHECK_EQ(client.Get("/health")->status, 200);
}

}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::whole(true);
  l0::Context first(0u), second(first, 1u);
  const std::array<l0::Context*, 2> cards{&first, &second};
  for (const size_t n : {size_t(1), size_t(2)}) {
    scheduled(std::span(cards).first(n));
    served(std::span(cards).first(n));
  }
  keyed(std::span(cards).first(1));
  std::printf("small_reader_test ok\n");
  return 0;
}
