// Host only: logit_bias through the server, over mock engines. A request that sends one reaches the engine as a
// sampled request whose row the host changes (a greedy one as top-k 1, since the device argmax knows nothing of the
// bias), carrying its seen ids; one that sends none, or only zeros, reaches it as it always did, greedy with nothing
// attached.
//
// RowEngine plays what the adapters do on a sampled step: a logits row where the scripted id leads, drawn through
// server::filter_probs with the id being consumed as the tail. A bias that bans the scripted id gives another one. The
// batched cases check what the scheduler hands each row.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/mock.h"
#include "server/server.h"
#include "server/spec_accept.h"

namespace {

using json = nlohmann::json;
using Bias = std::vector<std::pair<uint32_t, float>>;

server::Options options() {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  return o;
}

json body(const std::string& prompt, const json& fields = json::object()) {
  json b = {{"model", "mock-model"}, {"prompt", prompt}, {"max_tokens", 6}, {"temperature", 0},
            {"return_token_ids", true}};
  for (const auto& [key, value] : fields.items()) b[key] = value;
  return b;
}

json post(server::Server& s, const json& request, int want_status = 200) {
  httplib::Client client("127.0.0.1", s.bound_port());
  const auto r = client.Post("/v1/completions", request.dump(), "application/json");
  CHECK(r);
  if (r->status != want_status) std::fprintf(stderr, "status %d: %s\n", r->status, r->body.c_str());
  CHECK_EQ(r->status, want_status);
  return json::parse(r->body);
}

std::vector<uint32_t> out_ids(const json& reply) {
  return reply.at("choices").at(0).at("token_ids").get<std::vector<uint32_t>>();
}

// What a sampled step does with the rows: the scripted id leads at 10, `rival` (when set) sits at `rival_logit`, the
// rest at -1000 (ids the mock tokenizer cannot show are never drawn). A greedy request is the device's argmax - the
// scripted id.
struct RowEngine : MockEngine {
  explicit RowEngine(uint32_t vocab) : row(vocab, 0.0f) {}
  std::vector<float> row;
  uint32_t rival = 0;
  float rival_logit = 0.0f;
  std::mt19937_64 rng{7};
  std::vector<server::Sampling> samplings;   // every call's
  bool has = false;
  uint32_t pend = 0;

  void reset() override {
    MockEngine::reset();
    has = false;
  }
  uint32_t draw(const server::Sampling& s, std::span<const uint32_t> tail) {
    if (s.greedy) return target(at);
    std::fill(row.begin(), row.end(), -1000.0f);
    row[target(at)] = 10.0f;
    if (rival != 0) row[rival] = rival_logit;
    return server::draw(server::filter_probs(row.data(), uint32_t(row.size()), s, tail),
                        server::Noise{rng(), uint32_t(at)});
  }
  uint32_t step(const server::Sampling& s) override {
    samplings.push_back(s);
    if (!has) {   // the prompt's last row
      pend = draw(s, {});
      has = true;
    }
    const uint32_t id = pend;
    ++at;
    pend = draw(s, {&id, 1});
    return id;
  }
  std::optional<uint32_t> pending_id(const server::Sampling& s) override {
    if (!has) {
      samplings.push_back(s);
      pend = draw(s, {});
      has = true;
    }
    return pend;
  }
  void truncate_to(uint32_t p) override {
    MockEngine::truncate_to(p);
    has = false;
  }
};

void case_serial() {
  MockTok tok;
  MockTemplate tmpl;
  RowEngine engine(tok.vocab_used());
  const uint32_t a = tok.id_of("alpha"), b = tok.id_of("beta"), x = tok.id_of("xray");
  engine.script = {a, a, a, a, a, a};
  engine.rival = x;
  engine.rival_logit = 9.5f;
  server::Server s({tok, tmpl, engine}, options());
  CHECK(s.start());
  const std::string prompt = "xray beta";

  // no bias, null, empty, or only zeros: the device path, nothing attached
  const std::vector<uint32_t> scripted(6, a);
  for (const json& fields : {json::object(), json{{"logit_bias", nullptr}}, json{{"logit_bias", json::object()}},
                             json{{"logit_bias", {{"7", 0}}}}}) {
    engine.samplings.clear();
    CHECK(out_ids(post(s, body(prompt, fields))) == scripted);
    CHECK(!engine.samplings.empty());
    for (const server::Sampling& sampling : engine.samplings)
      CHECK(sampling.greedy && sampling.seen == nullptr && sampling.logit_bias.empty());
  }

  // a bias of -100 on the scripted id: another one, at temperature 0 (the rival), and the host route is the request's
  engine.samplings.clear();
  const std::vector<uint32_t> banned = out_ids(post(s, body(prompt, {{"logit_bias", {{std::to_string(a), -100}}}})));
  CHECK_EQ(banned.size(), size_t(6));
  CHECK_EQ(banned[0], x);
  for (uint32_t id : banned) CHECK(id != a);
  for (const server::Sampling& sampling : engine.samplings) {
    CHECK(!sampling.greedy && sampling.top_k == 1u && sampling.seen != nullptr);
    CHECK(sampling.logit_bias == (Bias{{a, -100.0f}}));
  }
  // a bias that does not matter (+1 on another id) leaves the scripted ids, on the same route
  CHECK(out_ids(post(s, body(prompt, {{"logit_bias", {{std::to_string(b), 1}}}}))) == scripted);
  // a sampled request: +100 on the rival makes it the only id left, whatever the draw
  const json sampled = {{"temperature", 1.0}, {"top_k", 0}, {"top_p", 1.0}, {"presence_penalty", 0},
                        {"logit_bias", {{std::to_string(x), 100}}}};
  CHECK((out_ids(post(s, body(prompt, sampled))) == std::vector<uint32_t>(6, x)));

  // the refusals: a malformed bias, and an id past the vocabulary (the server's own)
  std::string message = post(s, body(prompt, {{"logit_bias", {{"abc", 1}}}}), 400).at("error").at("message");
  CHECK_EQ(message, std::string("logit_bias keys must be token ids (non-negative integers); these are not: ['abc']"));
  message = post(s, body(prompt, {{"logit_bias", {{"248077", -100}, {"5", 1}, {"300000", 1}}}}), 400)
                .at("error")
                .at("message");
  CHECK_EQ(message, std::string("token_id(s) [248077, 300000] in logit_bias contain out-of-vocab token ids. "
                                "Vocabulary size: 248077"));
  CHECK(out_ids(post(s, body(prompt, {{"logit_bias", {{"248076", 1}}}}))) == scripted);   // the last id is in
  s.stop();
  std::printf("serial: a bias bans the leader at T 0 and sampled, refusals; none or zeros stays greedy\n");
}

// A request with a bias through the speculative loop: the iterations draw their ids through step(), and the bias is
// the request's whatever the iteration.
void case_speculative() {
  MockTok tok;
  MockTemplate tmpl;
  RowEngine engine(tok.vocab_used());
  const uint32_t a = tok.id_of("alpha"), x = tok.id_of("xray");
  engine.script = {a, a, a, a, a, a};
  engine.rival = x;
  engine.rival_logit = 9.5f;
  engine.mtp = 3;
  server::Server s({tok, tmpl, engine}, options());
  CHECK(s.start());
  const json bias = {{"logit_bias", {{std::to_string(a), -100}}}};
  const std::vector<uint32_t> banned = out_ids(post(s, body("xray beta", bias)));
  CHECK((banned == std::vector<uint32_t>(6, x)));
  CHECK(!engine.samplings.empty());
  for (const server::Sampling& sampling : engine.samplings) CHECK(!sampling.greedy && sampling.top_k == 1u);
  s.stop();
  std::printf("speculative (serial): the same request, the same ids, on the host route\n");
}

// Records what each row of a batched step carries: the sampling and the ids its `seen` held then.
struct RecordingBatch : MockBatchEngine {
  using MockBatchEngine::MockBatchEngine;
  struct Seen {
    server::Sampling sampling;
    size_t distinct = 0;
  };
  std::map<uint32_t, std::vector<Seen>> by_slot;
  void note(const server::Sampling& s, uint32_t slot) {
    by_slot[slot].push_back({s, s.seen ? s.seen->distinct().size() : 0});
  }
  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    for (const Row& r : rows) note(*r.sampling, r.slot);
    return MockBatchEngine::step_batch(rows);
  }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    for (const SpecRow& r : rows) note(*r.sampling, r.slot);
    return MockBatchEngine::step_spec(rows);
  }
};

void case_batched(uint32_t spec) {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine serial_view;
  RecordingBatch eng(2, 2048);
  eng.spec = spec;
  server::Server s({tok, tmpl, serial_view}, options(), &eng);
  CHECK(s.start());
  std::string prompt;   // 30 words: the mock's generated ids are words of its vocabulary
  for (int i = 0; i < 30; ++i) prompt += "w" + std::to_string(i) + " ";

  // a request with a bias: its sampling reaches every row as sampled top-k 1, the bias and the prompt's ids attached
  CHECK(!out_ids(post(s, body(prompt, {{"logit_bias", {{"1000", -100}}}, {"max_tokens", 8}}))).empty());
  size_t checked = 0;
  for (const auto& [slot, steps] : eng.by_slot) {
    (void)slot;
    for (const RecordingBatch::Seen& st : steps) {
      CHECK(!st.sampling.greedy && st.sampling.top_k == 1u && st.sampling.seen != nullptr);
      CHECK(st.sampling.logit_bias == (Bias{{1000, -100.0f}}));
      CHECK(st.distinct >= 30);   // `seen` holds the prompt's ids (its 30 words) beside the generated ones
      ++checked;
    }
  }
  CHECK(checked > 0);

  // a request with none stays greedy with nothing attached, beside the others
  eng.by_slot.clear();
  (void)post(s, body(prompt, {{"max_tokens", 4}, {"logit_bias", json::object()}}));
  CHECK(!eng.by_slot.empty());
  for (const auto& [slot, steps] : eng.by_slot) {
    (void)slot;
    for (const RecordingBatch::Seen& st : steps) CHECK(st.sampling.greedy && st.sampling.seen == nullptr);
  }
  s.stop();
  std::printf("batched%s: each row carries its request's bias; none stays greedy\n", spec ? " (speculative)" : "");
}

}  // namespace

int main() {
  case_serial();
  case_speculative();
  case_batched(0);
  case_batched(3);
  std::printf("logit_bias_server_test OK: 4 cases\n");
  return 0;
}
