// Host only: logit_bias, presence_penalty, frequency_penalty and min_p through the server, over mock engines. A
// request that sends one reaches the engine as a sampled request whose row the host transforms (a greedy one as top-k
// 1, since the device argmax knows nothing of it), carrying the ids it has generated; one that sends none, or only
// neutral values, reaches it as it always did, greedy with nothing attached.
//
// RowEngine plays what the adapters do on a sampled step: a logits row where the scripted id leads, drawn through
// server::filter_probs with the id being consumed as the tail. A bias that bans the scripted id gives another one, and
// a presence penalty counts the ids generated, never the prompt's. The batched cases check what the scheduler hands
// each row: the sampling, and the output ids counted before every step.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/mock.h"
#include "server/server.h"
#include "server/spec_accept.h"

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
  std::vector<size_t> distinct_seen;         // ... and the ids its `seen` held then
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
  void note(const server::Sampling& s) {
    samplings.push_back(s);
    distinct_seen.push_back(s.seen ? s.seen->distinct().size() : 0);
  }
  uint32_t step(const server::Sampling& s) override {
    note(s);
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
      note(s);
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

void case_bias_and_penalties() {
  MockTok tok;
  MockTemplate tmpl;
  RowEngine engine(tok.vocab_used());
  const uint32_t a = tok.id_of("alpha"), b = tok.id_of("beta"), x = tok.id_of("xray");
  engine.script = {a, a, a, a, a, a};
  engine.rival = x;
  engine.rival_logit = 9.5f;
  server::Server s({tok, tmpl, engine}, options());
  CHECK(s.start());
  const std::string prompt = "xray beta";   // `x` is in the prompt

  // no field, and only neutral ones: the device path, nothing attached
  const std::vector<uint32_t> scripted(6, a);
  for (const json& fields : {json::object(),
                             json{{"logit_bias", {{"7", 0}}}, {"presence_penalty", 0}, {"frequency_penalty", 0.0},
                                  {"min_p", 0}},
                             json{{"logit_bias", nullptr}, {"presence_penalty", nullptr}, {"min_p", 0.5}}}) {
    engine.samplings.clear();
    CHECK(out_ids(post(s, body(prompt, fields))) == scripted);
    CHECK(!engine.samplings.empty());
    for (const server::Sampling& sampling : engine.samplings)
      CHECK(sampling.greedy && sampling.seen == nullptr && sampling.logit_bias.empty());
  }

  // a bias of -100 on the scripted id: another one, at temperature 0 (the rival), and the host route is the request's
  engine.samplings.clear();
  engine.distinct_seen.clear();
  const std::vector<uint32_t> banned = out_ids(post(s, body(prompt, {{"logit_bias", {{std::to_string(a), -100}}}})));
  CHECK_EQ(banned.size(), size_t(6));
  CHECK_EQ(banned[0], x);
  for (uint32_t id : banned) CHECK(id != a);
  for (const server::Sampling& sampling : engine.samplings) {
    CHECK(!sampling.greedy && sampling.top_k == 1u && sampling.seen != nullptr);
    CHECK(sampling.logit_bias == (std::vector<std::pair<uint32_t, float>>{{a, -100.0f}}));
  }
  // a bias that does not matter (+1 on another id) leaves the scripted ids, on the same route
  CHECK(out_ids(post(s, body(prompt, {{"logit_bias", {{std::to_string(b), 1}}}}))) == scripted);

  // presence_penalty 2: alpha leads at 10 and xray (in the prompt only) sits at 9.5; once alpha has been generated it
  // is 8, so xray leads; once xray has too (7.5) alpha leads for good, the penalty being once per id. Counting the
  // prompt's xray would give alpha every time. (The ids vLLM's order of operations picks for these rows.)
  const std::vector<uint32_t> presence = out_ids(post(s, body(prompt, {{"presence_penalty", 2}})));
  CHECK((presence == std::vector<uint32_t>{a, x, a, a, a, a}));
  // frequency_penalty 0.4: alpha 10 - 0.4 n against xray 9.5 - 0.4 m: alpha twice (9.6), then xray (9.2 < 9.5), ...
  const std::vector<uint32_t> frequency = out_ids(post(s, body(prompt, {{"frequency_penalty", 0.4}})));
  CHECK((frequency == std::vector<uint32_t>{a, a, x, a, x, a}));

  // min_p never changes a greedy request: no host route, the scripted ids
  engine.samplings.clear();
  CHECK(out_ids(post(s, body(prompt, {{"min_p", 0.9}}))) == scripted);
  for (const server::Sampling& sampling : engine.samplings) CHECK(sampling.greedy);
  // a sampled one: min_p 0.9 keeps only ids within 0.9 of alpha's probability - xray at -0.5 is out - whatever the draw
  // (presence_penalty 0: a sampled request that names none takes the loop default, server::with_loop_default)
  const json sampled = {{"temperature", 1.0}, {"top_k", 0}, {"top_p", 1.0}, {"presence_penalty", 0}};
  json with_min_p = sampled;
  with_min_p["min_p"] = 0.9;
  for (int i = 0; i < 6; ++i) CHECK(out_ids(post(s, body(prompt, with_min_p))) == scripted);
  // and the same row without min_p does draw xray now and then
  size_t rivals = 0;
  for (int i = 0; i < 12; ++i)
    for (uint32_t id : out_ids(post(s, body(prompt, sampled)))) rivals += id == x;
  CHECK(rivals > 0);

  // the refusals: out of range, a malformed bias, and an id past the vocabulary (the server's own)
  std::string message = post(s, body(prompt, {{"presence_penalty", 3}}), 400).at("error").at("message");
  CHECK_EQ(message, std::string("presence_penalty must be a number in [-2, 2]"));
  message = post(s, body(prompt, {{"min_p", 1.5}}), 400).at("error").at("message");
  CHECK_EQ(message, std::string("min_p must be a number in [0, 1]"));
  message = post(s, body(prompt, {{"logit_bias", {{"abc", 1}}}}), 400).at("error").at("message");
  CHECK_EQ(message, std::string("logit_bias keys must be token ids (non-negative integers); these are not: ['abc']"));
  message = post(s, body(prompt, {{"logit_bias", {{"248077", -100}, {"5", 1}, {"300000", 1}}}}), 400)
                .at("error")
                .at("message");
  CHECK_EQ(message, std::string("token_id(s) [248077, 300000] in logit_bias contain out-of-vocab token ids. "
                                "Vocabulary size: 248077"));
  CHECK(out_ids(post(s, body(prompt, {{"logit_bias", {{"248076", 1}}}}))) == scripted);   // the last id is in
  s.stop();
  std::printf("serial: bias bans the leader at T 0, presence / frequency count output ids only, min_p, refusals; "
              "none or neutral stays greedy\n");
}

// A request with a bias through the speculative loop: the iterations draw their ids through step(), and the bias is
// the request's whatever the iteration (the penalties' history inside an iteration is the adapters', in
// spec_accept_test).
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

// Records what each row of a batched step carries: the sampling and, at that step, the ids the request has generated.
struct RecordingBatch : MockBatchEngine {
  using MockBatchEngine::MockBatchEngine;
  struct Seen {
    server::Sampling sampling;
    std::map<uint32_t, uint32_t> counts;
    size_t distinct = 0;
  };
  std::map<uint32_t, std::vector<Seen>> by_slot;
  void note(const server::Sampling& s, uint32_t slot) {
    Seen seen{s, {}, s.seen ? s.seen->distinct().size() : 0};
    if (s.seen) seen.counts.insert(s.seen->output_counts().begin(), s.seen->output_counts().end());
    by_slot[slot].push_back(std::move(seen));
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

  // a request with a bias and a presence penalty: its sampling reaches the row as sampled top-k 1 with the ids it has
  // generated counted - not the prompt's - at every step
  const json fields = {{"logit_bias", {{"1000", -100}}}, {"presence_penalty", 1}, {"max_tokens", 8}};
  const json reply = post(s, body(prompt, fields));
  const std::vector<uint32_t> ids = out_ids(reply);
  CHECK(!ids.empty());
  size_t checked = 0;
  for (const auto& [slot, steps] : eng.by_slot) {
    (void)slot;
    for (const RecordingBatch::Seen& st : steps) {
      CHECK(!st.sampling.greedy && st.sampling.top_k == 1u && st.sampling.seen != nullptr);
      CHECK(st.sampling.logit_bias == (std::vector<std::pair<uint32_t, float>>{{1000, -100.0f}}));
      CHECK_EQ(st.sampling.presence_penalty, 1.0f);
      // the callbacks of the ids a speculative iteration returned have run before the next iteration: the counts
      // are a prefix of the response's ids
      size_t n = 0;
      for (const auto& [id, count] : st.counts) n += count;
      CHECK(n <= ids.size());
      std::map<uint32_t, uint32_t> prefix;
      for (size_t i = 0; i < n; ++i) ++prefix[ids[i]];
      CHECK(st.counts == prefix);
      CHECK(st.distinct >= 30);   // `seen` holds the prompt's ids (its 30 words) beside the generated ones
      ++checked;
    }
  }
  CHECK(checked > 0);

  // with a repetition penalty too, the same
  eng.by_slot.clear();
  (void)post(s, body(prompt, {{"repetition_penalty", 1.3}, {"frequency_penalty", 0.5}, {"max_tokens", 4}}));
  for (const auto& [slot, steps] : eng.by_slot) {
    (void)slot;
    for (const RecordingBatch::Seen& st : steps) CHECK(st.distinct >= 30);
  }

  // a request with none stays greedy with nothing attached, beside the others
  eng.by_slot.clear();
  (void)post(s, body(prompt, {{"max_tokens", 4}, {"logit_bias", json::object()}, {"presence_penalty", 0}}));
  CHECK(!eng.by_slot.empty());
  for (const auto& [slot, steps] : eng.by_slot) {
    (void)slot;
    for (const RecordingBatch::Seen& st : steps) CHECK(st.sampling.greedy && st.sampling.seen == nullptr);
  }
  s.stop();
  std::printf("batched%s: each row carries its request's bias, penalties and output counts; none stays greedy\n",
              spec ? " (speculative)" : "");
}

}  // namespace

int main() {
  case_bias_and_penalties();
  case_speculative();
  case_batched(0);
  case_batched(3);
  std::printf("sampling_fields_server_test OK: 4 cases\n");
  return 0;
}
