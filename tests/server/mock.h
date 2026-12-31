#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mqb/media_tower/media.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "server/deps.h"

struct MockTok : mqb::chat::TokIface {
  std::vector<std::string> vocab;
  std::map<std::string, uint32_t> index;
  // the scheduler path encodes on HTTP threads while the tick thread streams pieces.
  std::recursive_mutex mu;

  uint32_t id_of(const std::string& word) {
    std::lock_guard<std::recursive_mutex> lock(mu);
    if (word == "<|im_end|>") return 248046;
    const auto it = index.find(word);
    if (it != index.end()) return it->second;
    const uint32_t id = 1000 + static_cast<uint32_t>(vocab.size());
    vocab.push_back(word);
    index[word] = id;
    return id;
  }

  std::vector<uint32_t> encode(std::string_view text) override {
    std::lock_guard<std::recursive_mutex> lock(mu);
    std::vector<uint32_t> out;
    std::string word;
    for (char c : text) {
      if (c == ' ' || c == '\n') {
        if (!word.empty()) out.push_back(id_of(word));
        word.clear();
        if (c == '\n') out.push_back(id_of("\n"));
      } else {
        word += c;
      }
    }
    if (!word.empty()) out.push_back(id_of(word));
    return out;
  }

  // Raw pieces decode byte-exact (no trailing space): scripted generated text.
  std::map<uint32_t, std::string> raw_pieces;
  std::vector<uint32_t> raw(const std::string& text, size_t piece_bytes) {
    std::vector<uint32_t> out;
    for (size_t at = 0; at < text.size(); at += piece_bytes) {
      const uint32_t id = 200000 + static_cast<uint32_t>(raw_pieces.size());
      raw_pieces[id] = text.substr(at, piece_bytes);
      out.push_back(id);
    }
    return out;
  }

  std::string piece(uint32_t id) {
    std::lock_guard<std::recursive_mutex> lock(mu);
    if (id == 248046) return "<|im_end|>";
    const auto raw_it = raw_pieces.find(id);
    if (raw_it != raw_pieces.end()) return raw_it->second;
    const std::string& word = vocab.at(id - 1000);
    return word == "\n" ? "\n" : word + " ";
  }

  std::string decode(const std::vector<uint32_t>& ids) override {
    std::string text;
    for (uint32_t id : ids) text += piece(id);
    return text;
  }

  struct Streamer : mqb::chat::StreamerIface {
    explicit Streamer(MockTok& tokenizer) : tokenizer(tokenizer) {}
    std::string push(uint32_t id) override { return tokenizer.piece(id); }
    std::string flush() override { return ""; }
    MockTok& tokenizer;
  };

  std::unique_ptr<mqb::chat::StreamerIface> streamer() override {
    return std::make_unique<Streamer>(*this);
  }

  uint32_t vocab_used() override { return 248077; }
};

struct MockTemplate : mqb::chat::TemplateIface {
  bool think_tag = false;  // end a thinking prompt in "<think>\n" as the real template does
  // ChatML turns, the tools in the system turn before the system text, each marker a word of its own (one MockTok id)
  bool chatml = false;
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools, bool think) override {
    std::string text;
    if (chatml) {
      const auto turn = [&text](const std::string& role, const std::string& body) {
        text += "<|im_start|> " + role + " \n " + body + " <|im_end|> \n ";
      };
      const auto said = [&messages](size_t i) { return messages[i].at("content").get<std::string>(); };
      const bool system = !messages.empty() && messages[0].at("role") == "system";
      if (system || !tools.empty())
        turn("system", (tools.empty() ? std::string() : tools.dump() + " \n ") + (system ? said(0) : std::string()));
      for (size_t i = system ? 1 : 0; i < messages.size(); ++i)
        turn(messages[i].at("role").get<std::string>(), said(i));
      return text + "<|im_start|> assistant \n" + (think ? " <think> \n" : "");
    }
    for (const auto& message : messages) {
      text += message.at("role").get<std::string>() + ": " +
              message.at("content").get<std::string>() + "\n";
    }
    if (think_tag && think) return text + "assistant:\n<think>\n";
    return text + (think ? "assistant(think): " : "assistant: ");
  }
};

// One chat of a made-up model, as the copy of engine_slots.h drives it: a prompt's ids go in by prefill(), an answer's by
// eat() as its place consumes them, and next() is the id behind them. after() says the ids behind a run's rows with
// nothing consumed. Its prefix cache is the ids it holds (StateMockEngine).
struct MockModel {
  virtual ~MockModel() = default;
  virtual void reset() = 0;
  virtual void prefill(std::span<const uint32_t> ids) = 0;
  virtual void eat(std::span<const uint32_t> ids) = 0;
  virtual uint32_t next() = 0;
  virtual std::vector<uint32_t> after(std::span<const uint32_t> ids) = 0;
  virtual uint32_t pos() = 0;
  virtual uint32_t max_len() { return 1024; }
  virtual void sampled() {}        // a request that samples reads the row in front of the first id
  std::atomic<int> step_us{0};     // a step's own time
  virtual void step_begins() {
    if (step_us != 0) std::this_thread::sleep_for(std::chrono::microseconds(step_us.load()));
  }
  virtual void step_ends(uint32_t /*ids*/) {}
  virtual bool state_lost() { return false; }
  virtual void reset_to_load() { reset(); }
  std::shared_ptr<const mqb::media_tower::Placed> media;   // set_media's, kept to be read
  virtual void set_media(std::shared_ptr<const mqb::media_tower::Placed> m) { media = std::move(m); }
  uint32_t masked_alt = 0;         // the id a row holds second best; 0: none
  // A row's logits, all 0 before, for a request that samples or is held to rules: the row reads `after` (0: the prompt's
  // last id) and `id` is its own next one.
  virtual void offer(uint32_t /*after*/, uint32_t id, std::span<float> logits) {
    if (masked_alt != 0 && masked_alt < logits.size()) logits[masked_alt] = 40.f;
    if (id < logits.size()) logits[id] = 80.f;
  }
  // a drafter's drafts at most (0: none), and how many of a draft are right, one entry a draft in turn
  uint32_t mtp = 0;
  std::vector<uint32_t> bursts{4};
  size_t drafts = 0;               // drafts made, and the ids of the longest
  uint32_t widest = 0;

  virtual uint32_t block() { return 4; }
  virtual uint32_t restore_grid() { return 1; }
  virtual size_t state_bytes() { return none<size_t>(); }
  virtual size_t kv_bytes(uint32_t) { return none<size_t>(); }
  virtual uint64_t drafter_key() { return 0; }
  virtual void save_state(void*) { none<int>(); }
  virtual void load_state(const void*, uint32_t) { none<int>(); }
  virtual void save_kv(uint32_t, uint32_t, void*) { none<int>(); }
  virtual void load_kv(uint32_t, uint32_t, const void*) { none<int>(); }

 private:
  template <class T>
  static T none() {
    throw std::logic_error("mock: this model keeps nothing for a prefix cache");
  }
};

// A text that is written: `script`, then EOS. An id it is given that is not its own next one is the server's (a close of
// the reasoning, a call): recorded in `ingested`, a run of them together, and the script goes on behind it, or
// `after_ingest` begins.
struct MockScript {
  std::vector<uint32_t> script;
  size_t at = 0;                       // the script's ids consumed
  size_t extra = 0;                    // the server's ids
  std::vector<std::vector<uint32_t>> ingested;
  std::vector<uint32_t> after_ingest;
  std::vector<uint32_t> instead;       // where the script's next id is refused, it goes on with these
  // Ids the server may take in the place of the script's own (0: none).
  uint32_t banned_for = 0, probed = 0;

  uint32_t target() const { return at < script.size() ? script[at] : 248046; }
  void take(uint32_t id) {
    if (!instead.empty() && id == instead[0] && id != target()) {
      script.resize(at);
      script.insert(script.end(), instead.begin(), instead.end());
      instead.clear();
    }
    if (id == target() || (id != 0 && (id == banned_for || id == probed))) {
      ++at;
      if (own_ < kLikeOwn) ++own_;
      else given_ = false;
      return;
    }
    if (!std::exchange(given_, true)) ingested.emplace_back();
    else if (own_ != 0) {   // the server's run held the script's first ids by chance
      ingested.back().insert(ingested.back().end(), script.begin() + std::ptrdiff_t(at - own_), script.begin() + std::ptrdiff_t(at));
      at -= own_;
      extra += own_;
    }
    own_ = 0;
    ingested.back().push_back(id);
    ++extra;
    if (!after_ingest.empty()) {
      extra += at;
      script = after_ingest;
      at = 0;
    }
  }
  void begin() {
    at = extra = 0;
    given_ = false;
    own_ = 0;
  }

 private:
  static constexpr uint32_t kLikeOwn = 4;
  bool given_ = false;   // a run of the server's ids is open, own_ of the script's behind it
  uint32_t own_ = 0;
};

// The model that writes such a text.
//
// What a request's rules and penalties do to a row shows in what the server takes from it: `probe` puts one id above the
// row's own next one, and says whether that id was refused.
struct MockEngine : MockModel, MockScript {
  struct Probe {
    uint32_t after = 0, id = 0;   // the row reads `after` (0: the prompt's last id); id 0: no probe
    uint32_t nth = 0;             // the n-th such row of the request
    float logit = 90.f;           // its own next id has 80
    uint32_t seen = 0;            // the rows that read `after` so far
    bool offered = false, refused = false, open = false;
  };
  Probe probe;
  size_t offers = 0;                    // the rows a sampler read
  std::vector<uint32_t> last_prompt;
  std::vector<std::chrono::steady_clock::time_point> step_times;   // an entry an id
  std::atomic<int> active{0}, max_active{0};                       // the steps that run at once
  size_t load_resets = 0;
  std::vector<uint32_t> sampled_script;   // what a request that samples gets instead of `script`

  void reset() override {
    begin();
    last_prompt.clear();
  }
  void reset_to_load() override {
    ++load_resets;
    reset();
  }
  void prefill(std::span<const uint32_t> ids) override { last_prompt.insert(last_prompt.end(), ids.begin(), ids.end()); }
  uint32_t next() override { return target(); }
  void sampled() override {
    if (at == 0 && !sampled_script.empty()) script = sampled_script;
  }
  void eat(std::span<const uint32_t> ids) override {
    banned_for = masked_alt;
    probed = probe.offered ? probe.id : 0;
    for (const uint32_t id : ids) take(id);
  }
  std::vector<uint32_t> after(std::span<const uint32_t> ids) override {   // ids[0]: what the server took last
    if (std::exchange(probe.open, false)) probe.refused = ids[0] != probe.id;
    banned_for = masked_alt;
    probed = probe.offered ? probe.id : 0;
    MockScript to = *this;
    std::vector<uint32_t> out;
    for (const uint32_t id : ids) to.take(id), out.push_back(to.target());
    return out;
  }
  uint32_t pos() override { return uint32_t(last_prompt.size() + extra + at); }
  void offer(uint32_t after, uint32_t id, std::span<float> logits) override {
    ++offers;
    MockModel::offer(after, id, logits);
    if (!instead.empty() && id != instead[0]) logits[instead[0]] = 40.f;
    if (probe.id == 0 || after != probe.after || probe.seen++ != probe.nth) return;
    logits[probe.id] = probe.logit;
    probe.offered = probe.open = true;
  }
  void step_begins() override {
    max_active = std::max(max_active.load(), ++active);
    MockModel::step_begins();
  }
  void step_ends(uint32_t ids) override {
    step_times.insert(step_times.end(), ids, std::chrono::steady_clock::now());
    --active;
  }
  MockEngine() = default;
  MockEngine& with_mtp(uint32_t k) {   // for a member initializer: a server reads the drafter as it starts
    mtp = k;
    return *this;
  }

};

// A model with a real session for the prefix cache tests. The state is a hash of every id consumed so far, the KV cache
// is the ids per position, and the next id is a function of BOTH (the state and a hash over KV [0, pos)), so a wrong
// state or a stale KV position after a restore writes different ids.
// What it writes for `id` at position p of a request with images (set_media): an image token its feature row's first
// value, a token off the plain positions (p, p, p) its positions mixed in - so a wrong row, position or shift changes
// what it writes, and so what it generates. Without images: the id.
constexpr uint32_t kMockHidden = 8;   // the feature rows' width
inline uint32_t media_value(const mqb::media_tower::Placed* m, uint32_t p, uint32_t id) {
  if (!m) return id;
  uint32_t v = id;
  for (const mqb::media_tower::Placed::At& r : m->files)
    if (const auto rows = r.values(kMockHidden); p >= r.at && p < r.at + rows.size() / kMockHidden)
      v = 0x40000000u | rows[size_t(p - r.at) * kMockHidden];
  const uint32_t q = uint32_t(int64_t(p) + m->shift);
  const std::array<uint32_t, 3> at = p < m->pos.size() ? m->pos[p] : std::array<uint32_t, 3>{q, q, q};
  if (at != std::array<uint32_t, 3>{p, p, p}) v ^= (at[0] * 0x9E3779B1u) ^ (at[1] * 0x85EBCA77u) ^ (at[2] * 0xC2B2AE3Du);
  return v;
}

struct StateMockEngine : MockModel {
  uint32_t blk = 4, grid = 1, maxlen = 1024;
  std::vector<uint32_t> words;          // what it generates: ids the MockTok knows
  uint32_t bad_id = 0xFFFFFFFFu;        // prefill throws when it meets it (after writing the ids before)
  std::vector<uint32_t> kv = std::vector<uint32_t>(1024, 0);
  uint64_t state = 0;
  size_t state_extra = 0;   // bytes a saved state takes beside `state` (a model's are as large as thousands of rows)
  uint32_t p = 0;
  size_t prefilled = 0, ingested = 0, resets = 0, state_loads = 0, kv_loaded = 0;
  std::shared_ptr<const mqb::media_tower::Placed> seen;    // the last set_media's that was not null
  size_t media_sets = 0;
  // The numbers of the calls (a prompt call, a step; from 1) whose second card came too late: the call throws and the
  // state is lost until a reset or a restore.
  std::set<uint32_t> late_calls;
  uint32_t calls = 0;
  bool lost = false;
  bool state_lost() override { return lost; }
  void call() {
    if (lost) throw std::logic_error("mock: a call on a lost state");
    if (!late_calls.contains(++calls)) return;
    state = ~state;
    lost = true;
    throw std::runtime_error("mock: card 0 waited for card 1's part");
  }
  // called inside prefill() after each id is written (a test's slow or paused prompt pass)
  std::function<void(uint32_t pos)> on_prefill_id;

  static uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h * 0xBF58476D1CE4E5B9ull;
  }
  uint32_t next() override {
    uint64_t h = state;
    for (uint32_t i = 0; i < p; ++i) h = mix(h, kv[i]);
    return words[h % words.size()];
  }
  // Its next word close behind the first, for a request that samples.
  void offer(uint32_t after, uint32_t id, std::span<float> logits) override {
    if (const auto it = std::ranges::find(words, id); it != words.end())
      logits[words[size_t(it - words.begin() + 1) % words.size()]] = 79.5f;
    MockModel::offer(after, id, logits);
  }
  void consume(uint32_t id) {
    if (id == bad_id) throw std::runtime_error("mock: id out of vocabulary");
    if (p >= maxlen) throw std::runtime_error("mock: past max_len");
    const uint32_t v = media_value(media.get(), p, id);
    kv[p++] = v;
    state = mix(state, v);
  }
  void reset() override {
    ++resets;
    std::fill(kv.begin(), kv.end(), 0);
    state = 0;
    p = 0;
    lost = false;
  }
  void prefill(std::span<const uint32_t> ids) override {
    call();
    for (const uint32_t id : ids) {
      consume(id);
      ++prefilled;
      if (on_prefill_id) on_prefill_id(p);
    }
  }
  void step_begins() override {
    MockModel::step_begins();
    call();
  }
  void eat(std::span<const uint32_t> ids) override {
    for (const uint32_t id : ids) {
      ingested += id != next();   // the server's own, or a prompt's last id fed by a step
      consume(id);
    }
  }
  std::vector<uint32_t> after(std::span<const uint32_t> ids) override {
    const uint64_t was = state;
    const uint32_t from = p;
    std::vector<uint32_t> out;
    for (const uint32_t id : ids) {
      if (id == bad_id || p >= maxlen) out.push_back(words[0]);
      else consume(id), out.push_back(next());
    }
    std::fill(kv.begin() + from, kv.begin() + p, 0);
    state = was;
    p = from;
    return out;
  }
  uint32_t max_len() override { return maxlen; }
  uint32_t pos() override { return p; }

  uint32_t block() override { return blk; }
  uint32_t restore_grid() override { return grid; }
  size_t state_bytes() override { return sizeof state + state_extra; }
  size_t kv_bytes(uint32_t n) override { return size_t(n) * sizeof(uint32_t); }
  void save_state(void* host) override { std::memcpy(host, &state, sizeof state); }
  void load_state(const void* host, uint32_t at) override {
    std::memcpy(&state, host, sizeof state);
    p = at;
    lost = false;
    ++state_loads;
  }
  void save_kv(uint32_t b, uint32_t e, void* host) override { std::memcpy(host, kv.data() + b, size_t(e - b) * 4); }
  void load_kv(uint32_t b, uint32_t e, const void* host) override {
    std::memcpy(kv.data() + b, host, size_t(e - b) * 4);
    kv_loaded += e - b;
  }
  void set_media(std::shared_ptr<const mqb::media_tower::Placed> m) override {
    if (m) seen = m;
    media = std::move(m);
    ++media_sets;
  }
};
