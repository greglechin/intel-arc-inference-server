#include "model/d1/routes.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/media_tower/audio/resample.h"
#include "mqb/loader/snapshot.h"
#include "model/d1/decide.h"

namespace model::d1 {
namespace {

using json = nlohmann::ordered_json;

std::string base64(std::span<const uint16_t> values) {
  static constexpr char kA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* const p = reinterpret_cast<const uint8_t*>(values.data());
  const size_t n = values.size() * 2;
  std::string out;
  out.reserve((n + 2) / 3 * 4);
  for (size_t i = 0; i < n; i += 3) {
    const uint32_t v = uint32_t(p[i]) << 16 | (i + 1 < n ? uint32_t(p[i + 1]) << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
    out += kA[v >> 18];
    out += kA[(v >> 12) & 63];
    out += i + 1 < n ? kA[(v >> 6) & 63] : '=';
    out += i + 2 < n ? kA[v & 63] : '=';
  }
  return out;
}

// A sequence as a run of the prompt pass; `files`: its clips' runs.
RouteRun run_of(const Sequence& s, std::vector<RouteRun::FileAt> files) {
  return {.ids = s.ids, .sets = s.question, .hidden = s.slot_rows, .head = s.head_rows, .head_ids = s.head_ids,
          .prefix = s.state_rows, .files = std::move(files)};
}
mqb::media_tower::File file_of(const Plan::Clip& clip) {
  return {.kind = mqb::media_tower::Kind::Audio, .samples = clip.samples, .rate = kSound.rate, .channels = 1};
}
double seconds_of(std::span<const Plan::Clip> clips) {
  size_t n = 0;
  for (const Plan::Clip& c : clips) n += c.samples.size();
  return double(n) / kSound.rate;
}

class Planned : public RoutePlan {
 public:
  std::span<const mqb::media_tower::File> files() const override { return files_; }
  std::span<const RouteRun> runs() const override { return runs_; }
  std::vector<Count> counts() const override {
    std::vector<Count> out{{"d1_questions", questions_}};
    if (!files_.empty()) out.insert(out.end(), {{"d1_audio_clips", files_.size()}, {"d1_audio_seconds", uint64_t(seconds_ + 0.5)}});
    return out;
  }

 protected:
  void clips(std::span<const Plan::Clip> clips) {
    for (const Plan::Clip& c : clips) files_.push_back(file_of(c));
    seconds_ = seconds_of(clips);
  }
  std::vector<mqb::media_tower::File> files_;
  std::vector<RouteRun> runs_;
  uint64_t questions_ = 0;
  double seconds_ = 0;
};

class Decisions final : public Planned {
 public:
  Decisions(const Decider& decider, Plan plan) : decider_(decider), plan_(std::move(plan)) {
    clips(plan_.clips);
    for (size_t g = 0; g < plan_.sequences.size(); ++g) {
      std::vector<RouteRun::FileAt> files;
      for (const Plan::Run& r : plan_.groups[g].runs) files.push_back({r.clip, r.row});
      runs_.push_back(run_of(plan_.sequences[g], std::move(files)));
    }
    questions_ = plan_.questions.size();
  }
  std::string answer(const RouteReads& read) const override {
    std::vector<Answer> passes;
    for (const mqb::prefill::RunRead& r : read.runs) passes.push_back({r.hidden, r.logits, r.prefix});
    json a = decider_.answer(plan_, passes, read.width);
    return json{{"model", read.model}, {"answers", std::move(a["answers"])}, {"usage", std::move(a["usage"])}}.dump();
  }

 private:
  const Decider& decider_;
  const Plan plan_;
};

class Slots final : public Planned {
 public:
  Slots(const Sequence& sequence, std::vector<Plan::Clip> clips, std::vector<RouteRun::FileAt> files)
      : clips_(std::move(clips)) {
    this->clips(clips_);
    runs_.push_back(run_of(sequence, std::move(files)));
  }
  std::string answer(const RouteReads& read) const override {
    const mqb::prefill::RunRead& r = read.runs[0];
    nlohmann::json out{{"slot_hidden", base64(r.hidden)}, {"logits", base64(r.logits)}, {"state_hidden", base64(r.prefix)},
                       {"ms", read.read_ms}};
    if (!clips_.empty()) out["audio_ms"] = read.files_ms;
    return out.dump();
  }

 private:
  const std::vector<Plan::Clip> clips_;
};

constexpr size_t kBody = size_t(256) << 20;   // 600 s of 48 kHz stereo 16-bit WAV is 154 MB in base64

class D1Routes final : public Routes {
 public:
  std::string_view counted_as() const override { return "d1"; }
  explicit D1Routes(const std::string& snapshot) : decider_(snapshot) {}
  std::span<const RouteInfo> routes() const override {
    static constexpr RouteInfo kRoutes[]{
        {.path = "/v1/decisions", .label = "/v1/decisions", .most_body = kBody, .many = true},
        {.path = "/v1/systemone", .label = "/v1/systemone", .most_body = kBody, .many = true},
        {.path = "/v1/d1/slots", .label = "/v1/d1/slots", .most_body = kBody}};
    return kRoutes;
  }

  std::unique_ptr<RoutePlan> plan(uint32_t route, std::string_view body) const override {
    try {
      const json j = json::parse(body);
      if (route == 2) return slots(j);
      return std::make_unique<Decisions>(decider_, decider_.plan(j));
    } catch (const json::exception& error) {
      throw model::Refused(std::string("the body is no JSON request: ") + error.what());
    }
  }

  // `sets` questions of at most 32 tokens behind the state, every question's last row through the head at 52 ids (a
  // choice of 26 options in two forms, d1's readout: A and " A").
  RouteRun sample(uint32_t rows, uint32_t sets) const override {
    constexpr uint32_t kAsked = 52, kVocab = 128000;
    const uint32_t q = std::max(1u, std::min(32u, rows / (2 * sets))), state = rows - q * sets;
    RouteRun run;
    uint64_t r = 0x9E3779B97F4A7C15ull;
    for (uint32_t t = 0; t < rows; ++t) {
      r ^= r << 13;
      r ^= r >> 7;
      r ^= r << 17;
      uint32_t id = uint32_t(r % kVocab);
      if (id == decider_.audio_id() && id != 0) --id;
      run.ids.push_back(id);
      run.sets.push_back(t < state ? -1 : int32_t((t - state) / q));
    }
    for (uint32_t j = 0; j < sets; ++j) run.head.push_back(state + (j + 1) * q - 1);
    run.hidden = run.head;
    std::vector<uint32_t> asked;
    for (uint32_t i = 0; i < kAsked; ++i) asked.push_back(uint32_t((0x9E3779B9ull * (i + 1)) % kVocab));
    run.head_ids.assign(sets, asked);
    return run;
  }

 private:
  std::unique_ptr<RoutePlan> slots(const json& j) const {
    Sequence s;
    s.ids = j.at("ids").get<std::vector<uint32_t>>();
    s.state_len = j.at("state_len").get<uint32_t>();
    s.question = j.at("question").get<std::vector<int32_t>>();
    s.slot_rows = j.value("slot_rows", std::vector<uint32_t>{});
    s.head_rows = j.value("head_rows", std::vector<uint32_t>{});
    s.head_ids = j.value("head_ids", std::vector<std::vector<uint32_t>>{});
    s.state_rows = j.value("state_rows", 0u);
    if (s.ids.empty()) throw Refused("\"ids\" holds no token");
    if (s.question.size() != s.ids.size() || s.state_len > s.ids.size())
      throw Refused("\"question\" names each token's question, and \"state_len\" is at most their count");
    for (size_t i = 0; i < s.question.size(); ++i)
      if ((s.question[i] < 0) != (i < s.state_len))
        throw Refused("\"question\" is -1 on the state's tokens, the first \"state_len\", and on no other");
    if (!s.head_ids.empty() && s.head_ids.size() != s.head_rows.size()) throw Refused("\"head_ids\" holds one list a head row");
    std::vector<Plan::Clip> clips;
    if (j.contains("media") && !j["media"].is_null()) {
      if (!j["media"].is_array()) throw Refused("\"media\" is a list of audio clips");
      for (size_t i = 0; i < j["media"].size(); ++i) {
        clips.push_back(decider_.clip(j["media"][i], "media item " + std::to_string(i)));
        if (seconds_of(clips) > kMaxRequestAudioSeconds)
          throw Refused("media item " + std::to_string(i) + ": past the " + std::to_string(kMaxRequestAudioSeconds) +
                        " s of audio one request holds");
      }
    }
    std::vector<std::pair<uint32_t, uint32_t>> runs;   // each <|audio|> run's first id and length
    for (uint32_t i = 0; i < s.ids.size() && decider_.audio_id() != 0; ++i)
      if (s.ids[i] == decider_.audio_id()) {
        if (i == 0 || s.ids[i - 1] != decider_.audio_id()) runs.emplace_back(i, 0);
        ++runs.back().second;
      }
    if (runs.size() != clips.size())
      throw Refused("the ids hold " + std::to_string(runs.size()) + " <|audio|> runs and media " +
                    std::to_string(clips.size()) + " clips");
    std::vector<RouteRun::FileAt> files;
    for (uint32_t c = 0; c < clips.size(); ++c) {
      if (runs[c].second != clips[c].rows)
        throw Refused("the <|audio|> run at id " + std::to_string(runs[c].first) + " is " + std::to_string(runs[c].second) +
                      " ids long, and media item " + std::to_string(c) + " encodes to " + std::to_string(clips[c].rows) +
                      " rows");
      files.push_back({c, runs[c].first});
    }
    return std::make_unique<Slots>(s, std::move(clips), std::move(files));
  }

  const Decider decider_;
};

}  // namespace

std::unique_ptr<Routes> make_routes(const std::string& snapshot) {
  return std::make_unique<D1Routes>(mqb::loader::resolve_snapshot(snapshot));
}

}  // namespace model::d1
