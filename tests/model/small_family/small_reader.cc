// The small test model that does not write (small_reader.h): its arithmetic, its kernels in host code, its share on a
// card and its route.
#include "model/small_family/small_reader.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/reader_card.h"
#include "model/small_family/small_kernels.h"
#include "model/small_family/small_settings.h"
#include "mqb/media_tower/media.h"
#include "mqb/prefill/units.h"

namespace small {
namespace {

constexpr uint32_t kChunks = 4;    // a walk's chunks at most, each with rows of its own
constexpr uint32_t kMostAsked = 2 * kReaderRows;

// A chunk's words, in host memory: its kernel reads them where they lie.
struct ChunkWords {
  uint32_t rows = 0;
  std::array<uint32_t, kReaderRows> in{};      // the row's id, or its file's value
  std::array<uint32_t, kReaderRows> first{};   // 1: the first row of its run
  std::array<int32_t, kReaderRows> set{};
};
using ChunkRows = std::array<uint32_t, kReaderRows>;

// What a run asks back: rows of the chunk, and the ids of each head row.
struct AskWords {
  uint32_t hidden = 0, prefix = 0, logits = 0;
  uint32_t first = 0, held = 0;   // the ids of the head this card holds
  std::array<uint32_t, kReaderRows> hidden_row{};
  uint32_t prefix_row = 0;
  std::array<uint32_t, kMostAsked> logit_row{}, logit_id{};
};
struct OutWords {
  std::array<uint16_t, kReaderRows * kReaderWidth> hidden{}, prefix{};
  std::array<uint16_t, kMostAsked> logits{};
};

// read(words, rows): the state row after row, each set behind the state's last row
bool read_rows(const ze_null::Launch& l) {
  const auto w = get<ChunkWords>(l.ptr(0));
  ChunkRows rows{};
  uint32_t state = 0;
  for (uint32_t i = 0; i < w.rows; ++i) {
    if (w.first[i]) state = 0;
    const bool goes_on = i != 0 && !w.first[i] && w.set[i] == w.set[i - 1];
    rows[i] = SmallReading::step(goes_on ? rows[i - 1] : state, w.in[i]);
    if (w.set[i] < 0) state = rows[i];
  }
  put(l.ptr(1), rows);
  return true;
}
// out(ask, rows, out): the rows asked; a logit of an id this card does not hold is wrong
bool rows_out(const ze_null::Launch& l) {
  const auto a = get<AskWords>(l.ptr(0));
  const auto rows = get<ChunkRows>(l.ptr(1));
  OutWords out;
  for (uint32_t i = 0; i < a.hidden; ++i)
    for (uint32_t k = 0; k < kReaderWidth; ++k)
      out.hidden[i * kReaderWidth + k] = SmallReading::hidden_of(rows.at(a.hidden_row[i]), k);
  for (uint32_t i = 0; i < a.prefix; ++i)
    for (uint32_t k = 0; k < kReaderWidth; ++k)
      out.prefix[i * kReaderWidth + k] = SmallReading::hidden_of(rows.at(a.prefix_row + i), k);
  for (uint32_t i = 0; i < a.logits; ++i)
    out.logits[i] = a.logit_id[i] - a.first < a.held ? SmallReading::logit_of(rows.at(a.logit_row[i]), a.logit_id[i]) : 0;
  put(l.ptr(2), out);
  return true;
}

class ReaderShare final : public model::ReaderCard, private mqb::prefill::PromptUnits {
 public:
  ReaderShare(l0::Context& ctx, const model::CopyAsk& ask, const model::CardSeat& seat)
      : ctx_(ctx), first_(seat.rank * kReaderVocab / seat.cards), held_(kReaderVocab / seat.cards),
        module_(std::make_shared<l0::Module>(ctx, module_file())),
        rows_(ctx, l0::MemKind::Device, kChunks * sizeof(ChunkRows)), files_(ask.requests) {}

  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override {
    prompt_ = prompt.compute;
    return *this;
  }
  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override { files_.at(request) = std::move(rows); }
  Memory memory() const override { return {.scratch = kChunks * sizeof(ChunkRows)}; }

 private:
  mqb::prefill::Room room(mqb::prefill::Pass) const override {
    return {.rows = kReaderRows, .requests = kReaderRequests, .sets = true, .reads = true};
  }
  void begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) override {
    runs_ = runs;
    words_.clear();
    asks_.clear();
    for (const mqb::prefill::Chunk& chunk : plan.chunks) {
      ChunkWords w{.rows = chunk.rows};
      for (const mqb::prefill::Part& p : chunk.parts) {
        const mqb::prefill::Run& run = runs[p.run];
        if (p.pos != 0 || p.rows != run.ids.size()) throw std::logic_error("small reader: a run in several chunks");
        for (uint32_t i = 0; i < p.rows; ++i) {
          w.in.at(p.row0 + i) = run.ids[i];
          w.first[p.row0 + i] = i == 0;
          w.set[p.row0 + i] = run.sets.empty() ? -1 : run.sets[i];
        }
        mqb::media_tower::rows_in(files_.at(p.request).get(), 0, p.rows, kReaderWidth,
                       [&](uint32_t at, uint32_t n, std::span<const uint16_t> values) {
                         for (uint32_t i = 0; i < n; ++i) w.in[p.row0 + at + i] = file_in(values[size_t(i) * kReaderWidth]);
                       });
      }
      words_.push_back(host(w));
    }
    plan_ = &plan;
  }
  bool unit(const mqb::prefill::Chunk& chunk, uint32_t, At&) override {
    launch("small_reader_rows", {words_.at(plan_->walks[chunk.walk].chunk0 + chunk.index)->ptr(), rows_at(chunk)});
    return false;
  }
  ReadOut read(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part, const mqb::prefill::Reads& reads) override {
    AskWords a{.hidden = uint32_t(reads.hidden.size()), .prefix = reads.prefix, .first = first_, .held = held_,
               .prefix_row = part.row0};
    for (size_t i = 0; i < reads.hidden.size(); ++i) a.hidden_row.at(i) = part.row0 + reads.hidden[i];
    for (size_t h = 0; h < reads.head.size(); ++h) {
      const std::span<const uint32_t> ids = reads.head_ids.empty() ? std::span<const uint32_t>() : reads.head_ids[h];
      for (uint32_t j = 0; j < (ids.empty() ? kReaderVocab : uint32_t(ids.size())); ++j, ++a.logits) {
        a.logit_row.at(a.logits) = part.row0 + reads.head[h];
        a.logit_id.at(a.logits) = ids.empty() ? j : ids[j];
      }
    }
    asks_.push_back(host(a));
    void* const ask = asks_.back()->ptr();
    asks_.push_back(host(OutWords{}));
    launch("small_reader_out", {ask, rows_at(chunk), asks_.back()->ptr()});
    const auto* const out = asks_.back()->as<OutWords>();
    return {out->hidden.data(), out->logits.data(), out->prefix.data(), first_, held_};
  }
  void end(const mqb::prefill::Plan&, std::span<const uint32_t>) override { plan_ = nullptr; }
  void dropped() override { plan_ = nullptr; }
  void head(uint32_t) override { throw std::logic_error("small reader: it has no next id"); }

  template <class T>
  std::unique_ptr<l0::Mem> host(const T& words) {
    auto m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, sizeof(T));
    *m->template as<T>() = words;
    return m;
  }
  void* rows_at(const mqb::prefill::Chunk& chunk) const { return rows_.as<uint8_t>() + chunk.index % kChunks * sizeof(ChunkRows); }
  void launch(const char* entry, std::initializer_list<void*> args) {
    l0::Kernel k = module_->kernel(entry);
    k.group_size(16);
    uint32_t i = 0;
    for (void* const p : args) k.arg_ptr(i++, p);
    prompt_->launch(k, 1);
  }

  l0::Context& ctx_;
  const uint32_t first_, held_;
  std::shared_ptr<l0::Module> module_;
  l0::Mem rows_;
  std::vector<std::shared_ptr<const mqb::media_tower::Placed>> files_;   // by request
  l0::CmdList* prompt_ = nullptr;
  const mqb::prefill::Plan* plan_ = nullptr;
  std::span<const mqb::prefill::Run> runs_{};
  std::vector<std::unique_ptr<l0::Mem>> words_, asks_;   // the call's, until the next one
};

// ---- the route ------------------------------------------------------------------------------------------------------

class SmallPlan final : public model::RoutePlan {
 public:
  std::span<const mqb::media_tower::File> files() const override { return files_; }
  std::span<const model::RouteRun> runs() const override { return runs_; }
  std::string answer(const model::RouteReads& read) const override {
    nlohmann::ordered_json answers = nlohmann::ordered_json::array(), prefix = nlohmann::ordered_json::array();
    for (size_t r = 0; r < runs_.size(); ++r) {
      const std::vector<uint16_t>& logits = read.runs[r].logits;
      if (logits.size() != runs_[r].head.size() * kAsked.size() ||
          read.runs[r].hidden.size() != runs_[r].hidden.size() * read.width)
        throw std::logic_error("small reader: other rows than it asked for");
      for (size_t q = 0; q < runs_[r].head.size(); ++q) {
        const auto row = std::span(logits).subspan(q * kAsked.size(), kAsked.size());
        answers.push_back({{"id", kAsked[size_t(std::ranges::max_element(row) - row.begin())]},
                           {"hidden", read.runs[r].hidden[q * read.width]}});
      }
      for (const uint16_t v : read.runs[r].prefix) prefix.push_back(v);
    }
    nlohmann::ordered_json out{{"model", read.model}, {"answers", std::move(answers)}};
    if (!prefix.empty()) out["prefix"] = std::move(prefix);
    return out.dump();
  }
  std::vector<Count> counts() const override { return {{"small_questions", questions_}}; }

  std::string file_;
  std::vector<mqb::media_tower::File> files_;
  std::vector<model::RouteRun> runs_;
  uint64_t questions_ = 0;
};

class SmallRoutes final : public model::Routes {
 public:
  std::string_view counted_as() const override { return "small_reader"; }
  std::span<const model::RouteInfo> routes() const override {
    static constexpr model::RouteInfo kRoutes[]{{.path = "/v1/small", .label = "small", .most_body = 4096, .many = true}};
    return kRoutes;
  }
  std::unique_ptr<model::RoutePlan> plan(uint32_t, std::string_view body) const override {
    const nlohmann::json j = nlohmann::json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) throw model::Refused("the body is no JSON object");
    const auto ids = [](const nlohmann::json& v, const std::string& what) {
      if (!v.is_array() || v.empty()) throw model::Refused(what + " is a list of ids");
      std::vector<uint32_t> out;
      for (const nlohmann::json& id : v) {
        if (!id.is_number_unsigned() || id.get<uint64_t>() >= kReaderVocab) throw model::Refused(what + " holds what is no id");
        out.push_back(id.get<uint32_t>());
      }
      return out;
    };
    auto p = std::make_unique<SmallPlan>();
    std::vector<uint32_t> state;
    if (j.contains("file")) {
      p->file_ = j.at("file").get<std::string>();
      p->files_.push_back({.bytes = {reinterpret_cast<const uint8_t*>(p->file_.data()), p->file_.size()}});
      state.assign(p->file_.size(), kReaderPad);
    }
    const std::vector<uint32_t> own = ids(j.value("state", nlohmann::json()), "\"state\"");
    state.insert(state.end(), own.begin(), own.end());
    const nlohmann::json questions = j.value("questions", nlohmann::json());
    if (!questions.is_array() || questions.empty()) throw model::Refused("\"questions\" is a list of questions");
    if (questions.size() > kReaderQuestions) throw model::Refused("more than 8 questions");
    const uint32_t a_run = std::max(1u, j.value("a_run", 2u));
    for (uint32_t q = 0; q < questions.size(); ++q) {
      if (q % a_run == 0) {
        model::RouteRun run{.ids = state, .sets = std::vector<int32_t>(state.size(), -1)};
        if (j.value("prefix", false)) run.prefix = uint32_t(state.size());
        if (!p->files_.empty()) run.files.push_back({.file = 0, .at = 0});
        p->runs_.push_back(std::move(run));
      }
      model::RouteRun& run = p->runs_.back();
      const std::vector<uint32_t> asked = ids(questions[q], "question " + std::to_string(q));
      run.ids.insert(run.ids.end(), asked.begin(), asked.end());
      run.sets.insert(run.sets.end(), asked.size(), int32_t(q % a_run));
      run.head.push_back(uint32_t(run.ids.size()) - 1);
      run.hidden.push_back(run.head.back());
      run.head_ids.emplace_back(kAsked.begin(), kAsked.end());
    }
    p->questions_ = questions.size();
    return p;
  }
  model::RouteRun sample(uint32_t rows, uint32_t sets) const override {
    model::RouteRun run;
    const uint32_t each = std::max(1u, rows / (2 * sets)), state = rows - each * sets;
    for (uint32_t i = 0; i < rows; ++i) {
      run.ids.push_back(i * 7 % kReaderVocab);
      run.sets.push_back(i < state ? -1 : int32_t((i - state) / each));
      if (i >= state && (i - state) % each == each - 1) run.head.push_back(i);
    }
    run.hidden = run.head;
    run.head_ids.assign(run.head.size(), {kAsked.begin(), kAsked.end()});
    return run;
  }
};

// the reader lies on one card or two, the writing stand-in on four as well
constexpr model::Settings kReaderSettings = [] {
  model::Settings s = kSettings.value;
  s.splits.v[2].reset();
  return s;
}();
constexpr model::PromptPass kPasses[] = {model::PromptPass::L0};

}  // namespace

SmallReading::SmallReading(std::span<const uint32_t> ids, std::span<const int32_t> sets, std::span<const uint32_t> file) {
  uint32_t state = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    const int32_t set = sets.empty() ? -1 : sets[i];
    const bool goes_on = i != 0 && !sets.empty() && set == sets[i - 1] && set >= 0;
    rows_.push_back(step(goes_on ? rows_.back() : state, i < file.size() ? file[i] : ids[i]));
    if (set < 0) state = rows_.back();
  }
}

SmallReader::SmallReader() {
  info_ = {.name = "small-reader", .settings = &kReaderSettings, .vocab = kReaderVocab, .vocab_used = kReaderVocab,
           .trained_context = kReaderRows, .requests_a_card = kReaderRequests, .passes = kPasses,
           .writes = false, .chat = false};
  ze_null::kernel("small_reader_rows", read_rows);
  ze_null::kernel("small_reader_out", rows_out);
}
model::FamilyCard::Memory SmallReader::plan(const model::CheckpointFacts&, const model::CopyAsk&, uint32_t, uint32_t) const {
  return {.scratch = kChunks * sizeof(ChunkRows)};
}
std::vector<std::unique_ptr<model::FamilyCard>> SmallReader::cards(std::span<l0::Context* const> ctx,
                                                                   const model::CheckpointFacts&, const model::CopyAsk& ask,
                                                                   std::span<const model::CardSeat> seats) const {
  std::vector<std::unique_ptr<model::FamilyCard>> out;
  for (size_t r = 0; r < seats.size(); ++r) out.push_back(std::make_unique<ReaderShare>(*ctx[r], ask, seats[r]));
  return out;
}
std::unique_ptr<model::Routes> SmallReader::routes(const model::CheckpointFacts&, std::span<mqb::media_tower::Units* const>) const {
  return std::make_unique<SmallRoutes>();
}

}  // namespace small
