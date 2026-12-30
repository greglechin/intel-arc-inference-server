#include "model/qwen38/family.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "model/ask_check.h"
#include "model/qwen38/card.h"
#include "model/qwen38/limits.h"
#include "model/qwen38/prompt.h"
#include "model/qwen_vision/media.h"
#include "model/qwen38/tensors.h"
#include "mqb/loader/load.h"
#include "mqb/speculation/planned_taps.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::q38 {

const Family kFamily;

const FamilyInfo& Family::info() const {
  static constexpr std::array kPasses{PromptPass::L0, PromptPass::L0Int8};
  static constexpr std::array kInt8Products{Int8Products{.products = kInt8Linears}};
  static constexpr std::array kKvForms{KvForm::Bf16, KvForm::Int8};
  static const FamilyInfo info{.name = kQwen38.name,
                               .settings = &kQwen38,
                               .vocab = Qwen35::kVocab,
                               .vocab_used = qwen38().vocab_used,
                               .trained_context = 262144,
                               .requests_a_card = kQwen38.requests_a_card,
                               .drafters = kDrafters,
                               .passes = kPasses,
                               .limits = &kLimits,
                               .int8_products = kInt8Products,
                               .kv_forms = kKvForms,
                               .media = true};
  return info;
}
static constexpr Check kFits = fits(kQwen38, "src/model/qwen38/config.jsonc", kLimits);
static_assert(kFits.ok, kFits.error);

bool Family::takes(const CheckpointFacts& checkpoint) const { return checkpoint.architecture == qwen38().architecture; }

// The share of card `rank` of `cards`, and its lists.
static std::pair<Shape, Lists> shape_of(const CopyAsk& ask, uint32_t rank, uint32_t cards) {
  check_ask(kFamily, ask, rank, cards);
  Shape s;
  s.whole = &qwen38();
  s.card = cards > 1 ? &tp_card_desc(qwen38()) : &qwen38();
  s.rank = rank, s.cards = cards;
  s.requests = ask.requests, s.max_len = ask.max_len, s.pool_pages = ask.pool_pages, s.pages = pages_of(ask.requests);
  s.kv = ask.kv == KvForm::Int8 ? mqb::mnemosyne::KvCache::Int8 : mqb::mnemosyne::KvCache::Bf16;
  s.pass = ask.pass == PromptPass::L0Int8 ? mqb::prefill::PrefillBackend::L0Int8 : mqb::prefill::PrefillBackend::L0;
  s.chunk_rows = model::q38::PrefillScratchDims::rows(ask.chunk_rows);
  // on several cards every list rounds alike, asked or not: about 2 % of the decode speed, and a request's words do not
  // depend on the requests beside it
  s.one_form = ask.deterministic || cards > 1;
  s.prompt_alike = ask.deterministic;
  s.step_head = mqb::speculation::wants_head(ask.drafter);
  s.media = ask.media;
  s.trees = ask.draft_trees;
  if (mqb::speculation::wants_taps(ask.drafter)) {
    s.taps.assign(ask.taps.layers.begin(), ask.taps.layers.end());
    s.window = ask.taps.window;
  }
  Lists lists = lists_for(s, ask.draft_most, holds_coarse(s));
  s.scratch_rows = lists.scratch_rows, s.shared_rows = lists.shared_rows();
  return {std::move(s), std::move(lists)};
}

CrossingAsk Family::crossings(const CopyAsk& ask, uint32_t cards) const {
  if (cards == 1) return {};
  const auto [shape, lists] = shape_of(ask, 0, cards);
  return {.landings = landings_of(shape, lists)};
}

// The checkpoint's folder, its config.json held to the model; none where a plan names none: our exports' forms.
static std::shared_ptr<const mqb::loader::Checkpoint> files_of(const CheckpointFacts& checkpoint) {
  if (checkpoint.dir.empty()) return nullptr;
  auto files = mqb::loader::Checkpoint::open(checkpoint.dir);
  check_qwen38_config(qwen38(), files->config());
  return files;
}
static mqb::loader::Table table_of(Weights& w, const Shape& s, std::shared_ptr<const mqb::loader::Checkpoint> files) {
  return table_of(w, *s.whole, s.max_len, s.step_head, holds_coarse(s), {s.rank, s.cards}, std::move(files));
}

FamilyCard::Memory Family::plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank, uint32_t cards) const {
  const auto [shape, lists] = shape_of(ask, rank, cards);
  Weights w;
  return memory_of(shape, lists, table_of(w, shape, files_of(checkpoint)).bytes(mqb::loader::Place::Card));
}

std::unique_ptr<mqb::media_tower::Units> Family::media(const mqb::media_tower::Ask& ask) const { return qwen_vision::media_units(ask, *kQwen38.media.image); }

std::shared_ptr<mqb::speculation::Taps> Family::beside(const CheckpointFacts&, const CopyAsk& ask, uint32_t rank, uint32_t cards,
                                                  mqb::prefill::Room& room) const {
  const auto [s, lists] = shape_of(ask, rank, cards);
  room = Prompt::room_of(s);
  const uint32_t rows = Qwen35::kVocab / cards, hidden = s.whole->hidden;
  const auto* const some = &mqb::speculation::kNoMemory;
  return std::make_shared<mqb::speculation::PlannedTaps>(mqb::speculation::PlannedTaps::Facts{
      .rows = {.layers = ask.taps.layers, .slots = uint32_t(ask.taps.layers.size()), .hidden = hidden},
      .step_rows = lists.step_rows,
      .embedding = {.table = {.data = some, .K = hidden, .N = Qwen35::kVocab}},
      .head = {.exact = {.data = some, .scales = some, .K = hidden, .N = rows, .bits = 8},
               .coarse = {.data = holds_coarse(s) ? some : nullptr, .K = hidden, .N = rows, .bits = 2, .group = 64},
               .first = rank * rows, .rows = rows, .vocab = Qwen35::kVocab, .vocab_used = s.whole->vocab_used},
      .landings = crossings(ask, cards).landings, .max_len = ask.max_len, .requests = ask.requests});
}

std::vector<std::unique_ptr<FamilyCard>> Family::cards(std::span<l0::Context* const> ctx,
                                                       const CheckpointFacts& checkpoint, const CopyAsk& ask,
                                                       std::span<const CardSeat> seats) const {
  const uint32_t n = uint32_t(seats.size());
  const auto files = files_of(checkpoint);
  std::vector<std::pair<Shape, Lists>> shapes;
  std::vector<Weights> weights(n);
  std::vector<mqb::loader::Table> tables;
  std::vector<mqb::loader::Table*> all;
  tables.reserve(n);
  for (uint32_t r = 0; r < n; ++r) {
    const Shape& shape = shapes.emplace_back(shape_of(ask, r, n)).first;
    Weights& w = weights[r];
    all.push_back(&tables.emplace_back(table_of(w, shape, files)));
    w.desc = shape.card;
    w.max_len = shape.kv_rows();   // the rows its lists find in the pool; its table of positions ends with a request's
    w.bytes = tables.back().bytes(mqb::loader::Place::Card);
    w.mrope = shape.media;
  }
  mqb::loader::load(all, ctx, {.name = std::string(info().name), .cache = std::string(ask.weights_cache)});
  std::vector<std::unique_ptr<FamilyCard>> out;
  for (uint32_t r = 0; r < n; ++r)
    out.push_back(std::make_unique<Card>(*ctx[r], shapes[r].first, std::move(shapes[r].second), std::move(weights[r]), seats[r]));
  return out;
}

}  // namespace model::q38
