#include "model/inkling2/family.h"

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/cards/kernels.h"
#include "model/ask_check.h"
#include "model/inkling2/card.h"
#include "model/inkling2/limits.h"
#include "model/inkling2/media.h"
#include "model/inkling2/prompt.h"
#include "model/inkling2/taps.h"
#include "model/settings.h"
#include "model/inkling2/tensors.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"
#include "mqb/fiber/tp_protocol.h"
#include "mqb/speculation/planned_taps.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::inkling2 {
namespace {
constexpr std::array kPasses{PromptPass::L0, PromptPass::L0Int8};
// the experts of the layers in NVFP4, their first product (Share::rotate_experts)
constexpr std::array kInt8Products{Int8Products{.products = kInt8Attention}, Int8Products{.products = kInt8Experts, .from_cards = 2}};
constexpr std::array kKvForms{KvForm::Bf16, KvForm::Int8};
constexpr Check kFits = fits(kInkling2, "src/model/inkling2/config.jsonc", kLimits);
static_assert(kFits.ok, kFits.error);

// The landing of the decode lists' sums for lists of up to `rows` rows: cards/step.cl's layout, two calls' rows in turn.
mqb::fiber::tp::Layout sum_landing(uint32_t rows) { return {D::hidden, 1, kernels::cards::kTpMailFoldG, rows}; }

D description(const mqb::loader::Checkpoint& c) {
  return inkling2_desc_from_config(c.config(), mqb::loader::read_json(c.dir() + "hf_quant_config.json"));
}

class Family final : public ModelFamily {
 public:
  const FamilyInfo& info() const override {
    static const FamilyInfo info{.name = kInkling2.name, .settings = &kInkling2,
                                 .vocab = D::vocab, .vocab_used = D::vocab_used, .trained_context = D::trained_max_len,
                                 .requests_a_card = kInkling2.requests_a_card, .drafters = kDrafters,
                                 .passes = kPasses, .limits = &kLimits,
                                 .int8_products = kInt8Products, .kv_forms = kKvForms, .media = true};
    return info;
  }

  bool takes(const CheckpointFacts& checkpoint) const override { return checkpoint.model_type == kInkling2Type; }

  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override {
    CrossingAsk out;
    if (cards < 2) return out;
    // A step of more than kRows rows crosses on a landing of its own: the kernels' layout follows its rows.
    for (const uint32_t rows : {kRows, kStepRows}) {
      if (rows > shape_of(ask, cards).step_rows) continue;
      const mqb::fiber::tp::Layout l = sum_landing(rows);
      out.landings.push_back({.rows = rows, .turns = mqb::fiber::tp::kSlots,
                              .row_bytes = l.total_bytes() / (size_t(rows) * mqb::fiber::tp::kSlots),
                              .counter_bytes = l.counter_bytes(), .own_bytes = size_t(rows) * D::hidden * kF32});
    }
    return out;
  }

  FamilyCard::Memory plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                          uint32_t cards) const override {
    check_ask(*this, ask, rank, cards);
    const auto files = mqb::loader::Checkpoint::open(checkpoint.dir);
    const D d = description(*files);
    const Shape shape = shape_of(ask, cards);
    Weights w;
    const size_t loaded = table_of(w, d, shape.own_drafter, {rank, cards}, files).bytes(mqb::loader::Place::Card);
    return sizes(d, loaded, shape, {rank, cards}).memory();
  }

  std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const override { return media_units(ask, *kInkling2.media.image); }

  std::shared_ptr<mqb::speculation::Taps> beside(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                                            uint32_t cards, mqb::prefill::Room& room) const override {
    const Shape shape = shape_of(ask, cards);
    const Part part{rank, cards};
    room = Units::room_of(shape);
    const auto* const some = &mqb::speculation::kNoMemory;
    mqb::speculation::PlannedTaps::Facts f{
        .rows = {kTapVisits, uint32_t(kTapVisits.size()), D::hidden},
        .step_rows = shape.step_rows,
        .embedding = {.table = {.data = some, .K = D::hidden, .N = D::vocab, .bits = 16}, .norm = some},
        .head = {.exact = {.data = some, .scales = some, .K = D::hidden, .N = D::head_rows, .bits = 8},
                 .coarse = {.data = some, .K = D::hidden, .N = D::head_rows, .bits = 2},
                 .rows = D::head_rows, .vocab = D::head_rows, .vocab_used = D::vocab_used},
        .landings = crossings(ask, cards).landings, .max_len = ask.max_len, .requests = ask.requests};
    if (shape.own_drafter)
      f.block = std::make_unique<mqb::speculation::PlannedBlock>(Dspark::shape_of(description(*mqb::loader::Checkpoint::open(checkpoint.dir)), part));
    return std::make_shared<mqb::speculation::PlannedTaps>(std::move(f));
  }

  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts& checkpoint,
                                                 const CopyAsk& ask, std::span<const CardSeat> seats) const override {
    for (const CardSeat& seat : seats) check_ask(*this, ask, seat.rank, seat.cards);
    const auto files = mqb::loader::Checkpoint::open(checkpoint.dir);
    const D d = description(*files);
    std::vector<std::unique_ptr<Card>> made;
    std::vector<mqb::loader::Table*> tables;
    for (size_t i = 0; i < seats.size(); ++i) {
      made.push_back(std::make_unique<Card>(*ctx[i], d, files, ask, seats[i]));
      tables.push_back(&made.back()->share().to_load());
    }
    mqb::loader::load(tables, ctx, {.name = std::string(info().name), .cache = std::string(ask.weights_cache)});
    std::vector<std::unique_ptr<FamilyCard>> out;
    for (std::unique_ptr<Card>& card : made) {
      card->loaded();
      out.push_back(std::move(card));
    }
    return out;
  }
};

}  // namespace

const ModelFamily& family() {
  static const Family f;
  return f;
}

}  // namespace model::inkling2
