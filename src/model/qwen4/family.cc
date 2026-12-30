// Qwen4-35B-A3B and Qwen3.8-Flash-Next as one family with two entries: the same layers at two widths. Flash-Next adds an
// n-gram layer, whose table is read from the drive, and experts that do not fit the cards.
#include "model/qwen4/family.h"

#include <array>
#include <stdexcept>
#include <string_view>

#include "model/ask_check.h"
#include "model/qwen4/card.h"
#include "model/qwen4/copy.h"
#include "model/qwen4/limits.h"
#include "model/qwen4/plan.h"
#include "model/qwen4/units.h"
#include "model/qwen_vision/media.h"
#include "mqb/speculation/planned_taps.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::qwen4 {
namespace {
using namespace std::string_view_literals;

constexpr std::array kPasses{PromptPass::L0, PromptPass::L0Int8};
constexpr std::array kForms{KvForm::Bf16, KvForm::Int8};
constexpr std::array kOptions{"host-experts"sv, "n-gram-location"sv};

constexpr Check kQwen4Fits = fits(kQwen4, "src/model/qwen4/config.jsonc", kLimits);
static_assert(kQwen4Fits.ok, kQwen4Fits.error);
constexpr Check kFlashNextFits = fits(kFlashNext, "src/model/flash_next/config.jsonc", kFlashNextLimits);
static_assert(kFlashNextFits.ok, kFlashNextFits.error);

constexpr std::array kInt8Products{Int8Products{.products = kInt8Mixers}, Int8Products{.products = kInt8Residuals},
                                   Int8Products{.products = kInt8Experts}};

class Family final : public ModelFamily {
 public:
  Family(const Settings& settings, const Limits& limits, const Qwen4ExpDesc& desc) : desc_(desc) {
    info_.name = settings.name;
    info_.settings = &settings;
    info_.vocab = desc.vocab;
    info_.vocab_used = desc.vocab_used;
    info_.trained_context = desc.trained_max_len;
    info_.tokenizer_text = "\\p{M}";   // combining marks stay with their letters; Qwen3.8's file parts them
    info_.requests_a_card = settings.requests_a_card;
    info_.drafters = kDrafters;
    info_.passes = kPasses;
    info_.limits = &limits;
    info_.int8_products = kInt8Products;
    info_.kv_forms = kForms;
    info_.media = true;
    info_.options = kOptions;
  }
  const FamilyInfo& info() const override { return info_; }
  std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const override { return qwen_vision::media_units(ask, *info().settings->media.image); }
  bool takes(const CheckpointFacts& c) const override {   // the wrapper's type, or a text-only export's
    std::string_view t = c.model_type;
    if (t.ends_with("_text")) t.remove_suffix(5);
    return t == desc_.model_type;
  }
  CrossingAsk crossings(const CopyAsk& ask, uint32_t cards) const override {
    return ask_of(desc_, crossings_of(desc_, ask.requests, mqb::speculation::wants_head(ask.drafter), cards));
  }
  FamilyCard::Memory plan(const CheckpointFacts& c, const CopyAsk& ask, uint32_t rank, uint32_t cards) const override {
    check_ask(*this, ask, rank, cards);
    return least(model_of(c, ask, cards), rank);
  }
  std::shared_ptr<mqb::speculation::Taps> beside(const CheckpointFacts& c, const CopyAsk& ask, uint32_t rank, uint32_t cards,
                                            mqb::prefill::Room& room) const override {
    const Model m = model_of(c, ask, cards);
    room = qwen4::room_of(m, 0);
    const uint32_t hidden = m.desc.hidden, rows = cards > 1 ? q4_tp_card(m.desc, rank).vocab : m.desc.vocab;
    const auto* const some = &mqb::speculation::kNoMemory;
    return std::make_shared<mqb::speculation::PlannedTaps>(mqb::speculation::PlannedTaps::Facts{
        .rows = {.layers = ask.taps.layers, .slots = uint32_t(ask.taps.layers.size()), .hidden = hidden},
        .here = m.taps && rank == 0,
        .step_rows = m.tap_rows(),
        .embedding = {.table = {.data = some, .K = hidden, .N = m.desc.vocab}, .host = true},
        .head = {.exact = {.data = some, .scales = some, .K = hidden, .N = rows, .bits = 8},
                 .first = rank * rows, .rows = rows, .vocab = m.desc.vocab, .vocab_used = m.desc.vocab_used},
        .landings = crossings(ask, cards).landings, .max_len = ask.max_len, .requests = ask.requests,
        .first_len = first_len(m.desc, ask.max_len)});
  }
  AtWidth at_width(const CheckpointFacts& c, const CopyAsk& ask, std::span<const size_t> spare) const override {
    const Model m = model_of(c, ask, uint32_t(spare.size()));
    return qwen4::at_width(m, std::string(c.dir), room_of(m, spare), mqb::experts::host_available(), ask.chunk_rows);
  }
  HostTable host_table(const CheckpointFacts& c, const CopyAsk& ask, std::span<const size_t> spare) const override {
    const Model m = model_of(c, ask, uint32_t(spare.size()));
    return qwen4::host_table(m, std::string(c.dir), room_of(m, spare));
  }
  // The pool grows into the expert cache by whole segments, which begin behind a whole number of them.
  PoolGrowth pool_growth(const CopyAsk& ask, uint32_t cards) const override {
    if (desc_.dense()) return {};
    Qwen4ExpDesc d = desc_;
    d.kv8 = ask.kv == KvForm::Int8;
    const uint32_t step = pool_seg(d, cards > 1, mqb::speculation::wants_head(ask.drafter)).pages;
    const uint32_t start = mqb::experts::start_pages(ask.pool_pages, step, ask.requests, ask.max_len);
    return start ? PoolGrowth{.start = start, .step = step} : PoolGrowth{};
  }
  std::vector<std::unique_ptr<FamilyCard>> cards(std::span<l0::Context* const> ctx, const CheckpointFacts& c,
                                                 const CopyAsk& ask, std::span<const CardSeat> seats) const override {
    check_ask(*this, ask, 0, uint32_t(ctx.size()));
    const auto copy = Copy::on(ctx, c, ask, seats);
    std::vector<std::unique_ptr<FamilyCard>> out;
    for (size_t r = 0; r < ctx.size(); ++r) out.push_back(std::make_unique<Card>(*ctx[r], copy, seats[r]));
    return out;
  }

 private:
  // A card's bytes for its share: the least it takes and what the start has beside that.
  static std::array<size_t, kQ4TpCards> room_of(const Model& m, std::span<const size_t> spare) {
    std::array<size_t, kQ4TpCards> bytes{};
    for (uint32_t r = 0; r < spare.size(); ++r) {
      const FamilyCard::Memory a = least(m, r);
      bytes[r] = a.weights + a.kv + a.state + a.scratch + spare[r];
    }
    return bytes;
  }
  const Qwen4ExpDesc& desc_;
  FamilyInfo info_;
};
}  // namespace

const ModelFamily& qwen4() {
  static const Family family(kQwen4, kLimits, qwen4_moe());
  return family;
}
const ModelFamily& flash_next() {
  static const Family family(kFlashNext, kFlashNextLimits, qwen4exp());
  return family;
}

}  // namespace model::qwen4
