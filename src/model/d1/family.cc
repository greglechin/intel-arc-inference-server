#include "model/d1/family.h"

#include <array>
#include <string>

#include "mqb/loader/snapshot.h"
#include "model/ask_check.h"
#include "model/d1/audio.h"
#include "model/d1/card.h"
#include "model/d1/decide.h"
#include "model/d1/limits.h"
#include "model/d1/routes.h"
#include "model/d1/lfm3.h"

namespace model::d1 {

const Family kFamily;

inline constexpr Check kFits = fits(kD1, "src/model/d1/config.jsonc", kLimits);
static_assert(kFits.ok, kFits.error);

const FamilyInfo& Family::info() const {
  static constexpr std::array kPasses{PromptPass::L0, PromptPass::L0Int8};
  static constexpr std::array kInt8Products{Int8Products{.products = Card::kInt8Linears}};
  static const FamilyInfo info{.name = kD1.name,
                               .settings = &kD1,
                               .vocab = 128000,
                               .vocab_used = 128000,
                               .trained_context = kRunRows,
                               .requests_a_card = kD1.requests_a_card,
                               .passes = kPasses,
                               .limits = &kLimits,
                               .int8_products = kInt8Products,
                               .media = true,
                               .writes = false,
                               .chat = false};
  return info;
}

bool Family::takes(const CheckpointFacts& checkpoint) const { return is_lfm3_model_type(std::string(checkpoint.model_type)); }

FamilyCard::Memory Family::plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank, uint32_t cards) const {
  check_ask(*this, ask, rank, cards);
  return Card::plan(lfm3_desc(mqb::loader::read_json(std::string(checkpoint.dir) + "config.json")),
                    ask.pass == PromptPass::L0Int8, ask.chunk_rows);
}

std::vector<std::unique_ptr<FamilyCard>> Family::cards(std::span<l0::Context* const> ctx, const CheckpointFacts& checkpoint,
                                                       const CopyAsk& ask, std::span<const CardSeat> seats) const {
  for (const CardSeat& seat : seats) check_ask(*this, ask, seat.rank, seat.cards);
  std::vector<std::unique_ptr<FamilyCard>> out;
  out.push_back(std::make_unique<Card>(*ctx[0], std::string(checkpoint.dir), ask.pass == PromptPass::L0Int8, ask.chunk_rows,
                                       ask.requests));
  return out;
}

std::unique_ptr<mqb::media_tower::Units> Family::media(const mqb::media_tower::Ask& ask) const {
  return media_units(ask, *kD1.media.audio, kMaxRequestAudioSeconds);
}

std::unique_ptr<Routes> Family::routes(const CheckpointFacts& checkpoint, std::span<mqb::media_tower::Units* const>) const {
  return make_routes(std::string(checkpoint.dir));
}

}  // namespace model::d1
