#include "model/muse15/family.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <string>

#include "model/ask_check.h"
#include "model/muse15/card.h"
#include "model/muse15/limits.h"
#include "model/muse15/media.h"
#include "model/muse15/prompt.h"
#include "model/muse15/tensors.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "mqb/speculation/planned_taps.h"

namespace model::muse {


const Family kFamily;

const FamilyInfo& Family::info() const {
  static constexpr std::array kPasses{PromptPass::L0, PromptPass::L0Int8};
  static constexpr std::array kInt8Products{Int8Products{.products = Dims::kInt8Linears}};
  static const FamilyInfo info{.name = kMuse15.name,
                               .settings = &kMuse15,
                               .vocab = muse15().vocab,
                               .vocab_used = muse15().vocab,
                               .trained_context = muse15().trained_max_len,
                               .requests_a_card = kMuse15.requests_a_card,
                               .drafters = kDrafters,
                               .passes = kPasses,
                               .limits = &kLimits,
                               .int8_products = kInt8Products,
                               .media = true};
  return info;
}
static constexpr Check kFits = fits(kMuse15, "src/model/muse15/config.jsonc", kLimits);
static_assert(kFits.ok, kFits.error);

bool Family::takes(const CheckpointFacts& checkpoint) const {
  return is_muse15_model_type(std::string(checkpoint.model_type));
}

static void pool_holds(uint32_t pages, uint32_t max_len) {
  if (pages < mqb::mnemosyne::kv_pages(max_len))
    throw std::invalid_argument("muse: a pool of " + std::to_string(pages) + " pages holds no request of " +
                                std::to_string(max_len) + " positions");
}

// The description config.json gives, held to the model this plug-in is written for.
static Muse15Desc description(const mqb::loader::Checkpoint& c) {
  const Muse15Desc d = muse15_desc(c.config());
  if (const std::string spec = c.dir() + "qat_quantization_spec.json"; std::filesystem::exists(spec))
    check_muse15_qat_spec(d, mqb::loader::read_json(spec));
  return d;
}

static Dims dims_of(const Muse15Desc& d, const CopyAsk& ask, uint32_t rank, uint32_t cards) {
  check_ask(kFamily, ask, rank, cards);
  const bool taps = !ask.taps.layers.empty();
  if (taps && (!std::ranges::equal(ask.taps.layers, kTaps) || ask.taps.window > kDflashRing))
    throw std::invalid_argument("muse: a drafter that reads other layers than 1, 13, 25, 37 and 49, or more than " +
                                std::to_string(kDflashRing) + " positions back");
  return {.d = d, .at = {rank, cards}, .requests = ask.requests, .max_len = ask.max_len,
          .int8_pass = ask.pass == PromptPass::L0Int8, .deterministic = ask.deterministic, .taps = taps,
          .trees = ask.draft_trees};
}

// The residual's all-reduce: a landing for each 16 rows of a step, one behind the other. Its counters are the reader's
// and the sender's at once.
CrossingAsk Family::crossings(const CopyAsk& ask, uint32_t cards) const {
  if (cards == 1) return {};
  const uint32_t halves = most_rows(lists(ask.requests, built(dims_of(muse15(), ask, 0, cards)))) / kHalf;
  static_assert(kHalf == kDflashM);
  return {.landings = {{.rows = halves * kHalf, .turns = 2, .row_bytes = size_t(muse15().hidden) * 4,
                        .counter_bytes = halves * tp_ctr_bytes(muse15().hidden)}}};
}

static FamilyCard::Memory memory_of(const Dims& s, size_t weights, uint32_t pages, const Built& built) {
  using mqb::blocks::Control;
  const Muse15Desc& d = s.d;
  const std::vector<ListRow> table = lists(s.requests, built);
  const size_t R = most_rows(table), H = d.hidden, C = kPrefillChunk;
  FamilyCard::Memory m;
  m.weights = weights;
  if (s.int8_pass) m.int8.push_back(Dims::kInt8Linears);
  m.state = size_t(s.requests) * d.sliding_before(d.layers) * 2 * kRing * s.ring_row();
  m.kv = pages * page_bytes(d, s.at.cards) + size_t(s.requests) * s.table_pages() * sizeof(uint32_t);

  // the decode lists' scratch and words
  const size_t part = std::max({size_t(2) * s.qkvg_n(), 4 * H, size_t(2) * s.inter(), size_t(4) * s.vocab()});
  m.scratch = R * (2 * H * 2 + s.inter() * 2 + part * 4 + 3 * s.q_n() * 2 + s.vocab() * 4 + s.argmax_groups() * 8 +
                   s.inter() / 256 * 4 + 4 * (H / 256) * 4) +
              s.q_heads() * size_t(std::max(kSlidingTgt, kFullTgt)) * kHalf * (d.head_dim * 4 + 8) +
              2 * sizeof(Control);
  if (has_trees(table)) m.scratch += kMostRows * sizeof(mqb::draft_tree::TreeRow);
  m.scratch += mqb::speculation::TappedSteps::bytes({.rows = tap_rows_of(s), .most = s.taps ? uint32_t(R) : 0});

  // the prompt pass's: a lane a chunk in flight, then what every lane reads
  size_t lane = s.requests * sizeof(Control) + C * 4 + C * H * 2 + C * s.inter() * 2 + C * 2 * s.inter() * 2 +
                3 * C * s.q_n() * 2;
  if (s.int8_pass) lane += C * s.inter() + C * 4 + C * (s.inter() / 256) * 4;
  lane += 2 * size_t(s.at.cards - 1) * C * H * 2;
  if (tp_sums_int8(s.at.cards, s.int8_pass)) lane += C * mqb::fiber::UbersMeerFiber::int8_row_bytes(d.hidden);
  m.scratch += prefill_lanes(s.at.cards) * lane + 2 * size_t(s.max_len) * s.kv_n() * 2 + size_t(65536) * 6 +
               s.requests * H * 2;
  if (!s.int8_pass) m.scratch += max_linear_kn(d, s.at.cards) * 2;
  m.scratch += mqb::speculation::TappedPrompts::bytes(Prompt::taps_of(s));
  return m;
}

FamilyCard::Memory plan(const Muse15Desc& d, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const CopyAsk& ask,
                        uint32_t rank, uint32_t cards) {
  const Dims s = dims_of(d, ask, rank, cards);
  Weights w;
  return memory_of(s, table_of(w, s, std::move(checkpoint)).bytes(mqb::loader::Place::Card), ask.pool_pages, built(s));
}

FamilyCard::Memory Family::plan(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank,
                                uint32_t cards) const {
  const auto files = mqb::loader::Checkpoint::open(checkpoint.dir);
  return muse::plan(description(*files), files, ask, rank, cards);
}

std::shared_ptr<mqb::speculation::Taps> Family::beside(const CheckpointFacts& checkpoint, const CopyAsk& ask, uint32_t rank, uint32_t cards,
                                                  mqb::prefill::Room& room) const {
  const Muse15Desc d = description(*mqb::loader::Checkpoint::open(checkpoint.dir));
  const Dims s = dims_of(d, ask, rank, cards);
  room = Prompt::room_of(s);
  const std::vector<ListRow> table = lists(s.requests, built(s));
  const auto* const some = &mqb::speculation::kNoMemory;
  const auto packed = [&](uint32_t N) {
    return mqb::speculation::Weight{.data = some, .scales = some, .offsets = some, .K = d.hidden, .N = N, .bits = 4, .group = d.group};
  };
  return std::make_shared<mqb::speculation::PlannedTaps>(mqb::speculation::PlannedTaps::Facts{
      .rows = tap_rows_of(s),
      .here = s.taps,
      .step_rows = most_rows(table),
      .embedding = {.table = packed(d.vocab)},
      .head = {.exact = packed(s.vocab()), .first = rank * s.vocab(), .rows = s.vocab(), .vocab = d.vocab, .vocab_used = d.vocab},
      .landings = crossings(ask, cards).landings, .max_len = ask.max_len, .requests = ask.requests});
}

// The lossless prompt pass keeps bf16 copies of weights in the memory of the pages above the start.
ModelFamily::PoolGrowth Family::pool_growth(const CopyAsk& ask, uint32_t) const {
  if (ask.pass == PromptPass::L0Int8) return {};
  return {.start = kPoolBase, .step = kPoolSeg};
}

std::vector<std::unique_ptr<Card>> shares(std::span<l0::Context* const> ctx, const Muse15Desc& d,
                                          const std::shared_ptr<const mqb::loader::Checkpoint>& checkpoint, const CopyAsk& ask,
                                          std::span<const CardSeat> seats) {
  const uint32_t N = uint32_t(seats.size());
  if (N == 0 || ctx.size() != N) throw std::invalid_argument("muse: a context a seat");
  // every card lends the pool the same pages, so each takes what the card with the least has left
  size_t spare = seats[0].spare_bytes;
  for (const CardSeat& s : seats) spare = std::min(spare, s.spare_bytes);
  const Built held = built(dims_of(d, ask, 0, N));
  std::vector<std::unique_ptr<Card>> out;
  for (uint32_t r = 0; r < N; ++r)
    out.push_back(std::make_unique<Card>(*ctx[r], dims_of(d, ask, r, N), checkpoint, ask.pool_pages, held, seats[r], spare));
  pool_holds(ask.pool_pages + out[0]->lends().pages, ask.max_len);
  return out;
}

std::unique_ptr<mqb::media_tower::Units> Family::media(const mqb::media_tower::Ask& ask) const { return media_units(ask, *kMuse15.media.image); }

std::vector<std::unique_ptr<FamilyCard>> Family::cards(std::span<l0::Context* const> ctx,
                                                       const CheckpointFacts& checkpoint, const CopyAsk& ask,
                                                       std::span<const CardSeat> seats) const {
  const auto files = mqb::loader::Checkpoint::open(checkpoint.dir);
  std::vector<std::unique_ptr<Card>> made = shares(ctx, description(*files), files, ask, seats);
  std::vector<mqb::loader::Table*> tables;
  for (const auto& c : made) tables.push_back(&c->to_load());
  mqb::loader::load(tables, ctx, {.name = std::string(info().name), .cache = std::string(ask.weights_cache)});
  for (const auto& c : made) c->loaded();
  return {std::make_move_iterator(made.begin()), std::make_move_iterator(made.end())};
}

}  // namespace model::muse
