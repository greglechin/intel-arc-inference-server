#include "model/qwen4/copy.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "model/flash_next/ngram/table.h"
#include "model/qwen4/expert_forms.h"
#include "model/qwen4/load.h"
#include "model/qwen4/units.h"

namespace model::qwen4 {

namespace {
// Whether two copies' host tables are the same bytes: of one checkpoint, on as many cards, the rows in one place.
bool same_tables(const Copy& a, const Copy& b, const l0::Context& card) {
  return a.dir == b.dir && a.model.cards == b.model.cards && b.ctx[0]->handle() == card.handle() &&
         a.model.options.rows_on_drive == b.model.options.rows_on_drive;
}
// Whether `a` would settle as `b` did: the same plan with at least the room `b` had.
bool same_plan(const Copy& a, const Copy& b) {
  const Qwen4ExpDesc &x = a.model.desc, &y = b.model.desc;
  for (uint32_t r = 0; r < a.model.cards; ++r)
    if (a.room[r] < b.room[r]) return false;
  return a.model.max_len == b.model.max_len && a.model.head == b.model.head &&
         a.model.tap_rows() == b.model.tap_rows() && x.seqs == y.seqs && x.pool_pages == y.pool_pages &&
         x.kv8 == y.kv8 && x.pf_int8 == y.pf_int8 && x.mrope == y.mrope &&
         a.model.options.host_experts == b.model.options.host_experts &&
         a.model.options.prompt_rows == b.model.options.prompt_rows;
}
}  // namespace

Q4LoadedModel Copy::load(std::span<l0::Context* const> cards, std::span<const CardSeat> seats,
                                 std::span<const std::shared_ptr<const Copy>> alive) {
  Model& m = model;
  for (uint32_t r = 0; r < m.cards; ++r) {
    const FamilyCard::Memory a = least(m, r);
    room[r] = a.weights + a.kv + a.state + a.scratch + seats[r].spare_bytes;
  }
  const Copy* share = nullptr;
  bool planned = false;
  for (const auto& c : alive) {
    if (planned || !same_tables(*this, *c, *cards[0])) continue;
    share = c.get();
    planned = same_plan(*this, *c);
  }
  settled = planned ? share->settled : settle(m, dir, room, mqb::experts::host_available(), share != nullptr);
  const Settled& s = settled;
  LoadAsk ask{.desc = m.desc, .placement = m.placement, .max_len = first_len(m.desc, m.max_len), .head = m.head,
              .prompt_rows = s.prompt_rows, .rows_on_drive = m.options.rows_on_drive, .weights_cache = m.options.weights_cache};
  if (s.tier) ask.tier = *s.tier;
  if (s.tier1) ask.tier1 = *s.tier1;
  Q4LoadedModel out = qwen4::load(cards, dir, ask, share ? &share->loaded : nullptr);
  out.mixer_slab_bytes = s.mixer_slabs;
  out.hc_slab_bytes = s.residual_slabs;
  m.desc.pool_seg = s.pool_segment;
  m.desc.pool_borrow = s.pool_borrow;
  out.desc = m.desc;
  return out;
}

std::shared_ptr<Copy> Copy::on(std::span<l0::Context* const> cards, const CheckpointFacts& checkpoint,
                               const CopyAsk& ask, std::span<const CardSeat> seats) {
  static std::mutex mu;
  static std::vector<std::weak_ptr<const Copy>> known;
  const std::lock_guard loading(mu);   // a copy waits for the tables of the one before it
  std::vector<std::shared_ptr<const Copy>> alive;
  for (const auto& w : known)
    if (auto c = w.lock()) alive.push_back(std::move(c));
  auto copy = std::make_shared<Copy>(cards, checkpoint, ask, seats, alive);
  known.assign(alive.begin(), alive.end());
  known.push_back(copy);
  return copy;
}

Copy::Copy(std::span<l0::Context* const> cards, const CheckpointFacts& checkpoint, const CopyAsk& ask,
           std::span<const CardSeat> seats, std::span<const std::shared_ptr<const Copy>> alive)
    : model(model_of(checkpoint, ask, uint32_t(cards.size()))), dir(checkpoint.dir), loaded(load(cards, seats, alive)),
      ctx(cards.begin(), cards.end()) {
  if (loaded.ple_reader) {
    rows.resize(ask.requests);
    const std::vector<const l0::Context*> all(ctx.begin(), ctx.end());
    for (Rows& r : rows) {
      r.stage = std::make_unique<Q4PleStage>(*ctx[0], *loaded.ple_reader, loaded.desc, model.request_rows());
      r.ready = std::make_unique<l0::SyncEvent>(*ctx[0], all);
    }
    prompt_rows = std::make_unique<flash_next::PromptRows>(ctx, loaded.desc, lanes_of(model), loaded.pf_rows,
                                                           parts_of(ask.requests));
  }
  // The lists that hand experts off to the CPU are built where every layer's form has one that computes it there.
  using mqb::experts::HostMode;
  std::vector<const mqb::experts::Part*> parts;
  for (const Q4DevicePart& p : loaded.parts) parts.push_back(&p.experts);
  if (const HostMode mode = model.options.host_experts;
      mode != HostMode::Gpu && std::ranges::any_of(parts, [](const mqb::experts::Part* p) { return p->in_host(); })) {
    const mqb::blocks::ExpertWidths w{.hidden = parts[0]->shape.hidden, .inter = parts[0]->shape.inter};
    const mqb::experts::cpu::Expert* expert = nullptr;
    for (uint32_t l = 0; l < loaded.desc.layers && (l == 0 || expert); ++l) expert = expert_format(loaded.desc, l).on_cpu(w);
    for (uint32_t q = 0; expert && q < ask.requests; ++q)
      host_experts.push_back(
          std::make_unique<mqb::experts::Host>(ctx, parts, *expert, mode, q ? host_experts[0].get() : nullptr));
  }
  if (!host_experts.empty()) model.lists = table_of(model, ask, true);
}

void Copy::begin(uint32_t request, uint32_t pos, const uint32_t* ids, uint32_t n, std::span<const uint8_t> parent) {
  Rows& r = rows[request];
  r.ready->host_reset();
  r.begun = true;
  r.stage->begin(pos, ids, n, parent);
}

void Copy::end(uint32_t request, Q4PleStage::Clock::time_point until) {
  Rows& r = rows[request];
  if (!std::exchange(r.begun, false)) return;
  try {
    r.stage->finish(until);
  } catch (...) {
    r.ready->host_signal();
    throw;
  }
  r.ready->host_signal();
}

void Copy::give_up(uint32_t request) noexcept {
  try {
    end(request, Q4PleStage::Clock::now() + Q4PleStage::kLimit);
  } catch (...) {   // the call that failed throws its own error
  }
}

}  // namespace model::qwen4
