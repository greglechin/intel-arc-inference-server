#include "mqb/engine/sides/prompt_copy.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mqb/speculation/speculation_engine.h"

namespace mqb::engine {

PromptCopy::PromptCopy(Conductor& conductor, std::span<l0::Context* const> ctx,
                       std::span<model::FamilyCard* const> shares, speculation::SpeculationEngine* drafters,
                       const Shape& shape)
    : c_(conductor), drafters_(drafters), shape_(shape) {
  if (ctx.size() != c_.cards() || shares.size() != c_.cards())
    throw std::invalid_argument("mqb: a prompt copy takes one context and one share a card");
  lists_ = std::make_unique<fiber::UbersMeerImmediateLists>(std::vector<l0::Context*>(ctx.begin(), ctx.end()), shape.waits);
  for (uint32_t r = 0; r < c_.cards(); ++r) {
    cards_.push_back(std::make_unique<Card>(*ctx[r], shares[r]->prompt_grouped()));
    Card& c = *cards_.back();
    c.units = &shares[r]->prompt_units({&c.compute, &c.copy});
    lists_->bind(r, &c.compute, &c.copy);
  }
  const mqb::prefill::PromptUnits::Crossings x = cards_[0]->units->crossings();
  const fiber::UbersMeerFiber::Shape s{c_.cards(), std::max(shape.lanes, 1u), x.points, x.groups, shape.joined};
  exchange_ = std::make_unique<fiber::UbersMeerFiber::Exchange>(
      s, *lists_, [this](uint32_t card, uint32_t lane, uint32_t buffer) { return cards_[card]->units->buffer(lane, buffer); });
}

mqb::prefill::Read PromptCopy::read(mqb::prefill::XMXCaesar& prompt, const mqb::prefill::Call& call) {
  for (const auto& c : cards_)
    if (c->launches) {
      c->compute.host_synchronize();
      c->launches->clear();
    }
  std::vector<uint32_t> from;
  for (const mqb::prefill::Run& r : call.runs) from.push_back(c_.pos(r.request));
  const mqb::prefill::Read out = prompt.read(call);
  for (size_t k = 0; !out.lost && k < call.runs.size(); ++k) c_.prompted(call.runs[k].request, from[k] + out.rows[k]);
  return out;
}

void PromptCopy::profile(bool on) {
  c_.idle();
  for (uint32_t r = 0; r < c_.cards(); ++r) {
    Card& c = *cards_[r];
    c.compute.host_synchronize();
    c.launches = on ? std::make_unique<l0::Launches>(c_.card(r).context()) : nullptr;
    c.compute.profile(c.launches.get());
  }
}

void PromptCopy::reserve(uint32_t request, uint32_t to) {
  if (c_.pool().pages_total() == 0) return;   // a model without K/V rows
  if (!c_.take_pages(request, to))
    throw mqb::prefill::Refused(mqb::prefill::Refused::By::Pages, request,
                       "the KV pool has no pages for the prompt's " + std::to_string(to) + " positions now");
  c_.pool().wrote(request, to);
  c_.copier().state_wait(request);   // a save of its state that still runs reads what the call rewrites
  for (uint32_t r = 0; r < c_.cards(); ++r) c_.card(r).sync_tables();
}

uint32_t PromptCopy::window() const {
  uint32_t w = 0;
  for (uint32_t s = 0; drafters_ && s < drafters_->sources(); ++s)
    if (drafters_->loaded(s)) w = std::max(w, drafters_->facts(s).window);
  return w;
}

void PromptCopy::reset_taps(uint32_t request) {
  if (drafters_) drafters_->reset(request);
}

void PromptCopy::points_over() {
  if (drafters_) drafters_->points_over();
}

void PromptCopy::record_taps(uint32_t card, uint32_t request, uint32_t pos, uint32_t n, uint32_t snap,
                             const mqb::prefill::PromptUnits::Staged& staged) {
  if (!drafters_) return;
  drafters_->record_prompt(card, {request, staged.rows, pos, n, snap != 0}, cards_.at(card)->compute, staged.scratch,
                           staged.scratch_bytes);
}

void PromptCopy::image_free(uint32_t card, void* base, size_t bytes) {
  (void)card;   // the copier knows the reads of every card by their memory
  c_.copier().staging(base, bytes);
}

}  // namespace mqb::engine
