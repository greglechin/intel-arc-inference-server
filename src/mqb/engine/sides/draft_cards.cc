#include "mqb/engine/sides/draft_cards.h"

namespace mqb::engine {

namespace {
// A submission's functions as the conductor asks them. They are copied: a held submission's stay valid until its
// end, as the component promises.
Conductor::Lists lists_of(const speculation::Submission& s) {
  return [lists = s.lists](uint32_t card, std::vector<ze_command_list_handle_t>& out) {
    std::vector<l0::CmdList*> l;
    lists(card, l);
    for (l0::CmdList* x : l) out.push_back(x->handle());
  };
}
Conductor::Found found_of(const speculation::Submission& s) {
  return [found = s.found](uint32_t card) { return found(card); };
}
}  // namespace

void DraftCards::run(const speculation::Submission& s) { c_.call(s.requests, lists_of(s), "a draft", found_of(s), s.ahead); }

void DraftCards::hold(const speculation::Submission& s) { c_.hold(s.requests, lists_of(s), found_of(s)); }

void DraftCards::retap() {
  c_.idle();
  for (uint32_t r = 0; r < c_.cards(); ++r) c_.card(r).retap();
}

void DraftCards::saved(uint32_t card, const void* base, size_t bytes) {
  (void)card;   // the copier knows the reads of every card by their memory
  c_.copier().staging(const_cast<void*>(base), bytes);
}

std::vector<model::CardSeat> DraftCards::crossings(const model::CrossingAsk& ask) {
  c_.idle();
  return c_.seats().add(ask);
}

}  // namespace mqb::engine
