#include "mqb/engine/copy_seats.h"

namespace mqb::engine {

CopySeats::CopySeats(std::span<l0::Context* const> ctx) : ctx_(ctx.begin(), ctx.end()) {}

std::vector<model::CardSeat> CopySeats::add(const model::CrossingAsk& ask, uint32_t limit) {
  const uint32_t n = cards();
  std::vector<model::CardSeat> seats(n);
  for (uint32_t r = 0; r < n; ++r) seats[r].rank = r, seats[r].cards = n;
  if (n == 1 || (ask.landings.empty() && ask.events == 0)) return seats;
  auto part = std::make_unique<Part>();
  if (!ask.landings.empty()) {
    for (const model::LandingAsk& a : ask.landings)
      part->boxes.push_back({"", a.rows, size_t(a.rows) * a.turns * a.row_bytes, a.counter_bytes, a.own_bytes});
    part->mail = std::make_unique<fiber::UbersMeerFiber::Mailbox>(std::span<l0::Context* const>(ctx_), part->boxes);
    part->mail->set_rounds(limit);
    part->landings.resize(n);
    for (uint32_t r = 0; r < n; ++r) {
      for (uint32_t b = 0; b < part->boxes.size(); ++b) {
        const fiber::UbersMeerFiber::Mailbox::Ends e = part->mail->at(r, b);
        part->landings[r].push_back(
            {e.out, e.in, e.send_ctr, e.take_ctr, e.own, e.state, ask.landings[b].rows, e.limit});
      }
      seats[r].landings = part->landings[r];
    }
  }
  if (ask.events != 0) {
    const std::vector<const l0::Context*> seen(ctx_.begin(), ctx_.end());
    part->events = std::make_unique<l0::SyncEventPool>(*ctx_[0], seen, ask.events);
    for (uint32_t i = 0; i < ask.events; ++i) part->handles.push_back(part->events->handle(i));
    for (uint32_t r = 0; r < n; ++r) seats[r].events = part->handles;
  }
  parts_.push_back(std::move(part));
  // every part's failure words in one list a card
  reports_.clear();
  for (uint32_t r = 0; r < 2 * n; ++r) {
    auto list = std::make_unique<l0::CmdList>(l0::CmdList::regular(*ctx_[r / 2]));
    for (const auto& p : parts_)
      if (p->mail) p->mail->report(*list, r / 2);
    list->close();
    reports_.push_back(std::move(list));
  }
  return seats;
}

void CopySeats::reset_events() {
  for (const auto& p : parts_)
    for (uint32_t i = 0; i < p->handles.size(); ++i) p->events->host_reset(i);
}

void CopySeats::release_events() noexcept {
  for (const auto& p : parts_)
    for (uint32_t i = 0; i < p->handles.size(); ++i) {
      try {
        p->events->host_signal(i);
      } catch (...) {   // a lost card: its lists do not wait any more
      }
    }
}

ze_command_list_handle_t CopySeats::report(uint32_t card, bool held) const {
  const size_t at = size_t(card) * 2 + held;
  return at < reports_.size() ? reports_[at]->handle() : nullptr;
}

std::optional<std::string> CopySeats::failed(uint32_t card) const {
  for (const auto& p : parts_)
    if (p->mail)
      if (const auto f = p->mail->failed(card)) return f->what();
  return std::nullopt;
}

void CopySeats::zero() {
  for (const auto& p : parts_)
    if (p->mail) p->mail->zero();
}

}  // namespace mqb::engine
