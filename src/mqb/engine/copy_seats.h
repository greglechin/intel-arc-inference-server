#pragma once
// Where each card of a copy sits and how its decode lists reach the other cards: the landings and events a part
// asked for (the model, a kind of drafter), laid out by UbersMeerFiber's mailbox. The conductor resets the events
// before a submission, reads every card's failure words behind it and starts the crossings from zero once the cards
// are idle after a failed call. One card has no crossing: every call is a no-op there.
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/sync_event.h"
#include "model/model_family.h"
#include "mqb/fiber/ubers_meer_mailbox.h"

namespace mqb::engine {

class CopySeats {
 public:
  explicit CopySeats(std::span<l0::Context* const> ctx);
  uint32_t cards() const { return uint32_t(ctx_.size()); }
  // The crossings of one part, laid out between the cards while they are idle: each card's ends, in rank order.
  // They live until the copy ends. `limit`: the rounds a reader polls before it gives up (0: the kernels' own).
  std::vector<model::CardSeat> add(const model::CrossingAsk& ask, uint32_t limit = 0);

  // Before a submission: the events no list has signalled yet.
  void reset_events();
  // A call failed: lists that wait on an event go on.
  void release_events() noexcept;
  // The list that copies card `card`'s failure words to the host, last in each of its submissions (null: none).
  // `held`: the one of a submission that waits behind another on the card's queue, which holds its own: a list
  // is on a queue once at a time.
  ze_command_list_handle_t report(uint32_t card, bool held = false) const;
  // Card `card`'s first failure of a crossing, as the last report read it.
  std::optional<std::string> failed(uint32_t card) const;
  // Every card idle: the landings, the counters and the failure words start from zero.
  void zero();

 private:
  struct Part {
    std::unique_ptr<fiber::UbersMeerFiber::Mailbox> mail;
    std::vector<fiber::UbersMeerFiber::Box> boxes;
    std::vector<std::vector<model::CardSeat::Landing>> landings;   // by card
    std::unique_ptr<l0::SyncEventPool> events;
    std::vector<void*> handles;
  };
  std::vector<l0::Context*> ctx_;
  std::vector<std::unique_ptr<Part>> parts_;
  std::vector<std::unique_ptr<l0::CmdList>> reports_;   // two a card: a submission's, a held one's
};

}  // namespace mqb::engine
