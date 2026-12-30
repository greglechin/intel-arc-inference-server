#pragma once
// XMXCaesar: how a prompt is read. One prompt pass for every model and number of cards: a call's rows are cut into
// chunks and parts (cut.h), the chunks walk the exchange between the cards (UbersMeerFiber) with the model's units
// (units.h), snapshot points are kept on the way, and a stopped or failed walk leaves its requests marked.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/prefill/call.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/ids.h"
#include "mqb/prefill/units.h"

namespace mqb::prefill {

// The copy of the model a prompt is read on, as its conductor gives it.
class Copy {
 public:
  virtual ~Copy() = default;
  virtual uint32_t cards() const = 0;
  virtual PromptUnits& units(uint32_t card) = 0;
  // The exchange between the cards over their prompt lists, and those lists.
  virtual fiber::UbersMeerFiber::Exchange& exchange() = 0;
  virtual fiber::UbersMeerFiber::Lists& lists() = 0;
  // Where a request stands, a request's positions, and its pages up to `to`, noted as written (throws where the pool
  // has none).
  virtual uint32_t pos(uint32_t request) const = 0;
  virtual uint32_t max_len() const = 0;
  // What its ids are read from, and the image rows and positions a request was given (null: none).
  virtual Embedding embedding() const = 0;
  virtual const media_tower::Placed* media(uint32_t request) const = 0;
  virtual void reserve(uint32_t request, uint32_t to) = 0;
  // A request's committed rows into its state and what waits for a submission, before a call reads either.
  virtual void flush(uint32_t request) = 0;
  // A block drafter's window of prompt rows (0: no drafter takes taps). reset_taps(): a request's drafter memory is
  // emptied, before a call that leaves rows out of it. record_taps(): the drafters' launches on `card`'s prompt list
  // for `request`'s staged rows [pos, pos + n); `snap` (0: none): a snapshot point at their end, what the drafter
  // overwrites behind it is kept aside for the state. Nothing is waited for.
  virtual uint32_t window() const = 0;
  virtual void reset_taps(uint32_t request) = 0;
  virtual void record_taps(uint32_t card, uint32_t request, uint32_t pos, uint32_t n, uint32_t snap,
                           const PromptUnits::Staged& staged) = 0;
  // The saves of the snapshot points of the rows recorded so far have started, or will not come: what the drafters keep
  // aside for them is free.
  virtual void points_over() {}
  // The first id of `request` from the cards' candidates, once every card's head commands have ended.
  virtual uint32_t joined_head(uint32_t request) = 0;
  // A save that still reads these bytes of `card`'s memory has ended when this returns: an image of a request's state
  // is written again only then.
  virtual void image_free(uint32_t card, void* base, size_t bytes) = 0;
  // A request stands at a snapshot point and Call::stored is called next. `image` false: the walk ended there and the
  // save reads the state where it lives, so whatever writes that state next waits for the save: a step by itself, a
  // further walk of the call through stored_wait.
  virtual void storing(uint32_t request, bool image) = 0;
  virtual void stored_wait(uint32_t request) = 0;
  // A request whose state a failed call took: it is reset before it is read again.
  virtual void lose(uint32_t request) = 0;
  // A call's bound, and what a copy does whose lists passed it (the cards are restarted before the next call).
  virtual uint64_t timeout_ns() const = 0;
  [[noreturn]] virtual void fail(const std::string& what) = 0;
};

class XMXCaesar {
 public:
  using Split = std::function<fiber::UbersMeerFiber(uint32_t rows, uint32_t chunks)>;
  XMXCaesar(Copy& copy, Cut cut, Split split, Pass pass);
  ~XMXCaesar();

  const Facts& facts() const;
  // What is wrong with a whole prompt and its images (ids.h); empty where it is read. Any thread may ask at any time.
  std::string refused(std::span<const uint32_t> prompt, const media_tower::Placed* media) const;
  // A prompt that waits for its turn and will be read from `from` on (PromptUnits::expect).
  std::shared_ptr<void> expect(std::span<const uint32_t> prompt, uint32_t from);
  // One call. Refused (std::invalid_argument, nothing taken) where refused() names a reason.
  Read read(const Call& call);
  // The first id of a request whose prompt ended in the last call that held it.
  uint32_t head(uint32_t request);
  // The calls a start makes before the first prompt. A chunk whose rows are split between the cards launches kernels at
  // row counts no whole chunk takes, and the first launch of a kernel in a process is slow (a first split chunk stood
  // still for up to 0.5 s). So, each the shortest there is: a split chunk, two in flight, and one that holds rows of two
  // requests. None where the settings split nothing.
  struct WarmCall {
    uint32_t requests = 1, rows = 0;   // the call's rows, start_share of each request
  };
  std::vector<WarmCall> warm_calls() const;
  // One of them, on requests nobody uses, each at its first position, their first ids read too. The caller resets them.
  void warm(std::span<const uint32_t> requests, uint32_t rows);
  // A test's stop inside the next call's walk.
  void stop_next(const fiber::UbersMeerFiber::WalkStop& stop);
  // The last call's plan, for tests and profiles.
  const Plan& last_plan() const;

 private:
  struct State;
  std::unique_ptr<State> s_;
};

}  // namespace mqb::prefill
