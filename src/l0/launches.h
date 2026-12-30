#pragma once
// What one recorded list launches, for a profile: a timestamp event a launch and what the launch was. A list that is
// handed one (CmdList::profile) fills it at every launch, whoever appends it; the events observe only, so the list
// runs the same commands in the same order as without them.
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/event.h"

namespace l0 {
class Kernel;

class Launches {
 public:
  explicit Launches(Context& ctx) : ctx_(ctx) {}
  Launches(const Launches&) = delete("the recorded list signals its events; pass it by reference");
  Launches& operator=(const Launches&) = delete("the recorded list signals its events; pass it by reference");

  // The layer of the launches from here on; kNone: they belong to no layer.
  static constexpr uint32_t kNone = UINT32_MAX;
  void layer(uint32_t l) { layer_ = l; }
  // The next launch, of `k`: the event it signals.
  Event& add(const Kernel& k);

  size_t size() const { return labels_.size(); }
  // One a launch in the list's order: "L<layer> <kernel> <binary>", "-- <kernel> <binary>" outside the layers.
  std::span<const std::string> labels() const { return labels_; }
  // Before every run of the list, and only while it does not run.
  void reset();
  // An immediate list's: the launches so far are forgotten, their events taken again; only while none of them runs.
  void clear();
  // Launch i's own time on the card in the list's last run, once that has ended.
  double us(size_t i) const { return events_.at(i).duration_us(); }
  // ... and when it ran, by the card's own timer.
  Event::Span span(size_t i) const { return events_.at(i).span_us(); }

 private:
  static constexpr uint32_t kPool = 1024;
  Context& ctx_;
  std::vector<std::unique_ptr<EventPool>> pools_;   // one after the other, as many as the list's launches fill
  std::vector<Event> events_;                       // they go before their pools; as many or more than labels
  std::vector<std::string> labels_;
  uint32_t layer_ = kNone;
};
}  // namespace l0
