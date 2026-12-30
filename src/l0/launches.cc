#include "l0/launches.h"

#include "l0/kernel.h"

namespace l0 {
Event& Launches::add(const Kernel& k) {
  if (labels_.size() == events_.size()) {
    const uint32_t at = uint32_t(events_.size() % kPool);
    if (at == 0) pools_.push_back(std::make_unique<EventPool>(ctx_, kPool));
    events_.emplace_back(*pools_.back(), at);
  }
  labels_.push_back((layer_ == kNone ? "--" : "L" + std::to_string(layer_)) + " " + k.name() + " " + k.binary());
  return events_[labels_.size() - 1];
}

void Launches::reset() {
  for (Event& e : events_) e.reset();
}

void Launches::clear() {
  reset();
  labels_.clear();
  layer_ = kNone;
}
}  // namespace l0
