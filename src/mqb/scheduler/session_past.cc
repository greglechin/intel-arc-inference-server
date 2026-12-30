#include "mqb/scheduler/session_past.h"

#include <utility>

namespace mqb::scheduler {

std::span<const uint32_t> SessionPast::after(std::span<const uint32_t> text) {
  std::optional<speculation::SessionStore::Answer> answer = store_.take();
  const size_t asked = std::exchange(asked_at_, text.size());
  // `a` was asked for the first a.step ids of the text: what stands behind them there, and how much of it the text took
  const auto along = [&](const speculation::SessionStore::Answer& a) -> size_t {
    if (a.step >= text.size()) return 0;
    const std::span<const uint32_t> since = text.subspan(a.step);
    return size_t(std::ranges::mismatch(since, a.ids).in1 - since.begin());
  };
  const auto follows = [&](const speculation::SessionStore::Answer& a) {
    return a.step < text.size() && text.size() - a.step < a.ids.size() && along(a) == text.size() - a.step;
  };
  if (offered_ != 0 && run_) {
    const size_t went = std::min(offered_, text.size() - std::min(text.size(), offered_at_));
    const size_t took = std::min(went, along(*run_) - std::min(along(*run_), offered_at_ - size_t(run_->step)));
    drafted += went;
    accepted += took;
  }
  offered_ = 0;
  const bool goes_on = run_ && follows(*run_);
  if (!goes_on) {
    run_.reset();
    ahead_ = false;
    if (answer && answer->step == asked && follows(*answer)) run_ = std::move(answer);
    entries += run_.has_value();
  }
  const auto boundary = std::find_if(text.rbegin(), text.rbegin() + std::ptrdiff_t(std::min<size_t>(64, text.size())),
                                     [](uint32_t id) { return id >= berghain::PromptLookup::kBoundaryFloor; });
  store_.submit(text.last(size_t(boundary - text.rbegin())), text.size());
  if (!run_) return {};
  const size_t at = text.size() - run_->step;
  if (!ahead_ && at >= run_->ids.size() / 2) {
    store_.read_ahead(uint64_t(run_->position) + run_->ids.size());
    ahead_ = true;
  }
  offered_at_ = text.size();
  offered_ = run_->ids.size() - at;
  return std::span<const uint32_t>(run_->ids).subspan(at);
}

}  // namespace mqb::scheduler
