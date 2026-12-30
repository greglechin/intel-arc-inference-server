#pragma once
// A test engine's KV page pool that never refuses: every place may hold its whole length, and no page is shared. It
// only counts the pages the scheduler took for each place, so the engine answers the pool calls of
// server::BatchEngineIface. Any thread may ask.
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <numeric>
#include <vector>

struct NeverFullPool {
  uint32_t held(uint32_t s) const {
    const std::lock_guard lock(mu_);
    return s < taken_.size() ? taken_[s] : 0;
  }
  uint32_t held() const {
    const std::lock_guard lock(mu_);
    return std::accumulate(taken_.begin(), taken_.end(), 0u);
  }
  void take(uint32_t s, uint32_t upto, uint32_t block) {
    const std::lock_guard lock(mu_);
    if (taken_.size() <= s) taken_.resize(s + 1, 0);
    taken_[s] = std::max(taken_[s], (upto + block - 1) / block);
  }
  // the place keeps the pages of positions [0, upto) only; drop(s): none
  void keep(uint32_t s, uint32_t upto, uint32_t block) {
    const std::lock_guard lock(mu_);
    if (s < taken_.size()) taken_[s] = std::min(taken_[s], (upto + block - 1) / block);
  }
  void drop(uint32_t s) { keep(s, 0, 1); }

 private:
  mutable std::mutex mu_;
  std::vector<uint32_t> taken_;   // the pages a place holds
};
