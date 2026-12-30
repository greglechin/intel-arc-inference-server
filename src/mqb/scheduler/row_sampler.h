#pragma once
// How a request that samples - or is held to a mask, a grammar or a penalty - picks its ids from the rows of a step
// (mqb::berghain::Sampler): the keyed draw of mqb/speculation/spec_accept.h at each row's position, so its text is the same whatever
// was drafted and whatever runs beside it.
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "mqb/berghain/round.h"
#include "mqb/speculation/spec_accept.h"
#include "server/deps.h"

namespace mqb::scheduler {

class RowSampler final : public berghain::Sampler {
 public:
  // `s` outlives the sampler and may change between two steps (its seen ids, its grammar's state).
  RowSampler(const server::Sampling& s, uint32_t vocab_used) : s_(s), key_(speculation::noise_key(s)), vocab_used_(vocab_used) {}
  // Before a step: its first row stands at `pos` and reads `pending`; none: what stands there is counted among the ids
  // `s` has seen, or was never written by the request (a prompt's last id).
  void at(uint32_t pos, std::optional<uint32_t> pending) {
    pos_ = pos;
    tail_.clear();
    if (pending) tail_.push_back(*pending);
  }
  uint64_t key() const { return key_; }
  // What a drafter samples at for this request; 0: it drafts the likeliest ids, for a request that takes the best id its
  // rules allow.
  float temperature() const { return s_.greedy || s_.top_k == 1 ? 0.f : speculation::dflash_temperature(s_); }

  std::optional<uint32_t> draw(const berghain::Row& best) override {
    const uint32_t c = uint32_t(best.ids.size());
    if (best.logits.size() != c || !speculation::top_rows_usable(s_, c)) return std::nullopt;
    const std::optional<speculation::FilteredProbs> f =
        speculation::filter_top_penalised({best.ids.data(), best.logits.data(), c, c}, 0, vocab_used_, s_, tail_);
    if (!f) return std::nullopt;
    return next(speculation::draw(*f, {key_, pos_}));
  }
  uint32_t draw_whole(std::span<const float> logits) override {
    return next(speculation::draw(speculation::filter_probs(logits.data(), vocab_used_, s_, tail_), {key_, pos_}));
  }

 private:
  uint32_t next(uint32_t id) {
    tail_.push_back(id);
    ++pos_;
    return id;
  }
  const server::Sampling& s_;
  uint64_t key_;
  uint32_t vocab_used_, pos_ = 0;
  std::vector<uint32_t> tail_;   // the ids of the step before the next row
};

}  // namespace mqb::scheduler
