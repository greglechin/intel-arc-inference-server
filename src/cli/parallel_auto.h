#pragma once
// Decided before the load: the mode --parallel auto takes, for b70-serve and b70-decode alike, and from the checkpoint's
// config.json whether l0-int8 runs on the int8 context.
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>

#include "cli/card_memory.h"
#include "cli/pipeline_args.h"
#include "common/enum_reflect.h"
#include "model/settings.h"

namespace cli {

// --parallel auto, one rule for every model: two cards where two usable ones are there and the model runs on two, with one
// request as with several. The prompt pass, the KV cache, the asked context and the images have no part in it: tensor
// parallel runs them all, and its context is the longer one. The splits a model runs on are its settings' (`splits`).
struct ParallelChoice {
  Parallel mode;
  std::string why;
};
// `cards` usable ones (Hardware::cards), `no_peer` why more visible ones are not (Hardware::no_peer); `one_card_only`: an
// asked option that runs on one card alone, with its reason ("" none).
inline ParallelChoice choose_parallel(const model::Settings& m, uint32_t cards, uint32_t requests,
                                      const std::string& no_peer = "", const std::string& one_card_only = "") {
  const model::Split* const two = m.splits.find(2);
  if (m.splits.find(1) && !one_card_only.empty()) return {Parallel::One, one_card_only};
  if (!two) return {Parallel::One, std::string(m.name) + " runs on one card"};
  if (cards < 2) return {Parallel::One, no_peer.empty() ? "one card visible" : no_peer};
  if (cards == 4 && two->pairs_from != 0 && requests >= two->pairs_from)
    return {Parallel::ReplicaTp, "four cards: two pairs, every layer split over each pair's two"};
  return {Parallel::Tp, cards == 4 ? "every layer split over one pair of the four cards" : "every layer split over both cards"};
}
// Before a card is opened: refuses a mode as given that puts a copy on a number of cards the model does not run on.
inline void check_parallel(Parallel asked, const model::Settings& m) {
  if (asked == Parallel::Auto) return;
  const bool one = split_of(asked) == 1;
  if (m.splits.find(one ? 1 : 2)) return;
  throw std::runtime_error(std::format("--parallel {} puts a copy of the model on {} - {} runs on {}: use --parallel {}",
                                       common::enum_name(asked), one ? "one card" : "two cards", m.name,
                                       one ? "two cards" : "one card", one ? "tp" : "1"));
}
// The mode to run: the asked one, or auto's, said in one line.
inline Parallel resolve_parallel(Parallel asked, const model::Settings& m, uint32_t cards, uint32_t requests,
                                 const std::string& no_peer = "", const std::string& one_card_only = "") {
  if (asked == Parallel::Tp) require_not_four_for_tp(cards);   // as given: auto picks its own pair
  if (asked != Parallel::Auto) return asked;
  if (!m.splits.find(1) && cards < 2)
    throw std::runtime_error(std::string(m.name) + " runs on two cards (" + (no_peer.empty() ? "one card visible" : no_peer) +
                             ")");
  const ParallelChoice c = choose_parallel(m, cards, requests, no_peer, one_card_only);
  std::print(stderr, "parallel: auto -> {} ({})\n", common::enum_name(c.mode), c.why);
  return c.mode;
}

}  // namespace cli
