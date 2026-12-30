#pragma once
// The weights' card memory with the driver's compression or without: the model's setting (model/settings.h) for the cards
// that share one copy of it. A program sets it once, before its first card allocation; every weight the loader places
// follows, a drafter's and an image tower's too.
#include <cstdint>
#include <cstdio>
#include <string>

#include "cli/pipeline_args.h"
#include "l0/memory.h"
#include "model/settings.h"

namespace cli {

// The cards that share one copy of the model under `mode`.
inline uint32_t split_of(Parallel mode) { return mode == Parallel::Tp || mode == Parallel::ReplicaTp ? 2 : 1; }

// The start's line.
inline std::string card_memory_line(bool compressed) {
  return compressed ? "card memory: with the driver's compression"
                    : "card memory: the weights without the driver's compression (they are quantised and do not shrink, "
                      "and a step reads them faster so), all other memory with it";
}

// Sets it for a run under `mode` and prints the line. A split the model's settings name no value for is refused.
inline void set_card_memory(const model::Settings& s, Parallel mode) {
  const bool on = s.memory.compression.at(split_of(mode)).on;
  l0::compress_weights(on);
  std::fprintf(stderr, "%s\n", card_memory_line(on).c_str());
}

}  // namespace cli
