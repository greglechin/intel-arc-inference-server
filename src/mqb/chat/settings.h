#pragma once
// What a model's chats are sampled with where a request names nothing, as its settings file states it
// (model/settings.h, "sampling").
#include <cstdint>
#include <optional>

#include "model/holders.h"

namespace mqb::chat {

// The built-in presence penalty of a sampled request that names none, against loops, with thinking off and on.
struct Presence {
  [[=model::Free{}]] double thinking_off = 0;
  [[=model::Free{}]] double thinking_on = 0;
  [[=model::Told{}]] bool card = false;   // the values are the model card's
};

// What the maker's release says of its answers outside its files, for a checkpoint without a generation_config.json:
// the id that ends one, and what a request that names nothing is sampled with.
struct Release {
  [[=model::Free{}]] uint32_t end_id = 0;
  [[=model::Free{}]] double temperature = 1;
  [[=model::Free{}]] double top_p = 1;
  [[=model::Free{}]] uint32_t top_k = 0;   // 0: every id
  [[=model::Free{}]] double min_p = 0;
};

struct Sampling {
  std::optional<Presence> presence{};   // none: no penalty
  std::optional<Release> release{};     // none: the checkpoint's own generation_config.json says it
};

}  // namespace mqb::chat
