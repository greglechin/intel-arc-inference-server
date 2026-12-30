#pragma once
// How a model serves the routed experts that do not all lie on its cards, as its settings file states it
// (src/model/<model>/config.jsonc, "experts"). How many experts there are and what they take is the checkpoint's, how
// many of them a card holds follows from the memory a start leaves: neither stands here.
#include <cstdint>
#include <string_view>

#include "common/enum_reflect.h"
#include "common/jsonc_reflect.h"
#include "model/holders.h"

namespace mqb::experts {

// Card memory that holds experts while nobody else uses it (mqb/experts/lend.h).
enum class Memory {
  Prompt [[=common::Name("prompt")]],       // the prompt pass's scratch, between prompts
  Requests [[=common::Name("requests")]],   // the buffers of requests nobody uses
  Pool [[=common::Name("pool")]],           // the K/V pool's segments, until the pool grows into them
};

// How the experts in host memory are computed. The names are --host-experts' spellings, what each does as its refusal
// lists it.
enum class HostMode {
  Auto [[=common::Name("auto", "picked per step from a startup measurement")]],
  Gpu [[=common::Name("gpu", "read over PCIe into the card")]],
  Cpu [[=common::Name("cpu", "computed on the CPU")]],
};

// The buffers a prompt's next layers are read into (mqb/experts/ahead.h).
inline constexpr uint32_t kAheadBuffers = 2;

struct Settings {
  [[=model::Rule{}]] common::jsonc::List<Memory, 3> lend;
  [[=model::Rule{}]] uint32_t ahead;    // the buffers of the read ahead
  [[=model::Rule{}]] HostMode host;     // where no flag says it
  // from so many prompt rows on a chunk (one card) or the chunks in flight together (several) copy the experts they
  // miss to the card ahead of their layers; below it the card reads them in host memory
  [[=model::Free{}]] uint32_t copy_from_rows;
  // how much of a layer's experts is copied between two crossings of the cards, MiB
  [[=model::Rule{}, =common::jsonc::Range{1, 1024}]] uint32_t copy_piece_mb;
  constexpr bool lends(Memory m) const {
    for (const Memory x : lend)
      if (x == m) return true;
    return false;
  }
  constexpr std::string_view refusal() const {
    for (size_t i = 1; i < lend.size(); ++i)
      for (size_t j = 0; j < i; ++j)
        if (lend[i] == lend[j]) return "lends the same memory twice";
    return "";
  }
};

// What a plug-in is built for.
struct Built {
  uint32_t ahead = 0;   // the buffers of its read ahead; 0: its experts all lie on the cards
  bool cpu = false;     // the CPU computes experts of its form (mqb/experts/cpu)
};
// The first field of `s` that asks for what the plug-in is not built for, or "".
constexpr std::string_view not_built(const Settings& s, const Built& b) {
  if (s.ahead != b.ahead) return "ahead";
  if (s.host != HostMode::Gpu && !b.cpu) return "host";
  return "";
}

}  // namespace mqb::experts
