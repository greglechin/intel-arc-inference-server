#pragma once
// One launch of a block (src/mqb/blocks/): which binary and entry, its work-group and grid, then the arguments in the
// kernel's order. `kernel(binary, entry)` gives an l0::Kernel&, `launch(kernel, x, y)` appends it to the list: both are
// the model's (mqb::blocks::KernelSet and mqb::blocks::Launch are such a pair), so a block knows no list, waits for nothing and
// names no model. A `launch(kernel, x, y, values)` is given the arguments as well: a list that runs launches side by side
// checks by them that these share no buffer. A launch over three grid dimensions needs one that takes the third too.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "l0/kernel.h"

namespace mqb::blocks {

struct Binding {
  std::string binary{};
  const char* entry = nullptr;
  // The work-group the binary is built for. 0: its own, only where `launch` itself sets that (prefill::Context::launch).
  uint32_t lanes = 0;
  uint32_t x = 1, y = 1, z = 1;
  bool host = false;   // it reads host memory by addresses it finds in the card's (l0::Kernel::indirect_host)
};

// The kernel of `b` with its work-group set.
template <class Kernel>
l0::Kernel& bound(Kernel&& kernel, const Binding& b) {
  l0::Kernel& k = kernel(b.binary, b.entry);
  if (b.lanes) k.group_size(b.lanes);
  if (b.host) k.indirect_host();
  return k;
}

// A pointer into card memory, or a number by value.
template <class T>
void argument(l0::Kernel& k, uint32_t i, const T& v) {
  if constexpr (std::is_convertible_v<const T&, const void*>) k.arg_ptr(i, v);
  else k.arg(i, v);
}

struct Value {
  const void* at = nullptr;   // the argument itself, a pointer's too
  size_t bytes = 0;
};

// `k`, its arguments set, over the grid, by the call the model's `launch` takes.
template <class Launch>
void append(Launch&& launch, l0::Kernel& k, uint32_t x, uint32_t y, uint32_t z, std::span<const Value> values) {
  if constexpr (std::is_invocable_v<Launch&, l0::Kernel&, uint32_t, uint32_t, uint32_t, std::span<const Value>>) {
    launch(k, x, y, z, values);
  } else if constexpr (std::is_invocable_v<Launch&, l0::Kernel&, uint32_t, uint32_t, uint32_t>) {
    launch(k, x, y, z);
  } else {
    if (z != 1) throw std::logic_error("blocks: a launch has a third grid dimension, the list's call takes two");
    if constexpr (std::is_invocable_v<Launch&, l0::Kernel&, uint32_t, uint32_t, std::span<const Value>>) launch(k, x, y, values);
    else launch(k, x, y);
  }
}

template <class Kernel, class Launch, class... Args>
void run(Kernel&& kernel, Launch&& launch, const Binding& b, const Args&... args) {
  l0::Kernel& k = bound(kernel, b);
  uint32_t i = 0;
  (argument(k, i++, args), ...);
  const std::array<Value, sizeof...(Args)> values{Value{&args, sizeof(args)}...};
  append(launch, k, b.x, b.y, b.z, values);
}

inline constexpr uint32_t round_up(uint32_t v, uint32_t to) { return (v + to - 1) / to * to; }

}  // namespace mqb::blocks
