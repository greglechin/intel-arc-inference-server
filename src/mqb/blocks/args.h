#pragma once
// A launch whose arguments are a list made as it is recorded: a block's kernels take further arguments in some of
// their builds (a cache's scales, a table of pages, the positions of image rows, every further request's buffers), so the
// count is not the entry's alone. `kernel` and `launch` are mqb/blocks/launch.h's pair.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "mqb/blocks/launch.h"

namespace mqb::blocks {

// A pointer into card memory, or a number of 4, 8 or 16 bytes by value.
struct Arg {
  const void* at = nullptr;
  std::array<uint64_t, 2> number{};
  uint32_t bytes = 0;   // of the number; 0: the pointer
};

// The list over sixteen requests, which gives each its buffers, takes 72.
inline constexpr size_t kMostArgs = 80;

template <class Kernel, class Launch>
void run_list(Kernel&& kernel, Launch&& launch, const Binding& b, std::span<const Arg> args) {
  if (args.size() > kMostArgs) throw std::logic_error("blocks::run_list: more arguments than a launch holds");
  l0::Kernel& k = bound(kernel, b);
  std::array<Value, kMostArgs> values{};
  for (uint32_t i = 0; i < args.size(); ++i) {
    const Arg& a = args[i];
    values[i] = a.bytes ? Value{a.number.data(), a.bytes} : Value{&a.at, sizeof(a.at)};
    k.arg_bytes(i, values[i].at, values[i].bytes);
  }
  append(launch, k, b.x, b.y, b.z, std::span<const Value>(values.data(), args.size()));
}

// A list of arguments as it grows.
struct ArgList {
  std::array<Arg, kMostArgs> a;
  size_t n = 0;
  ArgList& ptr(const void* p) {
    a.at(n++) = Arg{p, {}, 0};
    return *this;
  }
  ArgList& num(uint32_t v) { return number({v, 0}, 4); }
  ArgList& num64(uint64_t v) { return number({v, 0}, 8); }
  ArgList& num128(const std::array<uint64_t, 2>& v) { return number(v, 16); }
  ArgList& more(std::span<const Arg> x) {
    for (const Arg& v : x) a.at(n++) = v;
    return *this;
  }
  std::span<const Arg> all() const { return {a.data(), n}; }

 private:
  ArgList& number(const std::array<uint64_t, 2>& v, uint32_t bytes) {   // little-endian: the low bytes are the value
    a.at(n++) = Arg{nullptr, v, bytes};
    return *this;
  }
};
// A list that opens with these pointers.
ArgList args(const auto&... p) {
  ArgList a;
  (a.ptr(p), ...);
  return a;
}

}  // namespace mqb::blocks
