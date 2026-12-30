#pragma once
// What a model's prompt units keep on the host from call to call, one form for every model.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/prefill/call.h"

namespace mqb::prefill {

// Host memory a call stages in (ids, words, image rows): kept, and made larger where a call needs more. It is taken in
// PromptUnits::begin, where no list of the card reads it.
class HostStage {
 public:
  template <class T>
  T* take(l0::Context& ctx, size_t n) {
    if (const size_t bytes = std::max<size_t>(n * sizeof(T), 64); !mem_ || mem_->size() < bytes)
      mem_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, bytes);
    return mem_->as<T>();
  }
  // Null before the first take().
  template <class T>
  T* as() const { return mem_ ? mem_->as<T>() : nullptr; }

 private:
  std::unique_ptr<l0::Mem> mem_;
};

// What a model notes of a request whose prompt ended in the last call that held it (where, and whatever else its head
// reads), until the head is asked for.
template <class At = uint32_t>
class Ends {
 public:
  explicit Ends(uint32_t requests) : at_(requests) {}
  // PromptUnits::begin: the requests of the call have none.
  void begin(std::span<const Run> runs) {
    for (const Run& r : runs) at_.at(r.request).reset();
  }
  void put(uint32_t request, At at) { at_.at(request) = std::move(at); }
  At take(uint32_t request) {
    if (!at_.at(request)) throw std::logic_error(std::format("xmx: request {} has no prompt that just ended", request));
    return *std::exchange(at_[request], std::nullopt);
  }

 private:
  std::vector<std::optional<At>> at_;
};

}  // namespace mqb::prefill
