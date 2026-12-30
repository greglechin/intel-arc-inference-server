#pragma once
// The tables of a copy's cards filled: the files read once, every buffer packed straight into pinned memory on many
// threads and sent to its card on a thread a card (docs/13-loader.md).
#include <cstddef>
#include <functional>
#include <span>
#include <string>

#include "l0/context.h"
#include "mqb/loader/table.h"

namespace mqb::loader {

struct Options {
  std::string name;                         // the model's, for the report
  size_t host_bytes = size_t(8) << 30;      // the tensors read and not yet given back; a quarter of the free memory at most
  std::string cache{};                      // --weights-cache: the folder; empty: off
  // Each item of a line that has several, its first plane's bytes as they go to card `card`; from any thread.
  std::function<void(uint32_t card, const Fill&, uint32_t item, std::span<const uint8_t>)> item{};
};
struct Loaded {
  double seconds = 0;
  std::string lines;                        // the report, which is also printed
};
// `cards` in rank order over one checkpoint, closed; `ctx[r]` is card r's. Every plane that has no place yet is
// allocated. Throws on the first error, naming the folder and the tensor. B70_LOAD_HASH=1: a sum of what each card then
// holds, read back.
Loaded load(std::span<Table* const> cards, std::span<l0::Context* const> ctx, const Options& options);

// Memory for every plane that has no place yet: before the load, where the lists that read it are recorded first.
void allocate(Table& card, l0::Context& ctx);

}  // namespace mqb::loader
