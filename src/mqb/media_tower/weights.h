#pragma once
// A tower's weights are a table of the loader (mqb/loader/line.h), a line a buffer, over the checkpoint that holds the
// tower beside a text model. What every tower's table does alike stands here: which of the checkpoint's tensors are the
// tower's, the forms its launches read, and the loading onto its card; and the offsets of its scratch.
#include <array>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>

#include "l0/context.h"
#include "mqb/loader/checkpoint.h"
#include "mqb/loader/line.h"
#include "mqb/loader/table.h"

namespace mqb::media_tower {

inline constexpr loader::Way kAsStored[] = {{.in = loader::Encoding::Plain, .out = loader::Form::Raw}};
inline constexpr loader::Way kWidened[] = {{.in = loader::Encoding::Plain, .out = loader::Form::F32, .making = loader::Making::Widen}};
inline constexpr loader::Way kTurned[] = {{.in = loader::Encoding::Plain, .out = loader::Form::Bf16Turned}};

// A linear's widths as linear_prompt_bf16 takes them: K a multiple of 32, N a multiple of 256.
constexpr uint32_t pad_k(uint32_t v) { return (v + 31) / 32 * 32; }
constexpr uint32_t pad_n(uint32_t v) { return (v + 255) / 256 * 256; }

constexpr loader::Dims vector_of(uint32_t n) { return {.K = n, .N = {1}}; }
// The linears `n` behind one another as one product reads them: [pad_k(K)][pad_n(their outputs)], zeros in the padding.
constexpr loader::Dims turned(uint32_t K, std::array<uint32_t, 6> n) {
  uint32_t outputs = 0;
  for (const uint32_t one : n) outputs += one;
  return {.K = K, .N = n, .pad_to = pad_n(outputs), .pad_k = pad_k(K)};
}

// The offsets of an allocation's parts, 256 bytes aligned (linear_prompt_bf16 wants 64).
struct Cut {
  size_t off = 0;
  size_t take(size_t bytes) {
    const size_t at = off;
    off += (bytes + 255) / 256 * 256;
    return at;
  }
};

// An empty table over the tensors that start with one of `prefixes`, all of them below "model.", which their names in the
// table are without; every other tensor is the text model's or another tower's. `checkpoint` null: sizes alone.
loader::Table table_over(std::shared_ptr<const loader::Checkpoint> checkpoint, std::initializer_list<std::string_view> prefixes);
// The table's slots filled on `card`; `name`: as the load's report names it.
void fill(loader::Table& table, l0::Context& card, std::string_view name);

}  // namespace mqb::media_tower
