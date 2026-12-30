#pragma once
// One encoding of a file into one form of a card, for any linear and any part of it: the functions the table names and
// the process calls. A packer writes whole units of its form, each at bytes of its own, so stripes of one buffer are
// packed on any threads to the same bytes.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "mqb/loader/line.h"

namespace mqb::loader {

// One part's tensors of one item, as they lie in the file.
struct Source {
  const uint8_t* data = nullptr;    // rows, codes or words
  const uint8_t* scale = nullptr;
  const uint8_t* offset = nullptr;  // Fq4
  uint32_t K = 0, N = 0;            // the tensor's
  uint32_t group = 64;              // Gptq: the inputs of a scale, 64 or 128
  uint32_t step = 1;                // the rows of a tensor that holds two parts' in turns lie this far apart
  uint32_t elem = 2;                // Raw: an element's bytes
  float outer = 1;                  // ExpertFp: the matrix's scale
};
struct Row {   // an output of the buffer: a part's row
  static constexpr uint32_t kZero = UINT32_MAX;
  uint32_t part, row;
};
struct Job {
  Way way{};
  std::span<const Source> parts;
  std::span<const Row> rows;        // N of them
  uint32_t k0 = 0, K = 0;           // the inputs [k0, k0 + K) of the parts'

  uint32_t N() const { return uint32_t(rows.size()); }
};
using Planes = std::array<size_t, 3>;
struct Packer {
  Encoding in{};
  Making making{};
  Form out{};
  int version = 1;   // in the cache's key: raised by the change that alters a byte
  Planes (*bytes)(const Way&, uint32_t K, uint32_t N, uint32_t elem) = nullptr;
  uint32_t (*units)(uint32_t K, uint32_t N) = nullptr;   // the whole is this many units, each plane cut evenly
  uint32_t k_step = 1, n_step = 1;                       // K and N are multiples of these
  // Units [u0, u1), each plane's bytes from unit u0 on at `to`.
  void (*pack)(const Job&, uint32_t u0, uint32_t u1, const std::array<uint8_t*, 3>& to) = nullptr;
};
// The packer of a way; throws std::logic_error where there is none.
const Packer& packer_of(const Way& way);
// Coarse2 of a packed int8 head (tiles and row scales): units [u0, u1) of 16 outputs.
size_t coarse_bytes(uint32_t K, uint32_t N);
void coarse(const int8_t* tiles, const float* scales, uint32_t K, uint32_t N, uint32_t u0, uint32_t u1, uint8_t* to);

}  // namespace mqb::loader
