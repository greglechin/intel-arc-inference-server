#pragma once
// A packed fractional 4-bit linear (common/fq4.h) as the loader lays it out for the kernels, for their tests.
#include <cstdint>
#include <vector>

#include "common/fq4.h"
#include "mqb/loader/pack.h"

struct PackedFq4 {
  std::vector<uint32_t> codes;            // [K/8][N]
  std::vector<uint16_t> scale, offset;    // f16 [K/256][N]
  size_t bytes() const { return codes.size() * 4 + (scale.size() + offset.size()) * 2; }
};
inline PackedFq4 packed_fq4(const common::Fq4Packed& w) {
  using namespace mqb::loader;
  const Way way{.in = Encoding::Fq4, .out = Form::Fq4Columns};
  const Source of{.data = w.codes, .scale = reinterpret_cast<const uint8_t*>(w.scale),
                  .offset = reinterpret_cast<const uint8_t*>(w.offset), .K = w.K, .N = w.N};
  std::vector<Row> rows(w.N);
  for (uint32_t n = 0; n < w.N; ++n) rows[n] = {0, n};
  PackedFq4 out{std::vector<uint32_t>(size_t(w.K / 8) * w.N), std::vector<uint16_t>(size_t(w.K / 256) * w.N),
                std::vector<uint16_t>(size_t(w.K / 256) * w.N)};
  packer_of(way).pack({.way = way, .parts = {&of, 1}, .rows = rows, .K = w.K}, 0, w.K / 256,
                      {reinterpret_cast<uint8_t*>(out.codes.data()), reinterpret_cast<uint8_t*>(out.scale.data()),
                       reinterpret_cast<uint8_t*>(out.offset.data())});
  return out;
}
