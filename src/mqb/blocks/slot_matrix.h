#pragma once
// A slot the loader filled, as the blocks take it.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "common/enum_reflect.h"
#include "mqb/blocks/linear.h"
#include "mqb/loader/line.h"

namespace mqb::blocks {

// `slices`: an int4 or int8 weight's partial sums an output.
inline Matrix matrix(const loader::Slot& s, uint32_t slices = 1) {
  using Out = loader::Form;
  using In = Matrix::Form;
  Matrix m{.K = s.K, .N = s.N, .data = s.ptr(), .scales = s.scales()};
  switch (s.way.out) {
    case Out::Columns: m.form = In::Int4, m.slices = slices, m.layout = s.way.bits == 8 ? 4 : 0; return m;
    case Out::Tiles: m.form = In::Int4, m.slices = slices, m.layout = 1; return m;
    case Out::Int8Rows: m.form = In::Int8; return m;
    case Out::Bf16Tiles: m.form = In::Bf16; return m;
    case Out::FpTiles:
      if (s.way.fp != common::ExpertFpFormat::Mxfp8) break;
      m.form = In::Fp8;
      return m;
    default: break;
  }
  throw std::logic_error("a slot of " + std::string(common::enum_name(s.way.out)) + " holds no linear");
}

// Row `row` of a slot of a layer's norm weights, fp32 [rows][columns].
inline void* norm_row(const loader::Slot& norms, uint32_t columns, uint32_t row) {
  return norms.as<float>() + size_t(row) * columns;
}

}  // namespace mqb::blocks
