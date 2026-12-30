#pragma once
// A linear's weight a test or a probe fills by hand, and its view for the linear layer's block (mqb/blocks/linear.h).
#include <memory>

#include "l0/memory.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/weights.h"

namespace mqb::blocks {

struct HandWeight {
  l0::Mem mem;
  std::unique_ptr<l0::Mem> scales;   // layout 0's and int8's own
  GemvShape shape;
  WeightKind kind;
};

inline Matrix matrix(const HandWeight& w) {
  using Form = Matrix::Form;
  return {.form = w.kind == WeightKind::Int4 ? Form::Int4 : w.kind == WeightKind::Int8 ? Form::Int8 : Form::Bf16,
          .K = w.shape.K, .N = w.shape.N, .data = w.mem.ptr(), .scales = w.scales ? w.scales->ptr() : nullptr,
          .slices = w.shape.S, .layout = w.shape.layout};
}

}  // namespace mqb::blocks
