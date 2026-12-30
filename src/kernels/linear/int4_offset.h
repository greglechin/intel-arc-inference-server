#pragma once
// The kernels of a few activation rows times a packed 4-bit weight (groups of 256 inputs with a scale and an offset
// each, linear/rows_int4_offset.cl), and times a dense bf16 one: which binary a row count and a shape take.
#include <filesystem>
#include <string>

#include "kernels/kernels.h"

namespace kernels::linear {

inline constexpr const char* kPacked4Entry = "linear_rows_int4_offset";
inline constexpr const char* kDenseRowsVariant = "linear_rows_int4_offset";   // its binary holds both entries
inline constexpr const char* kDenseRowsEntry = "linear_rows_bf16";
inline constexpr unsigned kDenseRows = 16;                        // the most rows a launch of it

// `three`: the inputs summed in 3 parts a sub-group column, else in 4. `paired`: two column tiles a sub-group.
inline std::string packed4_variant(unsigned rows, bool three, bool paired) {
  const std::string name = kPacked4Entry;
  if (three) return name + (rows <= 8 ? "_KS3_M8" : rows <= 16 ? "_KS3_M16" : "_KS3_M32");
  if (rows <= 16) return rows <= 8 ? name + "_M8" : name;
  return name + "_KS4_M32" + (paired ? "_C2" : "");
}
// The most rows a launch takes: 32 where the build holds those binaries, each row's bits those of the 16-row launch at
// the same split of the inputs.
inline unsigned packed4_rows() {
  static const bool wide = std::filesystem::exists(path(packed4_variant(32, true, false))) &&
                           std::filesystem::exists(path(packed4_variant(32, false, false)));
  return wide ? 32 : 16;
}
// Whether `rows` rows into N outputs have a paired form.
inline bool packed4_pairs(unsigned rows, unsigned N, bool three) {
  static const bool held = std::filesystem::exists(path(packed4_variant(32, false, true)));
  return held && rows > 16 && !three && N % 32 == 0;
}

}  // namespace kernels::linear
