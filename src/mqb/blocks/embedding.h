#pragma once
// The embedding, once for every model: a row of the table for each id, bf16 [rows][hidden]. A block holds launches: a
// model gives the name of its binary (the hidden width, the vocabulary and a step's rows are built in), the table, the
// rows and the two calls of mqb/blocks/launch.h.
#include <cstdint>
#include <string>

#include "mqb/blocks/launch.h"

namespace mqb::blocks {

struct Embedding {
  static constexpr uint32_t kLanes = 256;

  // A step's rows: the ids are read from the list's words when it runs (mqb::blocks::Control's field the binary is built
  // for), which is why a list is recorded once. `table`: any table of rows of the binary's width (the model's
  // embedding, or hidden rows gathered by index). kernels/embedding/step.cl.
  template <class Kernel, class Launch>
  static void step(Kernel&& kernel, Launch&& launch, const std::string& binary, const void* words, const void* table,
                   void* to, uint32_t rows) {
    run(kernel, launch, Binding{binary, "embedding_step", kLanes, 1, rows}, words, table, to);
  }

  // A prompt's rows: `ids` u32 [rows], known when the chunk is recorded.
  template <class Kernel, class Launch>
  static void prompt(Kernel&& kernel, Launch&& launch, const std::string& binary, const uint32_t* ids,
                     const void* table, void* to, uint32_t rows) {
    run(kernel, launch, Binding{binary, "embedding_prompt", 0, 1, rows}, ids, table, to, rows);
  }

  // The rows of a table in packed 4-bit codes (Matrix::Form::Packed4, a group's scale and offset beside them), for a
  // step's ids or a prompt's: `ids` is where the first lies. `build`: the binary, its entry and its work-group.
  template <class Kernel, class Launch>
  static void packed4(Kernel&& kernel, Launch&& launch, const Binding& build, const void* ids, const void* codes,
                      const void* scales, const void* offsets, void* to, uint32_t rows) {
    run(kernel, launch, Binding{build.binary, build.entry, build.lanes, 1, rows}, ids, codes, scales, offsets, to);
  }
};

}  // namespace mqb::blocks
