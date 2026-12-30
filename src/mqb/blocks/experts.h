#pragma once
// A prompt chunk's rows through a layer's experts, once for every model: the rows sorted by the experts they go to, and
// the products over them. A block holds launches: a model gives the names of its binaries, its shapes, its weights and
// buffers, and the list. What stands around the products (the activation, the experts' weighted sum) is the model's.
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

#include "mqb/blocks/recorder.h"

namespace mqb::blocks {

// How many rows and launches a chunk's sort can come to. Each expert's rows are padded to whole tiles, and the products
// take them in work items of at most `item` rows; a shared expert takes every row of the chunk behind the others'.
struct ExpertShape {
  uint32_t experts = 0, per_row = 0;   // per_row: the experts a row goes to
  uint32_t tile = 32, item = 64;
  bool shared = false;

  uint32_t tiles(uint32_t rows) const { return most(rows, tile); }
  uint32_t items(uint32_t rows) const { return most(rows, item); }

 private:
  uint32_t most(uint32_t rows, uint32_t unit) const {
    return (rows * per_row + experts * (unit - 1)) / unit + (shared ? (rows + unit - 1) / unit : 0);
  }
};

// What the sort leaves (kernels/experts/prompt_sort.cl states the layouts), on the card.
struct ExpertTable {
  void* counts = nullptr;   // scratch: u32 [blocks of the chunk's rows][experts]
  void* header = nullptr;   // the rows and tiles used, each expert's first tile
  void* tiles = nullptr;    // each tile's expert; null: no kernel of the model reads it
  void* rows = nullptr;     // the chunk's row behind each sorted row
  void* pairs = nullptr;    // the sorted row of each of a row's experts
  void* items = nullptr;    // the products' work items: u32 [items][4]
};

// Rows as int8 with their scales.
struct Int8Rows {
  void *rows = nullptr, *scales = nullptr;
};

// The sort: every block of rows counts its experts, one work-group makes the counts first rows, the blocks scatter.
struct ExpertSort {
  std::string binary{};
  // The entries' work-group: min(experts, 256). 0: the binary's own, only where the list itself sets the work-group a
  // binary is built for (prefill::Context::launch).
  uint32_t lanes = 128;
  uint32_t block = 64;    // the rows a work-group of the first and the last stage takes

  // `routes`: the chunk's route rows. `tiles`: the entries of ExpertTable::tiles (0: none kept); `items`: the work
  // items to write, the unused ones marked.
  void record(Recorder& to, const void* routes, const ExpertTable& t, uint32_t rows, uint32_t tiles, uint32_t items) const {
    const uint32_t blocks = (rows + block - 1) / block;
    to.run({binary, "experts_prompt_sort_hist", lanes, blocks}, args(routes, t.counts).num(rows));
    to.run({binary, "experts_prompt_sort_scan", lanes}, args(t.counts, t.header, t.tiles, t.rows, t.items).num(rows).num(tiles).num(items));
    to.run({binary, "experts_prompt_sort_scatter", lanes, blocks}, args(routes, t.counts, t.rows, t.pairs).num(rows));
  }
};

// A product of every expert's rows with that expert's matrix, a work-group a block of outputs and a work item.
struct ExpertProduct {
  std::string binary{};
  uint32_t lanes = 0;                 // the work-group; 0 as ExpertSort's
  uint32_t outputs = 0, columns = 0;  // the matrix's outputs and a work-group's share
  const void* weights = nullptr;   // the experts' matrices, or, in the binaries built for it, a table of their addresses
  const void* shared = nullptr;    // the shared expert's; null: its items are skipped
  bool host = false;               // the table names matrices in host memory

  // Over int4 matrices (kernels/experts/prompt_int4.cl): `in` holds the sorted rows. `more`: what a binary that takes
  // a neighbour's work in reads behind these.
  void record(Recorder& to, const void* items, const void* in, void* out, uint32_t groups,
              std::initializer_list<const void*> more = {}) const {
    to.run(at("experts_prompt_int4", groups), behind(args(items, in, weights, shared, out), more));
  }

  // The first product over int8 rows, the activation in its epilogue (kernels/experts/prompt_int8.cl): the chunk's rows are
  // read in place through the sort's row table. `out`: bf16 rows; `out_int8`: the same as int8 rows with their scales
  // (null: not written). `bf16_rows`: 0 none, 1 the shared expert's, 2 every row's.
  void first_int8(Recorder& to, const ExpertTable& t, const Int8Rows& in, void* out, const Int8Rows& out_int8,
                  uint32_t bf16_rows, uint32_t groups, std::initializer_list<const void*> more = {}) const {
    to.run(at("experts_prompt_int8_gate_up", groups), behind(args(t.items, in.rows, in.scales, weights, shared, out, out_int8.rows,
                                                   out_int8.scales, t.rows).num(bf16_rows), more));
  }
  // The second one over those int8 rows into bf16 rows.
  void second_int8(Recorder& to, const void* items, const Int8Rows& in, void* out, uint32_t groups) const {
    to.run(at("experts_prompt_int8_down", groups), args(items, in.rows, in.scales, weights, shared, out));
  }

 private:
  Binding at(const char* entry, uint32_t groups) const {
    return {.binary = binary, .entry = entry, .lanes = lanes, .x = outputs / columns, .y = groups, .host = host};
  }
  static ArgList behind(ArgList a, std::initializer_list<const void*> more) {
    for (const void* p : more) a.ptr(p);
    return a;
  }
};

}  // namespace mqb::blocks
