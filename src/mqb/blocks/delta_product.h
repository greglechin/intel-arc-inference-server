#pragma once
// A gated delta net whose token is several key-value updates of a head's state (kernels/delta/product.cl), for any rows of any
// requests: a step's, a draft tree's and a prompt chunk's take the same launches. The products around it are the linear
// layer's.
#include <cstddef>
#include <cstdint>
#include <string>

#include "mqb/blocks/launch.h"

namespace mqb::blocks {

struct DeltaProduct {
  uint32_t heads = 0, keys = 0, values = 0, updates = 0;   // on this card; a key's width, a value's, a token's updates

  uint32_t channels() const { return heads * (keys + updates * (keys + values)); }   // of the convolution
  uint32_t outputs() const { return channels() + heads * values; }                   // q || keys || values || gate
  uint32_t gates() const { return heads * (1 + updates); }                           // decay || beta
  uint32_t out() const { return heads * values; }
  // Bytes: a request's state and the three rows its next one reads; a row's convolution input, its keys and values, its gates.
  size_t state_bytes() const { return size_t(heads) * values * keys * 4; }
  size_t kept_bytes() const { return size_t(3) * channels() * 2; }
  size_t raw_row() const { return size_t(channels()) * 2; }
  size_t mixed_row() const { return size_t(heads) * (keys + updates * (keys + values)) * 2; }
  size_t gate_row() const { return size_t(heads) * 16; }

  // The rows' own memory, which what a request keeps of them is made from.
  struct Rows {
    void *raw = nullptr, *mixed = nullptr, *gates = nullptr;
  };
  struct Memory {
    void *state = nullptr, *kept = nullptr;   // [requests] each
  };

  // The rows' queries, keys, values and gates. `words`: mqb::blocks::RowWords a row.
  template <class Kernel, class Launch>
  void rows(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* y, const void* gates, const void* weights,
            const Memory& m, const Rows& r) const {
    run(kernel, launch, at("delta_product_rows", keys, heads, n), words, y, gates, weights, m.kept, r.raw, r.mixed, r.gates);
  }
  // Up to `n` runs of rows through their requests' states: `runs` u32 [n][4]: the first row, how many, the request, whether the
  // state is written. `path`: null, or the rows of each run that are taken. `out`: null where nobody reads the rows.
  template <class Kernel, class Launch>
  void walk(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* runs, const void* path, const Memory& m,
            const Rows& r, void* out) const {
    run(kernel, launch, at("delta_product_scan", values * 4, heads, n), words, runs, path, r.mixed, r.gates, m.state, out);
  }
  // The three rows each run's request reads next, behind walk().
  template <class Kernel, class Launch>
  void keep(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* runs, const void* path, const Memory& m,
            const Rows& r) const {
    run(kernel, launch, at("delta_product_tail", 256, (channels() + 255) / 256, n), words, runs, path, r.raw, m.kept);
  }
  // The gate and the norm: bf16 [n][out()].
  template <class Kernel, class Launch>
  void gate(Kernel&& kernel, Launch&& launch, uint32_t n, const void* walked, const void* y, const void* weights, void* to) const {
    run(kernel, launch, at("delta_product_out", values, heads, n), walked, y, weights, to);
  }

 private:
  Binding at(const char* entry, uint32_t lanes, uint32_t x, uint32_t y) const {
    return {"delta_product_H" + std::to_string(heads) + "_KD" + std::to_string(keys) + "_VD" + std::to_string(values) + "_U" +
                std::to_string(updates), entry, lanes, x, y};
  }
};

}  // namespace mqb::blocks
