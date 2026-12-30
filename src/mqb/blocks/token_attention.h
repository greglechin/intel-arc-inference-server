#pragma once
// Attention over the best 2,048 positions a row's own index scores, a key a position (kernels/sparse_attention/tokens.cl), for
// any rows of any requests over the pool's pages. The products around it are the linear layer's.
#include <cstddef>
#include <cstdint>

#include "mqb/blocks/launch.h"

namespace mqb::blocks {

struct TokenAttention {
  static constexpr uint32_t kHeads = 16, kDim = 256, kIndexHeads = 4, kIndexDim = 128, kTop = 2048;
  static constexpr uint32_t kProducts = (kHeads + 2) * kDim;   // q || k || v
  static constexpr uint32_t kKeyProducts = 144;                // the key || the head weights || unread
  static constexpr uint32_t kGroup = 16;                       // the rows of one request that are scored at once: a run (row_lists.h)
  static constexpr uint32_t kSlice = 4096;                     // the positions scores are laid out in steps of
  static constexpr size_t kListRow = (kTop + 16) * 4, kHistRow = 3 * 2048 * 4;
  bool bf16 = false;   // K and V are kept as bf16 rows, else as E4M3 with a scale for 128

  // A position's bytes in the pool: K and V, their scales.
  size_t kv_row() const { return size_t(2) * kDim * (bf16 ? 2 : 1); }
  size_t scales_row() const { return bf16 ? 0 : 4; }
  struct Cache {
    void *kv = nullptr, *kv_scales = nullptr, *keys = nullptr, *key_scales = nullptr;
  };
  // What the rows ask: bf16 [rows][16][256], bf16 [rows][4][128], fp32 [rows][4].
  struct Asked {
    void *q = nullptr, *index_q = nullptr, *index_w = nullptr;
  };
  // For a turn of rows: scores fp32 [turn][stride], histograms and counts, and every row's list.
  struct Room {
    void *scores = nullptr, *hist = nullptr, *counts = nullptr, *lists = nullptr;
  };
  static size_t counts_row(uint32_t stride) { return size_t(stride / kSlice) * 8; }

  // `y`, `kw`, `iq`: the products' fp32 rows; iq null: the rows ask nothing, `to` is empty.
  template <class Kernel, class Launch>
  void store(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* words, const void* pages, const void* y, const void* kw,
             const void* iq, const void* key_norm, const Cache& c, const Asked& to) const {
    run(kernel, launch, at("sparse_attention_tokens_store", 1, rows), words, pages, y, kw, iq, key_norm, c.kv, c.kv_scales, c.keys, c.key_scales, to.q,
        to.index_q, to.index_w);
  }
  // `rows` rows from the turn's first one on (every pointer there): `groups` u32 [n][2], up to kGroup rows of one request each,
  // counted from it. `stride`: the positions a row of scores has room for.
  template <class Kernel, class Launch>
  void choose(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* words, const void* pages, const void* groups, uint32_t n,
              const Asked& a, const Cache& c, const Room& r, uint32_t stride) const {
    run(kernel, launch, at("sparse_attention_tokens_score", stride / 256, n), words, pages, groups, a.index_q, a.index_w, c.keys, c.key_scales,
        r.scores, stride, r.hist);
    for (uint32_t pass = 0; pass < 3; ++pass)
      run(kernel, launch, at("sparse_attention_tokens_hist", stride / kSlice, rows), words, r.scores, stride, r.hist, pass);
    run(kernel, launch, at("sparse_attention_tokens_count", stride / kSlice, rows), words, r.scores, stride, r.hist, r.counts);
    run(kernel, launch, at("sparse_attention_tokens_list", stride / kSlice, rows), words, r.scores, stride, r.hist, r.counts, r.lists);
  }
  // `out`: bf16 [rows][16 x 256], rounded to E4M3 for 32 columns.
  template <class Kernel, class Launch>
  void read(Kernel&& kernel, Launch&& launch, uint32_t rows, const void* words, const void* pages, const void* q, const void* lists,
            const Cache& c, void* out) const {
    run(kernel, launch, at("sparse_attention_tokens_read", 1, rows), words, pages, q, lists, c.kv, c.kv_scales, out);
  }
  // The kept paths of up to `n` runs of draft rows, moved to positions that follow each other.
  template <class Kernel, class Launch>
  void keep(Kernel&& kernel, Launch&& launch, uint32_t n, const void* words, const void* pages, const void* runs, const void* path,
            const Cache& c) const {
    run(kernel, launch, at("sparse_attention_tokens_keep", 1, n), words, pages, runs, path, c.kv, c.kv_scales, c.keys, c.key_scales);
  }

 private:
  Binding at(const char* entry, uint32_t x, uint32_t y) const {
    return {bf16 ? "sparse_attention_tokens_bf16" : "sparse_attention_tokens_fp8", entry, 256, x, y};
  }
};

}  // namespace mqb::blocks
