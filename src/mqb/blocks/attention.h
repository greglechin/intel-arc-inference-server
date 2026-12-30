#pragma once
// The gated attention of a layer, once for every model: the writer (queries and keys normed and rotated, the keys and
// values into the cache, bf16 or int8 rows with a scale a head), a step's read of the cache in partial sums and their
// fold, a prompt's causal walk over the cache in one pass with no score matrix, and the output's gate. The products around it (q || gate || k || v in front, the output's behind)
// are the linear layer's (mqb/blocks/linear.h). A block holds launches: a model gives its heads, the names of its binaries,
// its buffers and the two calls of mqb/blocks/launch.h; which form a chunk takes at which depth is the model's measured rule.
#include <cstdint>
#include <span>
#include <string>

#include "mqb/blocks/args.h"
#include "mqb/blocks/launch.h"

namespace mqb::blocks {

struct AttentionHeads {
  static constexpr uint32_t kWidth = 256;
  uint32_t q = 24, kv = 4;
};

// A layer's rows of the cache as a launch binds them: bf16 [positions][kv heads][256], or int8 rows of that shape with
// their scales, fp16 [positions][kv heads].
struct CacheRows {
  const void *k = nullptr, *v = nullptr;
  const void *k_scales = nullptr, *v_scales = nullptr;   // no v_scales beside k_scales: both lie in one buffer
  bool scaled() const { return k_scales != nullptr; }
};

// --- the writer ----------------------------------------------------------------------------------------------------

// Rows of q || gate || k || v, fp32 products, to the rotated queries and the cache at the rows' positions, which the
// list's words give when it runs. A work-group a head and row: `groups` is q heads + kv heads, or the kv heads alone
// for a build that writes the cache only.
struct AttentionWriter {
  std::string binary{};   // the heads, the rows' form, the cache's form and what `more` holds are built in
  uint32_t groups = 0;
  uint32_t lanes = 0;     // a step's binary: 256; a prompt's: its own
  bool prompt = false;    // the entry over a prompt's rows (kernels/attention/prompt.cl), else a step's (kernels/attention/step.cl)
  const char* entry = nullptr;   // null: the one these say
  bool normed = true;     // the build norms by the layer's `weights`; else it takes none
  uint32_t slices = 0;    // the products' partial sums an output, for a build that is told them; 0: built in
  bool gate_last = false; // the gate's rows behind the cache's

  // `q`: the rotated queries, bf16 or fp32 [rows][q heads][256], or int8 with `q_scales`, fp32 [rows][q heads], behind
  // the cache's. `gate`: fp32 rows a step's gate reads; null where the gate reads the products itself. `more`: what the
  // build takes behind these, in its order (a table of rows, the cache's table of pages, the rows' rotary positions).
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* words, const void* products, const void* weights,
              const void* rope, const void* q, const void* gate, const CacheRows& cache, const void* q_scales,
              std::span<const Arg> more, uint32_t rows) const {
    ArgList a;
    a.ptr(words).ptr(products);
    if (normed) a.ptr(weights);
    if (slices) a.num(slices);
    a.ptr(rope).ptr(q);
    if (!gate_last) a.ptr(gate);
    a.ptr(cache.k).ptr(cache.v);
    if (gate_last) a.ptr(gate);
    if (cache.scaled()) a.ptr(cache.k_scales).ptr(cache.v_scales);
    if (q_scales) a.ptr(q_scales);
    a.more(more);
    const char* const own = cache.scaled() ? "attention_step_prep_kv8" : prompt ? "attention_prompt_prep" : "attention_step_prep";
    run_list(kernel, launch, {binary, entry ? entry : own, lanes, groups, rows}, a.all());
  }
};

// --- a step's read -------------------------------------------------------------------------------------------------

// The partial sums of a step's rows: a block of the keys leaves each row's unnormalised output with its maximum and its
// sum, behind the output or in rows of their own (`weights`).
struct StepParts {
  const void *sums = nullptr, *weights = nullptr;
};

// The rows' queries against the cache, a work-group a block of keys. What the grid's dimensions stand for (kv heads,
// blocks, and the rows, runs of rows or halves of the inputs side by side) is the binary's.
struct StepWalk {
  Binding at{};   // the heads, the rows, the cache's form and what `more` holds are built in
  // An int8 cache's scales: each behind its own rows, or both behind the values.
  bool scales_behind = false;

  // `words`: the list's, which give the rows' positions. `more`: what the build reads behind the parts, in its order (a
  // table of rows, the cache's table of pages, a draft tree's rows).
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* words, const void* q, const CacheRows& cache,
              const StepParts& parts, std::span<const Arg> more = {}) const {
    ArgList a;
    a.ptr(words).ptr(q).ptr(cache.k);
    if (cache.scaled() && !scales_behind) a.ptr(cache.k_scales);
    a.ptr(cache.v);
    if (cache.scaled() && scales_behind) a.ptr(cache.k_scales);
    if (cache.v_scales) a.ptr(cache.v_scales);
    a.ptr(parts.sums);
    if (parts.weights) a.ptr(parts.weights);
    a.more(more);
    run_list(kernel, launch, at, a.all());
  }
};

// The blocks' sums folded in the keys' order, normalised and gated. `rest`: the gate's rows, the output and what else
// the build takes, in its order.
struct StepFold {
  Binding at{};
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* words, const StepParts& parts,
              std::span<const Arg> rest) const {
    ArgList a;
    a.ptr(words).ptr(parts.sums);
    if (parts.weights) a.ptr(parts.weights);
    a.more(rest);
    run_list(kernel, launch, at, a.all());
  }
};

// --- a prompt's walk -----------------------------------------------------------------------------------------------

// One form of the walk: rows of a kv head's q heads against every key up to each row's own position.
struct FlashWalk {
  std::string binary{};
  uint32_t rows_a_group = 8;   // rows a work-group takes
  uint32_t depth = 1;          // the work-groups a kv head's q heads run in (the grid's third dimension)
  uint32_t span = 0;           // the keys a row folds at once, an argument of the builds that take it; 0: none
  bool int8_scores = false;    // q as int8 rows with a scale a head: the scores are integer products
  const char* entry = nullptr; // null: the entry of the cache's form
  uint32_t lanes = 0;          // the work-group; 0: the binary's own
  bool by_rows = false;        // the output lies [rows][q heads][width], and the build takes no count of a head's rows
};

// A chunk in spans of keys, a work-group a span, folded in rising order behind them: `parts` holds every span's
// unnormalised output, fp32 [count][q heads][rows to 8][256], `sums` each span's maximum and sum behind it.
struct FlashSpans {
  std::string binary{}, merge{};
  uint32_t span = 0, count = 0;
  bool int8_scores = false;
  void *parts = nullptr, *sums = nullptr;
};

struct PromptFlash {
  AttentionHeads heads{};

  // The int8 cache's rows [0, positions) as the bf16 words a walk reads (exact values, the scales stay the cache's).
  // Returns the rows a walk of `binary` binds.
  template <class Kernel, class Launch>
  CacheRows widen(Kernel&& kernel, Launch&& launch, const std::string& binary, const CacheRows& cache,
                  const void* pages, void* k_to, void* v_to, uint32_t positions) const {
    const uint32_t count = positions * heads.kv * AttentionHeads::kWidth;
    ArgList a;
    a.ptr(cache.k).ptr(cache.v).ptr(k_to).ptr(v_to).num(count);
    if (pages) a.ptr(pages);
    run_list(kernel, launch, {binary, "attention_cache_widen", 0, (count + 4095u) / 4096u}, a.all());
    return {k_to, v_to, cache.k_scales, cache.v_scales};
  }

  // `n` rows from position `pos`. `o`: fp32 [q heads][rows][256], this launch's first row. `rows`: the rows a head's
  // slot of `o` holds (FlashWalk::by_rows: read by none). `pages`: the cache's table of pages for a build that reads
  // through it, else null.
  template <class Kernel, class Launch>
  void walk(Kernel&& kernel, Launch&& launch, const FlashWalk& w, const void* q, const void* q_scales,
            const CacheRows& cache, const void* pages, const void* o, uint32_t pos, uint32_t n, uint32_t rows) const {
    ArgList a;
    front(a, q, w.int8_scores ? q_scales : nullptr, cache);
    a.ptr(o).num(pos).num(n);
    if (!w.by_rows) a.num(rows);
    if (w.span) a.num(w.span);
    if (pages) a.ptr(pages);
    run_list(kernel, launch, {w.binary, w.entry ? w.entry : entry(cache), w.lanes,
                              (n + w.rows_a_group - 1) / w.rows_a_group, heads.kv, w.depth}, a.all());
  }

  // A chunk as launches of the model's choice: `next(pos, left)` gives the form and the rows of the launch at `pos`
  // (a FlashWalk and a count). A row's output does not depend on the launch it is in.
  template <class Kernel, class Launch, class Next>
  void walks(Kernel&& kernel, Launch&& launch, Next&& next, const void* q, const void* q_scales, const CacheRows& cache,
             const void* pages, const void* o, uint32_t pos, uint32_t n, uint32_t rows) const {
    for (uint32_t r = 0; r < n;) {
      const auto [form, count] = next(pos + r, n - r);
      const size_t q_row = size_t(heads.q) * AttentionHeads::kWidth * (form.int8_scores ? 1 : 2);
      walk(kernel, launch, form, static_cast<const uint8_t*>(q) + r * q_row,
           q_scales ? static_cast<const float*>(q_scales) + size_t(r) * heads.q : nullptr, cache, pages,
           static_cast<const float*>(o) + size_t(r) * AttentionHeads::kWidth, pos + r, count, rows);
      r += count;
    }
  }

  // A short chunk deep in the cache: its spans, then the fold into `o`.
  template <class Kernel, class Launch>
  void spans(Kernel&& kernel, Launch&& launch, const FlashSpans& s, const void* q, const void* q_scales,
             const CacheRows& cache, const void* pages, const void* o, uint32_t pos, uint32_t n, uint32_t rows) const {
    ArgList a;
    front(a, q, s.int8_scores ? q_scales : nullptr, cache);
    a.ptr(s.parts).num(pos).num(n).num(rows).ptr(s.sums).num(s.span);
    if (pages) a.ptr(pages);
    run_list(kernel, launch, {s.binary, entry(cache), 0, (n + 7u) / 8u, heads.kv, s.count}, a.all());
    ArgList m;
    m.ptr(s.parts).ptr(s.sums).ptr(o).num(n).num(rows).num(s.count).num(pos).num(s.span);
    run_list(kernel, launch, {s.merge, "attention_prompt_merge", 0, n, heads.q}, m.all());
  }

 private:
  static const char* entry(const CacheRows& cache) { return cache.scaled() ? "attention_prompt_kv8" : "attention_prompt"; }
  static void front(ArgList& a, const void* q, const void* q_scales, const CacheRows& cache) {
    a.ptr(q);
    if (q_scales) a.ptr(q_scales);
    a.ptr(cache.k);
    if (cache.scaled()) a.ptr(cache.k_scales);
    a.ptr(cache.v);
    if (cache.scaled()) a.ptr(cache.v_scales);
  }
};

// --- the output's gate ---------------------------------------------------------------------------------------------

// A prompt's rows of the walk's output times the gate the products hold; the int8 cache's build turns the rows back
// first.
struct AttentionGate {
  std::string binary{};
  uint32_t q_heads = 24;
  bool int8_cache = false;

  // bf16 [n][q heads x 256] into `to`. `rows`: the rows a head's slot of `o` holds.
  template <class Kernel, class Launch>
  void record(Kernel&& kernel, Launch&& launch, const void* o, const void* products, void* to, uint32_t n,
              uint32_t rows) const {
    run(kernel, launch, Binding{binary, int8_cache ? "attention_prompt_gate_kv8" : "attention_prompt_gate", 0, q_heads, n}, o, products,
        to, rows * AttentionHeads::kWidth);
  }
  // The int8 pass: the rows rotated and quantised as the output's product reads them, int8 [n][q heads x 256] and a
  // scale a row. `binary` here is the build that holds this entry.
  template <class Kernel, class Launch>
  void values(Kernel&& kernel, Launch&& launch, const void* o, const void* products, const void* signs, void* values,
              void* scales, uint32_t n, uint32_t rows) const {
    run(kernel, launch, Binding{binary, int8_cache ? "attention_prompt_gate_kv8_quant" : "attention_prompt_gate_quant", 0, 1, n}, o, products,
        signs, values, scales, rows * AttentionHeads::kWidth);
  }
};

}  // namespace mqb::blocks
