#pragma once
// The two products of a batch of experts over a pool, whatever form their weights have. The form's loops, `L`:
//   hidden, inter, up_columns      the widths; the inner columns one unit of the first product gives
//   up<R, W>(up, unit, x, h)       those columns of R rows from the rows as fp32 [R][hidden], into bf16 h [R][inter]
//   down<R, W>(down, tile, h, out) 16 columns of each row's sum from the inner rows as fp32 [R][inter]
// W: the AVX-512 loops, else the AVX2 ones; the same bits.
#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <vector>

#include "common/bf16.h"
#include "mqb/experts/cpu/expert.h"

namespace mqb::experts::cpu {

// A phase's units go out from a shared counter (the cores may be shared: no static split), over every expert of the
// batch (expert-major). A thread copies an expert's activations into its own buffer when it takes a unit of another
// expert than its last (reading lines another core wrote is several times slower).
inline constexpr uint32_t kChunk = 4;   // down n-tiles a unit
struct Phase {
  const Job* jobs;
  uint32_t count = 0;
  uint16_t* h;   // bf16 [count][kMaxRows][inter]: phase 1 writes it, phase 2 reads it
  bool down = false;
  alignas(64) std::atomic<uint32_t> next{0};
};
template <class L, bool W, int R>
void unit(const Phase& ph, const Job& j, uint16_t* h, uint32_t u, const float* mine) {
  if (!ph.down) {
    L::template up<R, W>(j.up, u, mine, h);
  } else {
    for (uint32_t t = u * kChunk; t < std::min(u * kChunk + kChunk, L::hidden / 16); ++t)
      L::template down<R, W>(j.down, t, mine, j.out);
  }
}
template <class L, bool W>
void run_phase(void* p, unsigned, unsigned) {
  Phase& ph = *static_cast<Phase*>(p);
  thread_local std::vector<float> mine;
  const uint32_t per = ph.down ? (L::hidden / 16 + kChunk - 1) / kChunk : L::inter / L::up_columns;
  uint32_t have = ~0u;
  for (uint32_t g; (g = ph.next.fetch_add(1, std::memory_order_relaxed)) < ph.count * per;) {
    const uint32_t e = g / per, u = g % per;
    const Job& j = ph.jobs[e];
    uint16_t* h = ph.h + size_t(e) * kMaxRows * L::inter;
    if (e != have) {
      have = e;
      if (!ph.down) {
        mine.resize(size_t(j.n) * L::hidden);
        for (uint32_t r = 0; r < j.n; ++r)
          for (uint32_t k = 0; k < L::hidden; ++k) mine[size_t(r) * L::hidden + k] = common::bf16_to_f32(j.x[r][k]);
      } else {
        mine.resize(size_t(j.n) * L::inter);
        for (size_t i = 0; i < size_t(j.n) * L::inter; ++i) mine[i] = common::bf16_to_f32(h[i]);
      }
    }
    switch (j.n) {
      case 1: unit<L, W, 1>(ph, j, h, u, mine.data()); break;
      case 2: unit<L, W, 2>(ph, j, h, u, mine.data()); break;
      case 3: unit<L, W, 3>(ph, j, h, u, mine.data()); break;
      case 4: unit<L, W, 4>(ph, j, h, u, mine.data()); break;
      case 5: unit<L, W, 5>(ph, j, h, u, mine.data()); break;
      case 6: unit<L, W, 6>(ph, j, h, u, mine.data()); break;
      case 7: unit<L, W, 7>(ph, j, h, u, mine.data()); break;
      default: unit<L, W, 8>(ph, j, h, u, mine.data()); break;
    }
  }
}

template <class L>
void run_phases(const Job* jobs, uint32_t count, Pool* pool, Isa isa) {
  // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
  contract_assert(std::all_of(jobs, jobs + count,
                              [](const Job& j) { return j.n >= 1 && j.n <= kMaxRows; }));
  if (isa == Isa::Avx512 && !cpu_has_avx512()) throw std::runtime_error("the experts on the CPU: this CPU has no AVX-512");
  if (count == 0) return;
  thread_local std::vector<uint16_t> h;
  h.resize(size_t(count) * kMaxRows * L::inter);
  const auto fn = isa == Isa::Avx512 ? run_phase<L, true> : run_phase<L, false>;
  Phase p1;
  p1.jobs = jobs;
  p1.count = count;
  p1.h = h.data();
  Phase p2;
  p2.jobs = jobs;
  p2.count = count;
  p2.h = h.data();
  p2.down = true;
  if (pool) {
    pool->run(fn, &p1);
    pool->run(fn, &p2);
  } else {
    fn(&p1, 0, 1);
    fn(&p2, 0, 1);
  }
}

}  // namespace mqb::experts::cpu
