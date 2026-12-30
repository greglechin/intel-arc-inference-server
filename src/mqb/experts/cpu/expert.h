#pragma once
// A routed expert computed on the CPU where it lies in host memory: what every form of an expert gives the host's side
// (mqb/experts/host.h), which knows no form. The CPU takes part in lists of up to Host::kRows (16) rows; the card reads
// every expert of a longer one itself.
#include <cstdint>

#include "mqb/experts/cpu/pool.h"

namespace mqb::experts::cpu {

// An expert's rows: `up`, `down`: its two blocks; x[r]: row r's bf16 [hidden]; out[r]: fp32 [hidden]; n rows,
// 1 .. kMaxRows.
struct Job {
  const uint32_t* up = nullptr;
  const uint32_t* down = nullptr;
  const uint16_t* x[kMaxRows] = {};
  float* out[kMaxRows] = {};
  uint32_t n = 0;
};

// What computes experts of these widths in one form. run(): several in one pool run a phase (the first product of all,
// then the second of all), the same bits as each alone; two cards' halves of a layer's experts go in one call (fewer pool
// runs, every core busy), each half's sums that card's partial. pool null: the calling thread alone. isa: the AVX2 or the
// AVX-512 loops (the same bits).
struct Expert {
  uint32_t hidden = 0, inter = 0;
  void (*run)(const Job* jobs, uint32_t count, Pool* pool, Isa isa) = nullptr;
};

}  // namespace mqb::experts::cpu
