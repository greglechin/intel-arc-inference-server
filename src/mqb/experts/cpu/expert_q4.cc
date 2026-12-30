#include "mqb/experts/cpu/expert_q4.h"

namespace mqb::experts::cpu {

void q4_expert(const Expert& e, const uint32_t* up, const uint32_t* down, const uint16_t* const* x, uint32_t n,
               float* const* out, Pool* pool, Isa isa) {
  Job j;
  j.up = up;
  j.down = down;
  j.n = n;
  for (uint32_t r = 0; r < n; ++r) {
    j.x[r] = x[r];
    j.out[r] = out[r];
  }
  e.run(&j, 1, pool, isa);
}

}  // namespace mqb::experts::cpu
