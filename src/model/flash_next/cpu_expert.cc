#include "model/flash_next/cpu_expert.h"

#include "mqb/experts/cpu/expert_q4_run.h"

namespace model::flash_next {

const mqb::experts::cpu::Expert* cpu_expert(uint32_t hidden, uint32_t inter) {
  using mqb::experts::cpu::q4_expert_of;
  static constexpr std::array kAll{q4_expert_of<kCpuForms[0]>, q4_expert_of<kCpuForms[1]>};
  for (const mqb::experts::cpu::Expert& e : kAll)
    if (e.hidden == hidden && e.inter == inter) return &e;
  return nullptr;
}

}  // namespace model::flash_next
