#pragma once
// Qwen3.8-Flash-Next's routed experts on the CPU (mqb/experts/cpu/expert_q4.h): the forms a card holds, a whole expert or
// its half on a card of two, with the K slices of the kernels that compute them there (UP_KS and DN_KS of experts/step_table.cl's
// binaries, src/kernels/CMakeLists.txt).
#include <array>

#include "mqb/experts/cpu/expert_q4.h"

namespace model::flash_next {

inline constexpr std::array kCpuForms{
    mqb::experts::cpu::Q4Form{.hidden = 2560, .inter = 640, .up_slices = 4, .down_slices = 2},
    mqb::experts::cpu::Q4Form{.hidden = 2560, .inter = 320, .up_slices = 4, .down_slices = 1}};

// What computes experts of these widths; null: the CPU has no loops for them.
const mqb::experts::cpu::Expert* cpu_expert(uint32_t hidden, uint32_t inter);

}  // namespace model::flash_next
