#pragma once
// Calls of the recurrent layer's prompt block (mqb/blocks/gated_delta.h) as Qwen4's prompt walk binds it, over buffers a
// test names itself.
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "kernels/delta/kernels.h"
#include "kernels/kernels.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/prefill/block_calls.h"

namespace qwen4_test {

struct DeltaBuffers {
  uint32_t k_heads = 16, v_heads = 48;   // a tp card's 8 / 24
  bool gate_silu = false;                // the output's gate: silu, else sigmoid
  std::string intra{};                   // empty: delta_prompt_intra's
  const void* qkvz = nullptr;            // fp32 [C][(2 k + v + v) x 128], or bf16
  bool qkvz_bf16 = false;
  const float* ab = nullptr;
  uint32_t ab_pitch = 128;
  float* state = nullptr;
  uint16_t* ring = nullptr;
  const void* small = nullptr;
  size_t gated_norm_off = 0;
  uint16_t* y = nullptr;                 // or the int8 pass's rows with their scales and the rotation's signs
  const float* had_sgn = nullptr;
  void* xq = nullptr;
  float* xs = nullptr;
  bool had_f32 = false;                  // the rotation from the head's fp32 product
  void *xb = nullptr, *seed = nullptr, *g = nullptr, *beta = nullptr, *A2 = nullptr, *w = nullptr,
       *u = nullptr, *o = nullptr;
};

// `calls` in one record(), so that a call that continues the one before reads the rows in front of it there.
inline void delta_calls(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, const DeltaBuffers& b,
                        std::span<const mqb::blocks::PromptDelta::Call> calls) {
  const std::string pb = b.qkvz_bf16 ? "_PB" : "";
  const std::string head = kernels::delta::pf_gated_head_variant(b.k_heads, b.v_heads) + (b.gate_silu ?
      "_OB" : "_SIG_OB") + pb;
  mqb::blocks::PromptDelta d;
  d.heads = {b.k_heads, b.v_heads};
  d.front = kernels::delta::pf_gdn_front_variant(b.k_heads, b.v_heads) + "_PL" + pb;
  d.intra = b.intra.empty() ? kernels::delta::pf_gdn_intra_variant(b.k_heads, b.v_heads) : b.intra;
  d.head = b.xq ? kernels::fp32_form(head, b.had_f32) : head;
  d.words = b.qkvz_bf16;
  d.ab_pitch = b.ab_pitch;
  d.weights = b.small;
  d.norm = static_cast<const uint8_t*>(b.small) + b.gated_norm_off;
  d.state = b.state;
  d.ring = b.ring;
  d.signs = b.had_sgn;
  d.s = {.seed = b.seed, .rows = b.xb, .gates = b.g, .beta = b.beta, .w = b.w, .u = b.u, .a2 = b.A2, .out = b.o};
  d.record(kc, mqb::prefill::block_launches(cx),
           [&](const void* shared, auto&& launches) {
             if (shared) cx.group({shared}, launches);
             else cx.group({}, launches);
           },
           calls);
}
inline void delta_call(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, const DeltaBuffers& b,
                       uint32_t pos, uint32_t C) {
  const mqb::blocks::PromptDelta::Call call{.pos = pos, .n = C, .qkvz = b.qkvz, .ab = b.ab, .y = b.y, .values = b.xq,
                                       .scales = b.xs};
  delta_calls(cx, kc, b, std::span(&call, 1));
}

}  // namespace qwen4_test
