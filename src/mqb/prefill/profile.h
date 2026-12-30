#pragma once
#include <cstddef>
#include <cstdint>

#include "mqb/prefill/context.h"

// Per-phase diagnostic timing of the prefill walk, off unless
// `B70_PREFILL_PROFILE=1` is in the environment. `=2` also names every
// launch: the report adds a trace of (phase, entry) rows - launches and device ms - so a
// launch timed in another phase's bucket (one with no `profile_wait` of its own lands in the
// next phase's) is seen by name.
//
// Context timestamps L0 kernels and records host launch submission separately.
// A wait measures only residual synchronization after submission; the GPU can
// already have executed while the host was submitting. None of these columns is
// interchangeable or additive.
//
// Events and extra phase waits perturb the walk. The CLI supplies this SAME
// instrumented call's wall time, not an independent plain run. The report must
// not describe the sum of waits as a wall-time upper bound or its difference
// from call wall as instrumentation overhead.
namespace mqb::prefill {

enum class Phase : uint32_t {
  kNorm,        // residual_prompt_fold + residual_prompt_norm
  kDequant,     // linear_unpack_int4_tile
  kGemm,        // the four int4 linears' gemm_bf16
  // L0 linear, itemised into its two kernels. Closing a phase per SLAB costs one wait per launch pair, so
  // the wait column and the instrumented wall inflate heavily here; only the
  // L0_gpu_ms column of these two rows is meant to be read.
  kSlabDequant, // linear_unpack_int4_1024, one 1024-column slab
  kSlabGemm,    // linear_prompt_bf16 over that slab
  // h8 linear (mqb/prefill/int8.cc), itemised the same way: the
  // rotating activation quantiser once per linear, then per slab the rotating
  // requant and the i8 x i8 GEMM.
  kI8Quant,     // linear_prompt_int8_quant
  kI8Requant,   // linear_prompt_int8_requant, one 1024-column slab
  kI8Gemm,      // linear_prompt_int8 (plain or SiLU) over that slab
  kAbGdn,       // linear_prompt_rows_bf16 (the recurrent layer's launches are itemised below)
  // The recurrent layer's launches, one bucket each.
  kGdnSeed, kGdnConv, kGdnL2, kGdnGate, kGdnA, kGdnSolve, kGdnWu, kGdnA2,
  kGdnScan, kGdnHead,
  kSilu,        // residual_prompt_silu_mul
  kAttnPrep,    // attention_prompt_prep_q16
  kAttnQk,      // the QK^T batched GEMM
  kAttnSm,      // attention_prompt_composed_softmax
  kAttnPv,      // the PV batched GEMM
  kAttnGate,    // attention_prompt_gate
  kAttnFlash,   // attention_prompt, in place of QK^T + softmax + PV
  kHead,        // step_head: final norm, lm_head, both argmax stages
  // a MoE layer's FFN on the prefill path (the host-expert MoE, the card-expert MoE).
  kMoeRoute,    // the router || shared-gate GEMV over the chunk + experts_step_route
  kMoeSort,     // experts_prompt_sort: histogram, prefix, scatter, tile table
  kMoeGather,   // experts_prompt_gather (bf16) / experts_prompt_int8_shared_gather (+ the W4A8 quantiser)
  kMoeWeights,  // the expert weights into the grouped GEMMs' B form (requant / dequant)
  kMoeGemm,     // the grouped GEMMs, gate||up and down
  kMoeCombine,  // experts_prompt_combine (the weighted sum and the residual fold)
  // The speculative path's share of the prompt pass: the MTP head's KV fill (step_mtp_kv after its final norm) and
  // the DFlash drafter's projection of the tapped rows (project_wide or the 8-row projection lists).
  kMtpKv,
  kDraftProj,
  // the one-time setup outside the measured call (l0-int8's linear_prompt_int8_colmax
  // scale pass, Int8State::compute_scales). Closed by its own wait, so it is not in the walk's first bucket.
  kSetup,
  kCount
};

// True iff B70_PREFILL_PROFILE=1 or 2. Read once, at first use.
bool profile_enabled();

// `cx.wait()`, timed into `p` when profiling is on and a bare wait otherwise.
void timed_wait(Context& cx, Phase p);
// A wait the walk pays ONLY to close a phase for the instrument. A no-op when
// profiling is off, so the unprofiled walk is exactly the walk A24 describes, and on a
// list whose phase waits are off (Context::set_phase_waits: a tp wavefront).
void profile_wait(Context& cx, Phase p);

// Zero the accumulators (the CLI does this before the run it reports).
void profile_reset();
// Print residual waits, L0 GPU timestamps and L0 host submission separately.
// `wall_ms` is the actual instrumented call wall time, or 0 if unavailable.
void profile_report(const char* label, double wall_ms);


}  // namespace mqb::prefill
