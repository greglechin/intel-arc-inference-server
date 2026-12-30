#pragma once
// What a card of a copy needs before its first step: every binary its lists and its prompt pass bind is built, and what it
// reads through its tables after the load, held to what the loader wrote: a word of every 2 MiB page of the
// n-gram table pinned in host memory, and sampled words of the routed experts, wherever they lie. A page mapped to
// other memory, or an expert's wrong address, would give wrong text without an error.
#include "l0/context.h"
#include "model/qwen4/plan.h"
#include "model/qwen4/weights.h"

namespace model::qwen4 {

// Throws naming the place. The card is idle. B70_Q4_EXPERT_CHECK=off leaves the experts out (tests).
void check_load(l0::Context& ctx, const Q4LoadedModel& m, uint32_t rank);
// Throws naming the binary that is not there.
void check_built(const Model& m, const Q4LoadedModel& loaded, uint32_t rank);

}  // namespace model::qwen4
