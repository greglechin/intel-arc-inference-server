#pragma once
// What a checkpoint of the family says of itself before its weights are read: the forms its tensors are in, the
// quantisation its config declares, and the counts of its routed experts' use.
//
// The engine reads our GPTQ exports: every linear int4 with a scale for 64 inputs, a layer's routed experts int4 or, their
// inputs rotated by an orthonormal Hadamard-128, int3; or every linear int8. The residuals, routers, indexers, norms,
// the embedding, the head and the drafting head's dense linears are bf16.
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"
#include "model/qwen4/qwen4exp.h"
#include "mqb/loader/checkpoint.h"
#include "mqb/loader/encodings/gptq.h"

namespace model::qwen4 {

// The forms from the tensors' names and widths, by layer 0's linear and each layer's first expert; the table holds every
// other tensor to them. Throws naming the first that the engine does not read.
Q4Forms q4_forms(const mqb::loader::Checkpoint& c, const Qwen4ExpDesc& d);

// The descriptor of the checkpoint in `dir`: its config and forms.
Qwen4ExpDesc checkpoint_desc(const std::string& dir, bool kv8 = false, bool pf_int8 = false);

// quantization_config against what the engine computes: sym int4, group_size 64, with the int3 export's rule for the
// routed experts taken only beside its expert_rotation, or bits 8 throughout. Throws naming the key.
mqb::loader::QuantConfig check_config(const common::json::Value& config);

}  // namespace model::qwen4
