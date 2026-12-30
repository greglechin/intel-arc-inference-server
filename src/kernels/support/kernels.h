#pragma once
#include <string>

#include "kernels/kernels.h"

// The names of this folder's kernels (support/) and the shapes their launches take.
namespace kernels::support {

// The execution-context probe; bound by context_test.cc alone.
inline std::string pf_probe_chain_variant() { return "support_chain_probe"; }

}  // namespace kernels::support
