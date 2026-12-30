#include "mqb/prefill/gdn.h"

#include <filesystem>
#include <string>

#include "kernels/delta/kernels.h"
#include "kernels/kernels.h"
#include "mqb/prefill/gemm_l0.h"

namespace mqb::prefill {

const char* gdn_scan_entry_name() { return "delta_prompt_scan_dpas_split"; }

bool qkvz_bf16(uint32_t C) { return C > kPfSmallMaxRows; }

std::string gdn_intra_variant(const std::string& dir, uint32_t k_heads, uint32_t v_heads, bool own) {
  const std::string v = kernels::delta::pf_gdn_intra_variant(k_heads, v_heads);
  return own && std::filesystem::exists(kernels::variant_path(dir, v + "_I8")) ? v + "_I8" : v;
}

}  // namespace mqb::prefill
