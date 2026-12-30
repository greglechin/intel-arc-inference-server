// DSpark (host): every binary the drafter's lists (kernels::drafter::dspark_draft_variants, both head forms) bind is a
// compiled file in the build's kernel directory, and the names carry what their code bakes: the drafter's attention is the
// causal build (`_C`), its top-k leaves out the two rows past its target's tokenizer. No device.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/drafter/kernels.h"

int main() {
  size_t n = 0;
  auto built = [&](const std::string& v) {
    if (!kernel_declared(v)) {
      std::fprintf(stderr, "not declared by CMake: %s\n", v.c_str());
      std::exit(1);
    }
    ++n;
  };
  for (bool int8 : {false, true})
    for (const std::string& v : kernels::drafter::dspark_draft_variants(int8)) built(v);

  CHECK(kernels::drafter::dspark_attn_variant() == "drafter_attn_M8_Q20KV4_D128_R2048_W2048_P64_C");
  CHECK(kernels::drafter::dspark_topk_variant() == "drafter_topk_R7_N128000_U127998");
  CHECK(kernels::drafter::select_variant(true, kernels::drafter::kDSpark) == "drafter_select_M8_K16_Q16_RK256_V128000");
  CHECK(kernels::drafter::prep_variant(kernels::drafter::kDSpark) ==
      "drafter_prep_M8_H2560_I6144_Q20KV4_D128_G16T2_R2048_V128000");
  std::printf("dspark_names_test: %zu bindings, every binary compiled: OK\n", n);
  return 0;
}
