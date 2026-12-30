#include "model/mistral5/cpu_expert.h"

#include "mqb/experts/cpu/expert_latent_run.h"

namespace model::mistral5 {

const mqb::experts::cpu::Expert& cpu_expert() {
  using namespace mqb::experts::cpu;
  static constexpr Expert kExpert =
      latent_expert_of<LatentForm{.hidden = kLatent, .inter = kExpertInner, .up_slices = 4, .down_slices = 8}>;
  return kExpert;
}

}  // namespace model::mistral5
