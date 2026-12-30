#pragma once
// The two calls a block makes of its model (mqb/blocks/launch.h), on a prompt's list.
#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include "mqb/blocks/args.h"
#include "mqb/blocks/recorder.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"
#include "mqb/prefill/profile.h"

namespace mqb::prefill {

inline auto block_kernels(KernelCache& kc) {
  return [&kc](const std::string& binary, const char* entry) -> l0::Kernel& { return kc(binary, entry); };
}
// `phase`: whose time the launches are (profile_wait); none: the next phase's. A block's launch over three grid
// dimensions gives the third.
struct BlockLaunches {
  Context& cx;
  std::optional<Phase> phase{};
  void operator()(l0::Kernel& k, uint32_t x, uint32_t y, uint32_t z = 1) const {
    cx.launch(k, x, y, z, std::span<const KernelArg>{});   // the block has set the arguments
    if (phase) profile_wait(cx, *phase);
  }
};
// The same with each launch given its arguments: in a group the list checks by them that its launches share no buffer
// they do not name.
struct GroupLaunches {
  Context& cx;
  void operator()(l0::Kernel& k, uint32_t x, uint32_t y, uint32_t z, std::span<const blocks::Value> values) const {
    std::array<KernelArg, blocks::kMostArgs> a;
    std::ranges::transform(values, a.begin(), [](const blocks::Value& v) { return KernelArg{v.at, v.bytes}; });
    cx.launch(k, x, y, z, std::span<const KernelArg>(a.data(), values.size()));
  }
};
inline BlockLaunches block_launches(Context& cx, std::optional<Phase> phase = {}) { return {cx, phase}; }

// The same behind a Recorder, whose blocks (mqb/blocks/expert_layer.h) name their stages for the profile.
struct BlockRecorder final : blocks::Recorder {
  BlockRecorder(Context& list, KernelCache& kernels) : cx(list), kc(kernels) {}
  Context& cx;
  KernelCache& kc;
  void run(const blocks::Binding& b, const blocks::ArgList& a) override {
    blocks::run_list(block_kernels(kc), block_launches(cx), b, a.all());
  }
  void copy(void* dst, const void* src, size_t bytes) override { cx.copy(dst, src, bytes); }
  void signal(ze_event_handle_t e) override { cx.signal(e); }
  void wait(ze_event_handle_t e) override { cx.wait_event(e); }
  void reset(ze_event_handle_t) override { throw std::logic_error("a prompt's list sets no event back"); }
  void stage(Stage s) override {
    profile_wait(cx, s == Stage::Sorted ? Phase::kMoeSort : s == Stage::Gathered ? Phase::kMoeGather : Phase::kMoeGemm);
  }
};

// The recurrent layer's (mqb::blocks::PromptDelta), each launch the time of its own phase. They run side by side, so each is
// given its arguments: the list checks by them that launches of a group share no buffer they do not name.
inline auto delta_launches(Context& cx) {
  return [&cx](l0::Kernel& k, uint32_t x, uint32_t y, std::span<const mqb::blocks::Value> values) {
    GroupLaunches{cx}(k, x, y, 1, values);
    const std::string entry = k.name();
    profile_wait(cx, entry == "delta_prompt_seed"               ? Phase::kGdnSeed
                     : entry.starts_with("delta_prompt_front")  ? Phase::kGdnConv
                     : entry == "delta_prompt_gate"             ? Phase::kGdnGate
                     : entry == "delta_prompt_intra"            ? Phase::kGdnWu
                     : entry.starts_with("delta_prompt_scan")   ? Phase::kGdnScan
                                                          : Phase::kGdnHead);
  };
}

}  // namespace mqb::prefill
