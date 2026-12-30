// The descriptor of a DFlash 2 drafter whose last layer reads every position without RoPE and whose taps are the blocks'
// reads, at Mistral 5 Nano's shapes, held to a settings entry; and that no build takes it for one with rings alone.
// Host only.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/json.h"
#include "model/settings.h"
#include "mqb/speculation/kinds/dflash/built.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "check.h"

namespace {
using namespace mqb::speculation::dflash;

const std::string kConfig = R"({
  "architectures": ["DFlash2DraftModel"], "attention_bias": false,
  "dflash_config": {"block_size": 16, "conv_group_size": 16, "conv_kernel_size": 4, "mask_token_id": 999,
    "selector_rank": 256, "selector_top_k": 32, "tap_mode": "block_readout", "target_layer_ids": [0, 10, 19, 29, 39]},
  "draft_vocab_size": 262144, "head_dim": 128, "hidden_act": "silu", "hidden_size": 3072, "intermediate_size": 12288,
  "is_causal": false, "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
    "sliding_attention", "full_attention"],
  "no_rope_layers": [4], "num_attention_heads": 24, "num_hidden_layers": 5, "num_key_value_heads": 8,
  "num_target_layers": 40, "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
  "sliding_window": 4096, "vocab_size": 262144})";

constexpr model::BlockDrafter kEntry{.kind = model::DrafterKind::DFlash2, .hidden = 3072, .heads = {{24, 8, 128}, 3},
    .inter = 12288, .taps = {{0, 10, 19, 29, 39}, 5}, .block = 16, .window = 4096, .whole_layers = 1, .readout = true,
    .conv = 4, .picks = 32, .vocab = 262144, .mask = 999, .of_layers = 40};

DFlashDesc parse(const std::string& text) { return dflash_desc_from_config(common::json::parse(text)); }
std::string with(std::string s, const std::string& from, const std::string& to) {
  const size_t at = s.find(from);
  CHECK(at != std::string::npos);
  return s.replace(at, from.size(), to);
}
template <class F>
void refused(F&& f, const std::string& needle) {
  try {
    f();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return;
    std::printf("refused by \"%s\", not by \"%s\"\n", e.what(), needle.c_str());
  }
  CHECK(false);
}
}  // namespace

int main() {
  const DFlashDesc d = parse(kConfig);
  CHECK((d.window == std::vector<uint32_t>{4096, 4096, 4096, 4096, 0}));
  CHECK((d.rope == std::vector<bool>{true, true, true, true, false}));
  CHECK(d.readout && !d.all_sliding() && !d.all_rotated() && d.conv_taps == 4 && d.sel_top_k == 32);
  CHECK(kEntry.refusal().empty());
  check_drafter(d, kEntry, "a model");

  const auto misfit = [](const std::string& from, const std::string& to, const std::string& needle) {
    refused([&] { check_drafter(parse(with(kConfig, from, to)), kEntry, "a model"); }, needle);
  };
  misfit("\"no_rope_layers\": [4]", "\"no_rope_layers\": []", "no_rope_layers lacks layer 4");
  misfit("\"no_rope_layers\": [4]", "\"no_rope_layers\": [3, 4]", "no_rope_layers names layer 3");
  misfit("\"no_rope_layers\": [4]", "\"no_rope_layers\": [5]", "not a layer of the drafter");
  misfit("\"full_attention\"", "\"sliding_attention\"", "layer_types' window 4096 is not 0");
  misfit("\"tap_mode\": \"block_readout\", ", "", "tap_mode block_readout false is not true");
  misfit("\"block_readout\"", "\"other\"", "tap_mode is not block_readout");
  misfit("\"conv_kernel_size\": 4", "\"conv_kernel_size\": 2", "conv_kernel_size 2 is not 4");
  misfit("\"selector_top_k\": 32", "\"selector_top_k\": 16", "selector_top_k 16 is not 32");

  CHECK(!not_built(kEntry).empty());
  std::puts("mistral5_dflash_desc_test OK");
  return 0;
}
