// host: Qwen4-35B-A3B's DFlash 2 drafter - model::DFlashDesc read from the published config
// (tests/model/qwen4_moe_dflash/config.json, RadixArk/Qwen4-35B-A3B-Dflash2; SOURCE beside it has the checkpoint's tensor
// shapes), held to its description in src/model/qwen4/config.jsonc (dflash::check_drafter), to Qwen4-35B-A3B (model::check_dflash_target:
// hidden 2048, 40 layers, 248320 rows). No device.
//
//   1. The published config -> DFlash 2: 5 layers at 2048, 16 / 2 x 128, FF 6144, every layer sliding at 2048 and causal,
//      RoPE 1e7, block 8, mask 248077, taps 19 / 23 / 27 / 31 / 35 (fc K 10240), conv 16 x 2 (512 kernel-projection
//      rows), selector rank 256 / top 16.
//   2. Refused by check_drafter: other heads, another MLP, other taps, a non-causal layer, window 1024;
//      beside Flash-Next check_dflash_target refuses it.
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "model/settings.h"
#include "common/json.h"
#include "mqb/speculation/kinds/dflash/dflash.h"

namespace {

bool throws_with(const std::function<void()>& f, const std::string& needle) {
  try {
    f();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) {
      std::printf("  refused: %s\n", e.what());
      return true;
    }
    std::fprintf(stderr, "  threw, but without '%s': %s\n", needle.c_str(), e.what());
    return false;
  }
  std::fprintf(stderr, "  did not throw (wanted '%s')\n", needle.c_str());
  return false;
}

std::string slurp(const std::string& p) {
  std::ifstream f(p);
  CHECK(f.good());
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
std::string with(std::string s, const std::string& from, const std::string& to) {
  const size_t at = s.find(from);
  CHECK(at != std::string::npos);
  return s.replace(at, from.size(), to);
}
mqb::speculation::dflash::DFlashDesc parse(const std::string& text) { return mqb::speculation::dflash::dflash_desc_from_config(common::json::parse(text)); }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: qwen4_moe_dflash_desc_test <drafter config.json>\n");
    return 2;
  }
  const std::string real = slurp(argv[1]);
  const mqb::speculation::dflash::DFlashTargetShape q4m{"qwen4-35b-a3b", 40, 2048, 248320};
  const mqb::speculation::dflash::DFlashTargetShape flash_next{"qwen3.8-flash-next", 48, 2560, 248320};

  const auto check = [&](const mqb::speculation::dflash::DFlashDesc& of) {
    mqb::speculation::dflash::check_drafter(of, model::kQwen4.drafters[0], model::kQwen4.name);
    mqb::speculation::dflash::check_dflash_target(of, q4m);
  };

  // --- 1. the published config ------------------------------------------------------------------------------------------
  const mqb::speculation::dflash::DFlashDesc d = parse(real);
  CHECK(d.v2() && d.architecture == "DFlash2DraftModel");
  CHECK(d.layers == 5 && d.hidden == 2048 && d.q_heads == 16 && d.kv_heads == 2 && d.head_dim == 128);
  CHECK(d.inter == 6144 && d.vocab == 248320 && d.block == 8 && d.max_k() == 7 && d.mask_id == 248077);
  CHECK((d.taps == std::vector<uint32_t>{19, 23, 27, 31, 35}));
  CHECK(d.window == std::vector<uint32_t>(5, 2048) && d.causal == std::vector<bool>(5, true));
  CHECK(d.conv_group == 16 && d.conv_taps == 2 && d.kproj_n() == 512 && d.sel_rank == 256 && d.sel_top_k == 16);
  CHECK(d.eps == 1e-6f && d.theta == 1e7 && d.neox && d.softcap == 0.0f && d.out_mult == 1.0f);
  CHECK(d.fc_k(2048) == 10240 && d.qkv_n() == 2048 + 512 && d.gate_up_n() == 12288);
  check(d);
  std::printf("1. the published config: DFlash 2, 5 layers at 2048, 16 / 2 x 128, FF 6144, block 8, taps 19..35 (fc K "
              "10240), mask 248077, window 2048 causal, RoPE 1e7 - held to its kernels and to Qwen4-35B-A3B\n");

  // --- 2. refused by the kernels' shapes --------------------------------------------------------------------------------
  const auto refused = [&](const std::string& text, const std::string& needle) {
    CHECK(throws_with([&] { check(parse(text)); }, needle));
  };
  refused(with(real, "\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4"), "num_key_value_heads 4 is not 2");
  refused(with(real, "\"intermediate_size\": 6144", "\"intermediate_size\": 7680"), "intermediate_size 7680");
  refused(with(real, "\"target_layer_ids\": [\n      19,", "\"target_layer_ids\": [\n      5,"), "target_layer_ids");
  refused(with(real, "\"is_causal\": true", "\"is_causal\": false"), "is_causal false is not true");
  refused(with(real, "\"sliding_window\": 2048", "\"sliding_window\": 1024"), "sliding_window 1024");
  CHECK(throws_with([&] { mqb::speculation::dflash::check_dflash_target(d, flash_next); }, "hidden_size 2048 != the target's 2560"));
  std::puts("qwen4_moe_dflash_desc_test OK");
  return 0;
}
