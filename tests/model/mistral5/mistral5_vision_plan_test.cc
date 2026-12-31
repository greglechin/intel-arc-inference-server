// mistral5_vision_plan_test - Mistral 5's vision tower's sizes and description, host only (no card, no checkpoint):
//
//   1. tower_desc reads params.json's vision_encoder and dim as the release ships them and refuses, naming the field, each value
//      the kernels are not built for
//   2. the weights are the sum of the 30 layers' products and norms, the patches' embedding, the frequencies, the merger and the
//      adapter in bf16; the scratch that of the residual, the norm's output, the queries, keys and values, a chunk's sums,
//      activations, rows and patches
//   3. the units over the release's headers: their memory is those sums at the largest picture asked, their info names the limits,
//      the ids of the layout and the rows
//   4. a tower of one layer made on the driver that is not there, over a file of the release's tensor names and shapes: every line of
//      the table finds its tensor
//
// usage: mistral5_vision_plan_test <tests/model/mistral5/params.json>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>

#include "check.h"
#include "l0/ze_null.h"
#include "model/mistral5/checkpoint_files.h"
#include "model/mistral5/media.h"
#include "model/mistral5/tower.h"
#include "model/settings.h"

namespace {
namespace m5 = model::mistral5;
namespace fs = std::filesystem;
constexpr mqb::media_tower::ImageTower kTower = *model::kMistral5.media.image;

size_t up256(size_t v) { return (v + 255) / 256 * 256; }

mistral5_files::Tensors tensors(uint32_t layers) {
  constexpr uint64_t H = 2048, F = 6144, D = 3072;
  mistral5_files::Tensors t;
  const auto put = [&](const std::string& name, std::vector<uint64_t> shape) { t[name + ".weight"] = {"BF16", std::move(shape), 2}; };
  put("vision_encoder.patch_conv", {H, 3, 14, 14});
  put("vision_encoder.ln_pre", {H});
  for (uint32_t l = 0; l < layers; ++l) {
    const std::string at = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
    for (const char* const n : {"attention.wq", "attention.wk", "attention.wv", "attention.wo"}) put(at + n, {H, H});
    put(at + "attention_norm", {H}), put(at + "ffn_norm", {H});
    put(at + "feed_forward.w1", {F, H}), put(at + "feed_forward.w3", {F, H}), put(at + "feed_forward.w2", {H, F});
  }
  put("pre_mm_projector_norm", {H});
  put("patch_merger.merging_layer", {H, 4 * H});
  put("vision_language_adapter.w_in", {D, H}), put("vision_language_adapter.w_out", {D, D});
  put("output", {8, 8});   // the text model's
  return t;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <params.json>\n", argv[0]);
    return 2;
  }
  const fs::path dir = fs::temp_directory_path() / ("mistral5_vision_plan." + std::to_string(::getpid()));
  const std::string snapshot = mistral5_files::write(dir, argv[1], tensors(30), false);
  std::ifstream in(argv[1]);
  const std::string shipped{std::istreambuf_iterator<char>(in), {}};

  const m5::TowerDesc d{.tower = kTower, .out = 3072};
  CHECK(m5::has_tower(snapshot));
  CHECK(m5::tower_desc(snapshot, kTower) == d);
  CHECK(d.patch_dim() == 588 && d.tile() == 28 && d.head() == 128 && d.merged() == 8192);
  const auto refusal = [&](const std::string& key, const std::string& value) {
    std::string s = shipped;
    const size_t block = key == "dim" ? 0 : s.find("\"vision_encoder\""), at = s.find("\"" + key + "\":", block);
    CHECK(block != std::string::npos && at != std::string::npos);
    const size_t from = s.find(':', at) + 1, to = s.find_first_of(",}\n", from);
    std::ofstream(dir / "params.json") << s.replace(from, to - from, " " + value);
    std::string what;
    try {
      (void)m5::tower_desc(snapshot, kTower);
    } catch (const std::exception& e) {
      what = e.what();
    }
    std::ofstream(dir / "params.json") << shipped;
    return what;
  };
  for (const auto& [key, value] : {std::pair<const char*, const char*>{"num_hidden_layers", "24"}, {"hidden_size", "1024"},
                                   {"num_attention_heads", "32"}, {"intermediate_size", "4096"}, {"patch_size", "16"},
                                   {"spatial_merge_size", "1"}, {"num_channels", "4"}, {"rope_theta", "20000.0"},
                                   {"mm_projector_id", "\"other\""}, {"add_pre_mm_projector_layer_norm", "false"},
                                   {"adapter_bias", "true"}, {"projector_gelu_tanh_approximate", "false"}}) {
    const std::string what = refusal(key, value);
    std::printf("  %-32s -> %s\n", key, what.c_str());
    CHECK(what.find(key) != std::string::npos);
  }
  CHECK(refusal("dim", "4096").find("projects to 4096") != std::string::npos);

  const size_t H = 2048, F = 6144, D = 3072;
  const size_t layer = 2 * H + 4 * H * H + 2 * F * H + F * H;
  const size_t weights = 2 * (608 * H + H + 30 * layer + H + 4 * H * H + H * D + D * D + 3 * H) + 64 * 4;
  CHECK_EQ(m5::tower_memory(d, 4).weights, weights);
  const auto scratch = [&](size_t n) {
    const size_t rows = up256(n), chunk = std::min<size_t>(rows, 2048);
    return up256(rows * H * 2) + up256(std::max(rows * H, up256(n / 4) * 4 * H) * 2) + up256(3 * rows * H * 2) +
           up256(chunk * 2 * F * 4) + up256(chunk * F * 2) + up256(chunk * D * 2) + up256(chunk * 608 * 2);
  };
  for (const uint32_t n : {4u, 6820u, 12100u}) CHECK_EQ(m5::tower_memory(d, n).scratch, scratch(n));
  std::printf("weights %.2f GB, scratch %.2f GB for the largest picture\n", weights / 1e9, scratch(12100) / 1e9);

  const auto units = [&](uint64_t most) {
    return m5::media_units({.dir = snapshot, .served = snapshot, .bounds = {0, most}}, kTower);
  };
  const auto whole = units(0);
  const mqb::media_tower::Info& info = whole->info();
  CHECK(info.kind == mqb::media_tower::Kind::Image && info.width == 3072 && info.run_files == 1 && !info.scales);
  CHECK(info.layout.pad == 10 && info.layout.wrap == std::pair(0u, 13u) && info.layout.line == 12);
  CHECK(info.layout.positions == mqb::media_tower::Positions::Index);
  CHECK(info.most_rows == 55 * 55 && info.bounds.most == 1540 * 1540);
  CHECK_EQ(info.usual_rows, 55u * 31u);   // 1,920 x 1,080 is 1,540 x 866 pixels
  const auto bytes = [](const mqb::media_tower::Tower::Memory& m) { return m.weights + m.scratch; };
  CHECK_EQ(bytes(whole->memory()), weights + scratch(110 * 110));
  CHECK_EQ(bytes(units(1 << 20)->memory()), weights + scratch(72 * 72));   // 1,024 pixels a side: 36 tiles
  CHECK_EQ(units(1 << 20)->info().most_rows, 36u * 36u);
  CHECK(units(1 << 20)->info().identity != info.identity);
  CHECK(m5::media_units({.kind = mqb::media_tower::Kind::Audio, .dir = snapshot, .served = snapshot}, kTower) == nullptr);

  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  mistral5_files::write(dir, argv[1], tensors(1), false);
  m5::TowerDesc one = d;
  one.tower.layers = 1;
  ze_null::cards(1);
  l0::Context card(0);
  const auto tower = m5::make_tower(card, snapshot, one, 4);
  const mqb::media_tower::Tower::Memory plan = m5::tower_memory(one, 4);
  CHECK(tower->memory().weights == plan.weights && tower->memory().scratch == plan.scratch);

  mistral5_files::Tensors text = tensors(0);   // a text-only export: the config names a tower, no tensor is one
  std::erase_if(text, [](const auto& t) { return t.first != "output.weight"; });
  mistral5_files::write(dir, argv[1], text, false);
  CHECK(!m5::has_tower(snapshot));
  CHECK(units(0) == nullptr);
  fs::remove_all(dir);
  std::printf("PASS\n");
  return 0;
}
