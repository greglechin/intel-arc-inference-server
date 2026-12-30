// muse_vision_plan_test - Muse Glimmer 1.5's vision tower's sizes and description, host only (no card, no checkpoint):
//
//   1. tower_desc reads config.json's vision_config, out_hidden_size, projector_hidden_size and text_config as
//      Muse Glimmer 1.5 ships them and refuses, naming the field, each value the Muse vision kernels are not built for
//   2. the weights are the exact sum of the 50-layer quantized ViT (int4_affine + int8_symmetric gs=32) plus bf16 patch
//      embed, 32x32 position table, 2-layer vision_adapter and vision_projection
//   3. the scratch is the residual stream, norm output, head-major q/k/v, reusable dequant slab, chunked GEMM buffers
//      and host-prepared window/position index tables across representative patch counts
//   4. the units over a checkpoint's headers: their memory is those sums at the largest picture asked, their info names
//      the limits, ids and rows; a pixel cap below one 28 x 28 token and linears stored in another form are refused
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "check.h"
#include "model/settings.h"
#include "model/muse15/media.h"
#include "model/muse15/tower.h"

namespace {
namespace tower_of = model::muse;
constexpr mqb::media_tower::ImageTower kTower = *model::kMuse15.media.image;

size_t weight_bytes(const tower_of::TowerDesc& d) { return tower_of::tower_memory(d, 4).weights; }
size_t scratch_bytes(const tower_of::TowerDesc& d, uint32_t patches) { return tower_of::tower_memory(d, patches).scratch; }

// the release's layout: every fourth block and the last attend over the whole picture
bool full_attention(uint32_t i) { return i % 4 == 3 || i == 49; }

std::string layer_types_json() {
  std::string out = "[";
  for (uint32_t i = 0; i < 50; ++i) {
    if (i) out += ", ";
    out += full_attention(i) ? "\"full_attention\"" : "\"window_attention\"";
  }
  out += "]";
  return out;
}

std::string write_config(const std::string& vision_config, const std::string& top_extra = "") {
  const auto dir = std::filesystem::temp_directory_path() / ("muse_vision_plan_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") << "{\"model_type\": \"muse_glimmer\", \"out_hidden_size\": 6144,"
                                     << " \"projector_hidden_size\": 4096,"
                                     << " \"text_config\": {\"hidden_size\": 6656, \"rms_norm_eps\": 1e-05},"
                                     << top_extra << " \"vision_config\": " << vision_config << "}";
  return dir.string() + "/";
}

std::string refusal(const std::string& vision_config, const std::string& top_extra = "") {
  try {
    (void)tower_of::tower_desc(write_config(vision_config, top_extra), kTower);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

size_t up256(size_t v) { return (v + 255) / 256 * 256; }
size_t pad256(size_t v) { return up256(v); }
size_t pad32(size_t v) { return (v + 31) / 32 * 32; }
}  // namespace

int main() {
  const std::string shipped =
      "{\"model_type\": \"muse_glimmer_vision\", \"num_hidden_layers\": 50, \"hidden_size\": 1536,"
      " \"num_attention_heads\": 16, \"intermediate_size\": 8960, \"patch_size\": 14, \"patch_temporal\": 2,"
      " \"merge_size\": 2, \"pos_emb_height\": 32, \"pos_emb_width\": 32, \"layer_norm_eps\": 1e-05,"
      " \"hidden_act\": \"gelu\", \"rope_parameters\": {\"rope_theta\": 10000.0, \"rope_type\": \"default\"},"
      " \"layer_types\": " +
      layer_types_json() + "}";

  tower_of::TowerDesc built;
  built.tower = kTower;
  built.out = 6656;
  built.full_attn.assign(50, false);
  for (uint32_t i = 0; i < 50; ++i) built.full_attn[i] = full_attention(i);
  CHECK(tower_of::tower_desc(write_config(shipped), kTower) == built);
  CHECK(built.patch_dim() == 1176 && built.tile() == 28);

  auto with = [&](const std::string& key, const std::string& value) {
    std::string s = shipped;
    const size_t at = s.find("\"" + key + "\":");
    CHECK(at != std::string::npos);
    const size_t from = s.find(':', at) + 1, to = s.find_first_of(",}", from);
    return s.replace(from, to - from, " " + value);
  };
  for (const auto& [key, value] : {std::pair<const char*, const char*>{"num_hidden_layers", "24"},
                                   {"hidden_size", "1024"}, {"num_attention_heads", "8"},
                                   {"intermediate_size", "4096"}, {"patch_size", "16"}, {"patch_temporal", "1"},
                                   {"merge_size", "3"}, {"pos_emb_height", "16"}, {"pos_emb_width", "16"},
                                   {"model_type", "\"qwen\""}, {"layer_norm_eps", "1e-06"},
                                   {"hidden_act", "\"gelu_pytorch_tanh\""}, {"rope_type", "\"yarn\""}}) {
    const std::string what = refusal(with(key, value));
    std::printf("  %-20s -> %s\n", key, what.c_str());
    CHECK(what.find(key) != std::string::npos);
  }
  CHECK(refusal(shipped, " \"projector_hidden_act\": \"silu\",").find("projector_hidden_act") != std::string::npos);
  CHECK(refusal("{\"model_type\": \"muse_glimmer_vision\", \"layer_types\": [\"full_attention\"]}")
            .find("layer_types") != std::string::npos);
  {
    std::string bad_lt = "[";
    for (uint32_t i = 0; i < 50; ++i) bad_lt += (i ? ", " : "") + std::string("\"linear_attention\"");
    bad_lt += "]";
    CHECK(refusal("{\"model_type\": \"muse_glimmer_vision\", \"layer_types\": " + bad_lt + "}")
              .find("layer_type") != std::string::npos);
  }
  {  // no vision_config at all
    const auto dir = std::filesystem::temp_directory_path() / ("muse_vision_plan_none_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "config.json") << "{\"model_type\": \"muse_glimmer\"}";
    std::string what;
    try {
      (void)tower_of::tower_desc(dir.string(), kTower);
    } catch (const std::exception& e) {
      what = e.what();
    }
    CHECK(what.find("no vision_config") != std::string::npos);
    CHECK(!tower_of::has_tower(dir.string()));
    std::filesystem::remove_all(dir);
  }

  // Exact weight_bytes formula.
  const tower_of::TowerDesc& d = built;
  const size_t H = 1536, qkv = 3 * H, mlp = 8960, mw = 6144, proj = 4096, out = 6656, pdk = pad32(1176);
  size_t w = 0;
  auto take = [&](size_t bytes) { w += bytes; };
  auto take_q4 = [&](size_t N, size_t K) {
    take(N * (K / 2));
    take(N * (K / 32) * 2);
    take(N * (K / 32) * 2);
  };
  auto take_i8 = [&](size_t N, size_t K) {
    take(N * K);
    take(N * (K / 32) * 2);
  };
  take(pdk * H * 2);                       // patch embed
  take(32 * 32 * H * 2);                   // 32x32 position table
  take(24 * 4);                            // inv_freq (head_dim / 4)
  take(std::max({H, proj, out}) * 2);      // zero bias
  take(H * 2), take(H * 2);                // ln_pre
  take(H * 2), take(H * 2);                // ln_post
  for (uint32_t l = 0; l < 50; ++l) {
    take(H * 2), take(H * 2);              // ln1
    take(H * 2), take(H * 2);              // ln2
    take_q4(H, H);                         // q
    take_q4(H, H);                         // k
    take_i8(H, H);                         // v
    take(qkv * 2);                         // qkv bias
    take_q4(H, H);                         // proj
    take(H * 2);                           // proj bias
    take_q4(mlp, H);                       // fc1
    take(mlp * 2);                         // fc1 bias
    take_i8(H, mlp);                       // fc2
    take(H * 2);                           // fc2 bias
  }
  take(mw * proj * 2);                     // vision_adapter.fc1
  take(proj * proj * 2);                   // vision_adapter.fc2
  take(proj * out * 2);                    // vision_projection
  CHECK_EQ(weight_bytes(d), w);
  std::printf("weight_bytes %zu (%.1f MiB)\n", weight_bytes(d), double(w) / (1 << 20));

  // Exact scratch_bytes formula across representative patch counts.
  for (uint32_t n : {4u, 10368u, 16384u, 65536u}) {
    const size_t rows = pad256(n), chunk = rows < 2048 ? rows : 2048;
    const size_t merged = pad256(n / 4);
    size_t s = 0;
    auto add = [&](size_t bytes) { s += up256(bytes); };
    add(std::max(rows * H, merged * mw) * 2);                // x
    add(rows * H * 2);                                       // xn
    add(size_t(3) * 16 * rows * 96 * 2);                     // qkv
    add(std::max(H * mlp, H * qkv) * 2);                     // wslab
    add(chunk * std::max({qkv, mlp, proj, out}) * 4);        // c
    add(chunk * std::max(mlp, proj) * 2);                    // act
    add(chunk * out * 2);                                    // out
    add(chunk * pdk * 2);                                    // pin
    add(size_t(n) * 4 * 4);                                  // interp_idx
    add(size_t(n) * 4 * 4);                                  // interp_wt
    add(size_t(n) * 4);                                      // win_idx
    add(size_t(n) * 4);                                      // rev_idx
    add(size_t(n) * 2 * 4);                                  // pos_wh
    CHECK_EQ(scratch_bytes(d, n), s);
    std::printf("scratch_bytes(%u) %zu (%.1f MiB)\n", n, scratch_bytes(d, n), double(s) / (1 << 20));
  }

  {  // the units
    const std::string dir = write_config(shipped, " \"image_token_id\": 200092,");
    std::ofstream(dir + "processor_config.json")
        << R"({"image_processor": {"image_processor_type": "MuseGlimmerImageProcessor",)"
        << R"( "do_resize": true, "do_rescale": true, "do_normalize": true,)"
        << R"( "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2, "max_image_tokens": 4096,)"
        << R"( "rescale_factor": 0.00392156862745098, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}})";
    std::ofstream(dir + "tokenizer.json")
        << R"({"added_tokens": [{"id": 200080, "content": "<|image_start|>"}, {"id": 200081, "content": "<|image_end|>"}]})";
    // the headers of the first layer's linears, the file a hole behind them; `v`: how the value product is stored
    const auto headers = [&](const std::string& v) {
      const std::string l = "\"model.vision_tower.layers.0.";
      std::string h = "{", sep;
      size_t at = 0;
      const auto tensor = [&](const std::string& name, const std::string& type, size_t rows, size_t cols) {
        const size_t bytes = rows * cols * (type == "BF16" ? 2 : 1);
        h += sep + l + name + "\": {\"dtype\": \"" + type + "\", \"shape\": [" + std::to_string(rows) + ", " +
             std::to_string(cols) + "], \"data_offsets\": [" + std::to_string(at) + ", " + std::to_string(at + bytes) +
             "]}";
        at += bytes, sep = ", ";
      };
      tensor("attn.q_proj.weight_packed", "U8", H, H / 2);
      tensor("attn.v_proj.weight", v, H, H);
      tensor("mlp.fc1.weight_packed", "U8", mlp, H / 2);
      tensor("mlp.fc2.weight", "I8", H, mlp);
      h += "}";
      const uint64_t n = h.size();
      std::ofstream f(dir + "model.safetensors", std::ios::binary);
      f.write(reinterpret_cast<const char*>(&n), 8);
      f << h;
      f.close();
      std::filesystem::resize_file(dir + "model.safetensors", 8 + n + at);
      std::ofstream(dir + "model.safetensors.index.json")
          << "{\"weight_map\": {" << l << "attn.q_proj.weight_packed\": \"model.safetensors\", " << l
          << "attn.v_proj.weight\": \"model.safetensors\", " << l << "mlp.fc1.weight_packed\": \"model.safetensors\", " << l
          << "mlp.fc2.weight\": \"model.safetensors\"}}";
    };
    const auto units = [&](uint64_t most) {
      return model::muse::media_units({.dir = dir, .served = dir, .bounds = {0, most}}, kTower);
    };
    const auto refused = [&](uint64_t most) {
      try {
        units(most);
      } catch (const std::exception& e) {
        return std::string(e.what());
      }
      return std::string();
    };
    headers("BF16");
    CHECK(refused(0).find("attn.v_proj.weight is stored as BF16") != std::string::npos);
    headers("I8");
    const auto bytes = [&](uint64_t most) {
      const mqb::media_tower::Tower::Memory m = units(most)->memory();
      return m.weights + m.scratch;
    };
    CHECK_EQ(bytes(4194304), weight_bytes(d) + scratch_bytes(d, 4 * 4096));   // the processor's own 4,096 tokens
    CHECK_EQ(bytes(0), bytes(4194304));
    CHECK_EQ(bytes(784), weight_bytes(d) + scratch_bytes(d, 4));
    const auto u = units(0);
    const mqb::media_tower::Info& info = u->info();
    CHECK(info.kind == mqb::media_tower::Kind::Image && info.width == 6656 && info.run_files == 1 && !info.scales);
    CHECK(info.layout.pad == 200092 && info.layout.wrap == std::pair(200080u, 200081u));
    CHECK(info.most_rows == 4096 && info.usual_rows == 2691 && info.bounds.most == 4096 * 784);
    CHECK(refused(783).find("--vision-max-pixels 783 is below one image token's 28 x 28 pixels") != std::string::npos);
    std::printf("the units: 4,194,304 pixels %zu B (%.1f MiB)\n", bytes(4194304), double(bytes(4194304)) / (1 << 20));
  }

  std::filesystem::remove_all(std::filesystem::temp_directory_path() /
                              ("muse_vision_plan_" + std::to_string(::getpid())));
  std::printf("PASS\n");
  return 0;
}
