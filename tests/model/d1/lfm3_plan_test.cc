// lfm3_plan_test - the d1 models on the host (no device): the descriptor of d1-Omni-2B's config.json and its refusals,
// the rows each row of a full layer sees, the device bytes of a card, bf16 and W8A8, at one row, the 4096 of the bench and the largest (65536 rows) with d1-Omni-2B's audio encoder at
// the 600 s cap of a clip (7,500 rows) inside one 32 GB card, and each model's W8A8 export: its repo, and an export's
// recorded source checkpoint held to the model run.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "d1_config.h"
#include "common/json.h"
#include "mqb/loader/snapshot.h"
#include "model/d1/lfm3.h"
#include "model/d1/audio.h"
#include "model/d1/card.h"
#include "model/d1/int8_export.h"
#include "model/settings.h"

namespace {

// A W8A8 export with no tensors, its `b70` header naming `repo` at `revision` and d's layer types.
std::string w8a8_file(const std::filesystem::path& dir, const model::Lfm3Desc& d, const std::string& repo,
                      const std::string& revision) {
  std::string types;
  for (model::Lfm3Layer k : d.kinds)
    types += std::string(types.empty() ? "\"" : ", \"") +
             (k == model::Lfm3Layer::Conv   ? "conv"
              : k == model::Lfm3Layer::Full ? "full_attention"
                                            : "sliding_attention") +
             "\"";
  const std::string b70 = R"({"format": "b70-d1-w8a8", "version": 1, "model": {"repo": ")" + repo +
                          R"(", "revision": ")" + revision + R"(", "layer_types": [)" + types + "]}}";
  std::string quoted;   // b70 as a JSON string
  for (char c : b70) quoted += c == '"' ? std::string("\\\"") : std::string(1, c);
  const std::string header = R"({"__metadata__": {"b70": ")" + quoted + "\"}}";
  const std::string path = (dir / (repo.substr(repo.find('/') + 1) + ".safetensors")).string();
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = header.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f << header;
  return path;
}

bool loads(const std::string& path, const model::Lfm3Desc& d, std::string* why = nullptr) {
  try {
    model::d1::check_int8_export(path, d);
  } catch (const std::runtime_error& e) {
    if (why) *why = e.what();
    return false;
  }
  return true;
}

bool refuses(std::string text, const std::string& from, const std::string& to, const std::string& names) {
  text.replace(text.find(from), from.size(), to);
  try {
    (void)model::lfm3_desc(common::json::parse(text));
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(names) != std::string::npos;
  }
  return false;
}

}  // namespace

int main() {
  const model::Lfm3Desc d = model::lfm3_desc(common::json::parse(kD1OmniConfig));
  CHECK_EQ(d.layers, 24u);
  CHECK_EQ(d.count(model::Lfm3Layer::Conv), 13u);
  CHECK_EQ(d.count(model::Lfm3Layer::Full), 6u);
  CHECK_EQ(d.count(model::Lfm3Layer::Sliding), 5u);
  CHECK(d.kinds[2] == model::Lfm3Layer::Full && d.kinds[4] == model::Lfm3Layer::Sliding);
  CHECK_EQ(d.qkvg_n(), 3088u);
  CHECK(refuses(kD1OmniConfig, "\"hidden_size\": 2048", "\"hidden_size\": 2560", "hidden_size"));
  CHECK(refuses(kD1OmniConfig, "\"sliding_window\": 256", "\"sliding_window\": 512", "sliding_window"));
  CHECK(refuses(kD1OmniConfig, "\"partial_rotary_factor\": 0.5", "\"partial_rotary_factor\": 0.25", "partial_rotary_factor"));
  CHECK(refuses(kD1OmniConfig, "\"use_sandwich_norm\": true", "\"use_sandwich_norm\": false", "use_sandwich_norm"));
  CHECK(refuses(kD1OmniConfig, "\"conv\", \"conv\",", "\"conv\", \"mamba\",", "layer_types"));
  CHECK(d.name == "d1-Omni-2B");
  // d1-2B: the same text model under `lfm3_vl` (vision in place of audio), named for the W8A8 refusal
  std::string vl = kD1OmniConfig;
  vl.replace(vl.find("lfm3_omni"), 9, "lfm3_vl");
  const model::Lfm3Desc v = model::lfm3_desc(common::json::parse(vl));
  CHECK(v.name == "d1-2B" && v.layers == 24 && v.kinds == d.kinds && v.qkvg_n() == d.qkvg_n());
  CHECK(model::is_lfm3_model_type("lfm3_vl") && !model::is_lfm3_model_type("lfm2_vl"));
  CHECK(refuses(vl, "\"text_config\"", "\"text\"", "text_config"));
  std::printf("1. the descriptor of d1-Omni-2B's config.json: 13 conv, 6 full, 5 sliding layers; 5 refusals name "
              "their key; d1-2B's (lfm3_vl) the same layers\n");

  // the RoPE tables: zero-tail partial on the full layers (pairs 32..63 cos 1, sin 0), the whole head on the sliding
  const std::vector<float> rf = model::lfm3_rope_table(d, false, 300), rs = model::lfm3_rope_table(d, true, 300);
  CHECK(rf[size_t(299) * 128 + 40] == 1.0f && rf[size_t(299) * 128 + 64 + 40] == 0.0f);
  CHECK(rs[size_t(299) * 128 + 40] != 1.0f && rf[size_t(299) * 128 + 5] != 1.0f);
  CHECK(rf[0] == 1.0f && rf[64] == 0.0f);

  std::printf("2. RoPE tables element for element\n");

  // what a full layer's rows see past the state: a state row every row, a set's row its own set
  {
    const std::vector<uint32_t> sp = model::d1::set_spans(std::vector<int32_t>{-1, -1, -1, -1, 0, 0, 1, 1, 1, 2}, 10);
    CHECK(sp[2 * 0 + 1] == 10 && sp[2 * 4] == 4 && sp[2 * 5 + 1] == 6 && sp[2 * 6] == 6 && sp[2 * 8 + 1] == 9 &&
          sp[2 * 9] == 9 && sp[2 * 9 + 1] == 10);
    const std::vector<uint32_t> none = model::d1::set_spans({}, 3);
    CHECK(none == std::vector<uint32_t>({0, 3, 0, 3, 0, 3}));
  }
  std::printf("3. the rows a row sees: the state's all, a set's its own\n");

  const double card = 32e9 * 0.95;
  const mqb::media_tower::AudioTower& sound = *model::kD1.media.audio;
  model::d1::snd::Desc desc{.tower = sound, .out = d.hidden, .attends = std::vector<bool>(sound.layers, false)};
  for (const uint32_t l : {2u, 4u, 6u, 8u, 10u, 12u, 14u}) desc.attends[l] = true;   // as the checkpoint has seven
  const mqb::media_tower::Tower::Memory encoder = model::d1::sound_memory(desc, 7500);
  const double enc_weights = double(encoder.weights);
  const double enc = double(encoder.scratch);   // at the 600 s a clip holds
  for (bool w8a8 : {false, true})
    for (uint32_t rows : {1u, 4096u, model::d1::kRunRows}) {
      const model::FamilyCard::Memory m = model::d1::Card::plan(d, w8a8, rows);
      std::printf("   %s %5u rows: weights %.2f GB + scratch %.2f GB + encoder %.2f GB + its scratch %.3f GB\n",
                  w8a8 ? "W8A8" : "bf16", rows, double(m.weights) / 1e9, double(m.scratch) / 1e9, enc_weights / 1e9, enc / 1e9);
      CHECK(double(m.weights) + double(m.scratch) + enc_weights + enc < card);
    }
  CHECK(encoder.scratch < size_t(320) << 20);   // the downsampler's chunks keep a 600 s clip small
  std::printf("4. the device bytes, bf16 and W8A8, at 1, 4096 and 65536 rows, with the audio encoder at a "
              "clip of 7500 rows, inside one card\n");

  // each model's W8A8 export: d1-2B looks for its own repo (missing: the hf download line), and an export is loaded
  // only for the model its header names
  {
    const model::d1::Int8Source &so = model::d1::int8_source(d), &sv = model::d1::int8_source(v);
    CHECK(std::string(so.export_repo) == "urakozz/d1-Omni-2B-W8A8-AutoRound" &&
          std::string(so.repo) == "LiquidAI/d1-Omni-2B" &&
          std::string(so.revision) == "a0b7ef8eb06a45718a171cf08ac774a5d34432b8");
    CHECK(std::string(sv.export_repo) == "urakozz/d1-2B-W8A8-AutoRound" && std::string(sv.repo) == "LiquidAI/d1-2B" &&
          std::string(sv.revision) == "8d1a2371d74692795ed438fef5c425f2978c80f0");
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("lfm3_plan_test_" + std::to_string(::getpid()));
    fs::create_directories(dir / "hf");
    ::setenv("HF_HOME", (dir / "hf").c_str(), 1);
    std::string why;
    try {
      (void)mqb::loader::resolve_snapshot(sv.export_repo, "d1-w8a8.safetensors");
    } catch (const std::runtime_error& e) {
      why = e.what();
    }
    CHECK(why.find("hf download urakozz/d1-2B-W8A8-AutoRound") != std::string::npos);
    const std::string omni = w8a8_file(dir, d, so.repo, so.revision), d12b = w8a8_file(dir, v, sv.repo, sv.revision);
    CHECK(loads(omni, d) && loads(d12b, v));
    CHECK(!loads(omni, v, &why) && why.find("not d1-2B's LiquidAI/d1-2B") != std::string::npos);
    CHECK(!loads(d12b, d, &why) && why.find("quantised from LiquidAI/d1-2B") != std::string::npos);
    CHECK(!loads(w8a8_file(dir, d, so.repo, sv.revision), d));   // the right repo at another revision
    fs::remove_all(dir);
  }
  std::printf("5. W8A8 exports: d1-Omni-2B's and d1-2B's repos; each loads for its own model, the other model's "
              "refused by its recorded repo and revision\n");
  std::printf("lfm3_plan_test OK\n");
  return 0;
}
