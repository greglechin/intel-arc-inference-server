// A model's side of pictures as a start asks for it (mqb::media_tower::Units, the Qwen family's), host only:
//   1  --vision-min-pixels and --vision-max-pixels against the processor's own sizes, each refusal naming the flag
//   2  the identity of a stored chat with pictures: the tower's folder, its files and the sizes the processor runs at
//   3  the ids and the positions come from the served model's folder, the row's width from the tower's
// Usage: picture_units_test <fixtures dir with preprocessor_config.json>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include "check.h"
#include "model/settings.h"
#include "model/qwen_vision/media.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  CHECK(argc == 2);
  constexpr uint64_t kMax = 4194304;
  const fs::path root = fs::temp_directory_path() / ("picture_units_test_" + std::to_string(::getpid()));
  const auto folder = [&](const char* name, const std::string& config, bool tower) {
    fs::create_directories(root / name);
    std::ofstream(root / name / "config.json") << config;
    if (tower) {
      fs::copy_file(fs::path(argv[1]) / "preprocessor_config.json", root / name / "preprocessor_config.json",
                    fs::copy_options::overwrite_existing);
      std::ofstream(root / name / "model.safetensors.index.json")
          << R"({"weight_map": {"model.visual.patch_embed.proj.weight": "model.safetensors"}})";
    }
    return (root / name).string() + "/";
  };
  const std::string own = R"({"image_token_id": 7, "vision_config": {"out_hidden_size": 2048}})";
  const std::string a = folder("a", own, true), b = folder("b", own, true);
  const auto units = [](const std::string& dir, uint64_t most, uint64_t least = 0, std::string served = {}) {
    return model::qwen_vision::media_units({.dir = dir, .served = served.empty() ? std::string_view(dir) : served,
                                            .bounds = {.least = least, .most = most}}, *model::kQwen38.media.image);
  };
  const auto refused = [&](uint64_t most, uint64_t least, const char* mentions, const std::string& served = {}) {
    std::string why;
    try {
      (void)units(a, most, least, served);
    } catch (const std::runtime_error& e) {
      why = e.what();
    }
    std::printf("  %s\n", why.c_str());
    CHECK(why.find(mentions) != std::string::npos);
  };

  // 1: no flag, the checkpoint's own smallest image (65,536), the largest lowered to --vision-max-pixels
  const std::unique_ptr<mqb::media_tower::Units> u = units(a, kMax);
  CHECK(u->info().bounds.least == 65536 && u->info().bounds.most == kMax && u->info().scales);
  CHECK_EQ(units(a, 1048576)->info().bounds.most, uint64_t(1048576));
  // the smallest image moves neither the largest nor the memory planned for it
  const auto small = units(a, kMax, 524288);
  CHECK(small->info().bounds.least == 524288 && small->info().bounds.most == kMax);
  CHECK_EQ(small->info().most_rows, u->info().most_rows);
  CHECK(small->memory().weights == u->memory().weights && small->memory().scratch == u->memory().scratch);
  CHECK_EQ(units(a, kMax, 1024)->info().bounds.least, uint64_t(1024));   // one image token: lower than the checkpoint's is taken
  CHECK_EQ(units(a, 524288, 524288)->info().bounds.most, uint64_t(524288));
  refused(kMax, 1000, "--vision-min-pixels 1000 is below one image token's 1024");
  refused(kMax, kMax + 1, "--vision-min-pixels 4194305 is above the largest image, 4194304 pixels");
  refused(65535, 0, "--vision-max-pixels 65535 is below the image processor's");
  refused(65535, 70000, "--vision-min-pixels 70000 is above the largest image");

  // 2
  const std::string base = u->info().identity;
  CHECK(base == units(a, kMax)->info().identity);
  CHECK(base.find("sizes 65536-4194304") != std::string::npos);
  CHECK(small->info().identity.find("sizes 524288-4194304") != std::string::npos);
  CHECK(base != units(a, 2097152)->info().identity);
  const std::string other = units(b, kMax)->info().identity;
  CHECK(base != other);
  std::ofstream(fs::path(b) / "preprocessor_config.json", std::ios::app) << "\n";   // the same folder, a file rewritten
  CHECK(other != units(b, kMax)->info().identity);

  // 3
  CHECK(u->info().width == 2048 && u->info().layout.pad == 7 && u->info().layout.positions == mqb::media_tower::Positions::Grid);
  const std::string text = folder("text", R"({"hidden_size": 2048, "image_token_id": 9})", false);
  CHECK_EQ(units(a, kMax, 0, text)->info().layout.pad, 9u);
  CHECK(units(text, kMax) == nullptr);   // no tower there
  refused(kMax, 0, "mrope_section is [24, 20, 20], the M-RoPE kernels are built for [11, 11, 10]",
          folder("roped", R"({"text_config": {"rope_parameters": {"mrope_section": [24, 20, 20]}}})", false));
  fs::remove_all(root);
  std::printf("picture_units_test: ok\n");
  return 0;
}
