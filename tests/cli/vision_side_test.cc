// cli::VisionSide's host side for the Qwen towers' image processor: the smallest and largest image it is given
// (--vision-min-pixels / --vision-max-pixels) and its refusals, and the prefix cache's disk namespace part that names the
// tower and the sizes. The processor's own numbers are image_test's. Usage: vision_side_test <fixtures dir with
// preprocessor_config.json>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>

#include "check.h"
#include "cli/vision_side.h"

namespace {

using cli::VisionSide;

std::string refusal(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

void expect_refusal(const std::function<void()>& fn, const char* mentions) {
  const std::string what = refusal(fn);
  if (what.find(mentions) == std::string::npos) {
    std::fprintf(stderr, "expected a refusal mentioning \"%s\", got \"%s\"\n", mentions, what.c_str());
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  const std::string dir = argv[1];
  constexpr uint32_t kMax = 4194304;

  // no flag: the checkpoint's own smallest image (65,536), the largest lowered to --vision-max-pixels
  vision::ProcessorConfig c = VisionSide::config(dir, kMax);
  CHECK(c.min_pixels == 65536 && c.max_pixels == kMax);
  CHECK(VisionSide::config(dir, 1048576).max_pixels == 1048576);
  // --vision-min-pixels: the smallest image; the largest and the tower's patches stay what --vision-max-pixels says
  c = VisionSide::config(dir, kMax, 524288);
  CHECK(c.min_pixels == 524288 && c.max_pixels == kMax);
  CHECK(VisionSide::max_patches(c) == VisionSide::max_patches(VisionSide::config(dir, kMax)));
  CHECK(VisionSide::config(dir, kMax, 1024).min_pixels == 1024);   // one image token: lower than the checkpoint's is taken
  CHECK(VisionSide::config(dir, 524288, 524288).min_pixels == 524288);
  CHECK(VisionSide::config(dir, 524288, 524288).max_pixels == 524288);
  expect_refusal([&] { VisionSide::config(dir, kMax, 1000); }, "--vision-min-pixels 1000 is below one image token's 1024");
  expect_refusal([&] { VisionSide::config(dir, kMax, 4194305); },
                 "--vision-min-pixels 4194305 is above the largest image, 4194304 pixels; lower it or raise "
                 "--vision-max-pixels");
  expect_refusal([&] { VisionSide::config(dir, 65535); }, "--vision-max-pixels 65535 is below the image processor's");
  expect_refusal([&] { VisionSide::config(dir, 65535, 70000); }, "--vision-min-pixels 70000 is above the largest image");

  // the disk namespace's part: the tower and the sizes the processor runs at
  const std::string base = VisionSide::cache_identity(dir, kMax, 0);
  CHECK(base == VisionSide::cache_identity(dir, kMax, 0));
  CHECK(base.find("pixels 65536-4194304") != std::string::npos);
  CHECK(base != VisionSide::cache_identity(dir, kMax, 524288));
  CHECK(VisionSide::cache_identity(dir, kMax, 524288).find("pixels 524288-4194304") != std::string::npos);
  CHECK(base != VisionSide::cache_identity(dir, 2097152, 0));
  const std::filesystem::path other = std::filesystem::temp_directory_path() / "vision_side_test_tower";
  std::filesystem::create_directories(other);
  std::filesystem::copy_file(dir + "/preprocessor_config.json", other / "preprocessor_config.json",
                             std::filesystem::copy_options::overwrite_existing);
  CHECK(base != VisionSide::cache_identity(other.string(), kMax, 0));
  std::filesystem::remove_all(other);
  std::printf("vision_side_test: ok\n");
  return 0;
}
