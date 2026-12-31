// Host-side image input for Mistral 5's vision tower (src/model/mistral5/picture.h) against mistral-common's
// ImageEncoder at commit d4343493d620df7d4e873652bc089232b44e2bee, from the fixtures
// tools/oracle/nemochonk_image_fixtures.py wrote. Held to the library bit for bit:
//   62 pictures from the file's bytes to the bf16 patches
//   15 JPEGs from the pixels PIL decodes to the patches; the engine's own decode is within 3 levels of those pixels
//    3 16-bit gray PNGs from their samples' high bytes to the patches: the engine's rule, the library clips at 255
//   27 computed pictures from their pixels to the patches: ramps, and noise for each way INTER_AREA takes a side
//   the grid of 3,039 sizes under two limits
// Then params.json's refusals, the limit in pixels and the host memory a picture is charged. Host only.
//   mistral5_image_test <tests/model/mistral5> <tests/mqb/media_tower/image/fixtures>
#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/json.h"
#include "model/mistral5/picture.h"
#include "server/sha256.h"

namespace {
std::atomic<int64_t> g_live{0}, g_peak{0};   // the heap held through operator new, as every vector is
}  // namespace
void* operator new(size_t n) {
  void* const p = std::malloc(n);
  if (p == nullptr) throw std::bad_alloc();
  const int64_t now = g_live += int64_t(malloc_usable_size(p));
  for (int64_t peak = g_peak; now > peak && !g_peak.compare_exchange_weak(peak, now);) {}
  return p;
}
void operator delete(void* p) noexcept {
  g_live -= int64_t(malloc_usable_size(p));
  std::free(p);
}
void operator delete(void* p, size_t) noexcept { operator delete(p); }

namespace {
namespace m5 = model::mistral5;
namespace image = mqb::media_tower::image;

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.good());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}
std::string read_text(const std::string& path) {
  const auto b = read_file(path);
  return std::string(b.begin(), b.end());
}
std::string hex(const std::array<uint8_t, 32>& d) {
  std::string s;
  char b[3];
  for (const uint8_t v : d) std::snprintf(b, sizeof b, "%02x", v), s += b;
  return s;
}
std::string sha_hex(const void* data, size_t len) { return hex(server::sha256(data, len)); }

void expect_refusal(const std::function<void()>& fn, const char* mentions) {
  std::string what;
  try {
    fn();
  } catch (const std::exception& e) {
    what = e.what();
  }
  if (what.find(mentions) != std::string::npos) return;
  std::fprintf(stderr, "expected a refusal mentioning \"%s\", got \"%s\"\n", mentions, what.c_str());
  std::exit(1);
}

// nemochonk_image_fixtures.py's `pattern`: every channel a different ramp of the pixel's column and row.
image::Image pattern(uint32_t w, uint32_t h) {
  image::Image im{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
  for (uint32_t y = 0; y < h; ++y)
    for (uint32_t x = 0; x < w; ++x) {
      uint8_t* p = &im.rgb[(size_t(y) * w + x) * 3];
      p[0] = uint8_t(x * 3 + y);
      p[1] = uint8_t(y * 5 + 17);
      p[2] = uint8_t(x * 7 + y * 2);
    }
  return im;
}

// The script's `noise`: 255 x the channel's mean in the normalisation, up or down to a whole level by a hash of the
// value's place.
image::Image noise(uint32_t w, uint32_t h) {
  constexpr uint32_t mean[3] = {31429, 29887, 26648};   // in 256ths of a level
  image::Image im{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
  for (uint32_t i = 0; i < im.rgb.size(); ++i) {
    const uint32_t v = (i + 1) * 0x9E3779B9u;
    im.rgb[i] = uint8_t((((v ^ (v >> 16)) * 0x9E3779B9u >> 24) + mean[i % 3]) >> 8);
  }
  return im;
}

void config_cases(const std::string& dir) {
  const m5::ProcessorConfig cfg = m5::processor_config(dir);
  CHECK(cfg.patch == 14 && cfg.merge == 2 && cfg.most_side == 1540 && cfg.tile() == 28);
  // --vision-max-pixels: the longest side whose square is within it, in whole tiles, the release's own at most
  CHECK_EQ(m5::most_side(0, cfg), 1540u);
  CHECK_EQ(m5::most_side(1540 * 1540, cfg), 1540u);
  CHECK_EQ(m5::most_side(1540 * 1540 - 1, cfg), 1512u);
  CHECK_EQ(m5::most_side(uint64_t(1) << 40, cfg), 1540u);
  CHECK_EQ(m5::most_side(784, cfg), 28u);
  expect_refusal([&] { m5::most_side(783, cfg); }, "--vision-max-pixels 783");

  const auto at = std::filesystem::temp_directory_path() / "b70_mistral5_image_test";
  std::filesystem::create_directories(at);
  const std::string good = read_text(dir + "/params.json");
  for (const auto& [from, to, mentions] : std::initializer_list<std::array<const char*, 3>>{
           {"\"patch_size\"", "\"patch_sizes\"", "patch_size"},
           {"\"spatial_merge_size\"", "\"merge_size\"", "spatial_merge_size"},
           {"\"max_image_size\": 1540", "\"max_image_size\": 1541", "max_image_size"},
           {"\"vision_encoder\"", "\"no_encoder\"", "vision_encoder"}}) {
    std::string t = good;
    const size_t where = t.find(from);
    CHECK(where != std::string::npos);
    std::ofstream(at / "params.json") << t.replace(where, std::string(from).size(), to);
    expect_refusal([&] { m5::processor_config(at.string()); }, mentions);
  }
  std::filesystem::remove_all(at);
}

void grid_cases(const std::string& fixtures) {
  std::vector<std::pair<uint32_t, uint32_t>> sizes;   // (height, width)
  for (uint32_t a = 1; a <= 2100; ++a) sizes.push_back({a, a});
  for (uint32_t h = 20; h < 4200; h += 137)
    for (uint32_t w = 20; w < 4200; w += 141) sizes.push_back({h, w});
  for (const auto& s : std::initializer_list<std::pair<uint32_t, uint32_t>>{
           {1, 5000}, {5000, 1}, {3, 600}, {600, 3}, {1540, 1541}, {1541, 1540}, {1, 200000}, {200000, 1}, {8000, 6000}})
    sizes.push_back(s);
  const std::vector<uint8_t> want = read_file(fixtures + "/grid.u16");
  CHECK_EQ(want.size(), 2 * sizes.size() * 4);
  const m5::ProcessorConfig cfg;
  size_t i = 0;
  for (const uint32_t side : {1540u, 280u})
    for (const auto& [h, w] : sizes) {
      const uint32_t rows = uint32_t(want[4 * i] | want[4 * i + 1] << 8), cols = uint32_t(want[4 * i + 2] | want[4 * i + 3] << 8);
      ++i;
      const image::PatchGrid g = m5::patch_grid(h, w, cfg, side);
      if (g.t != 1 || g.h != 2 * rows || g.w != 2 * cols) {
        std::fprintf(stderr, "%u x %u pixels under %u: %u x %u patches, mistral-common's %u x %u tokens\n", h, w, side, g.h, g.w, rows, cols);
        std::exit(1);
      }
      CHECK(g.h * 14 <= side && g.w * 14 <= side);
    }
  std::printf("grid: %zu sizes under two limits\n", sizes.size());
  expect_refusal([&] { m5::patch_grid(0, 5, cfg, 1540); }, "no pixels");
}

void fixture_cases(const std::string& fixtures, const std::string& files) {
  const m5::ProcessorConfig cfg;
  uint32_t bad = 0;
  std::map<std::string, uint32_t> held;   // pictures by what the library made their patches from
  int jpeg_most = 0;
  for (const auto& entry : common::json::parse(read_text(fixtures + "/cases.json")).at("cases").arr()) {
    const std::string name = entry.at("name").str(), from = entry.at("held_from").str();
    const auto width = uint32_t(entry.at("width").num()), height = uint32_t(entry.at("height").num()), side = uint32_t(entry.at("side").num());
    ++held[from];
    image::Image im;
    if (from == "formula") im = (entry.at("format").str() == "noise" ? noise : pattern)(width, height);
    else {
      const std::vector<uint8_t> bytes = read_file((entry.find("own") ? fixtures : files) + "/" + entry.at("file").str());
      im = image::decode_picture(bytes, image::Transparency::White).image;
      const image::ImageInfo info = image::probe_image(bytes, image::Transparency::White);   // the header alone gives the grid
      CHECK(info.width == width && info.height == height && im.width == width && im.height == height);
      if (from == "pil_pixels") {
        std::vector<uint8_t> pil = read_file(files + "/" + entry.at("rgb_file").str());
        CHECK_EQ(pil.size(), im.rgb.size());
        for (size_t i = 0; i < pil.size(); ++i) jpeg_most = std::max(jpeg_most, std::abs(int(pil[i]) - int(im.rgb[i])));
        im.rgb = std::move(pil);
      }
    }
    if (sha_hex(im.rgb.data(), im.rgb.size()) != entry.at("rgb_sha256").str()) {
      std::fprintf(stderr, "%s: the picture differs from mistral-common's\n", name.c_str());
      ++bad;
      continue;
    }
    const image::Patches got = m5::preprocess(im, cfg, side);
    const auto& tokens = entry.at("tokens").arr();
    CHECK(got.grid_t == 1 && got.grid_h == 2 * tokens[0].num() && got.grid_w == 2 * tokens[1].num());
    CHECK_EQ(got.bf16.size(), size_t(got.grid_h) * got.grid_w * 588);
    CHECK(m5::patch_grid(height, width, cfg, side) == (image::PatchGrid{1, got.grid_h, got.grid_w}));
    CHECK(m5::preprocess_bytes(height, width, {1, got.grid_h, got.grid_w}, cfg) > im.rgb.size() + got.bf16.size() * 6);
    if (sha_hex(got.bf16.data(), got.bf16.size() * 2) != entry.at("bf16_sha256").str()) {
      std::fprintf(stderr, "%s: the patches differ from mistral-common's\n", name.c_str());
      ++bad;
      continue;
    }
    CHECK(hex(got.digest) == entry.at("digest").str());
  }
  CHECK(jpeg_most <= 3);
  for (const auto& [from, images] : held) std::printf("%u images held from %s\n", images, from.c_str());
  CHECK_EQ(bad, 0u);
  CHECK(held == (decltype(held){{"bytes", 62}, {"formula", 27}, {"high_bytes", 3}, {"pil_pixels", 15}}));
}

// Patch 6 of a picture of 56 x 28 that needs no resize is the third of its second tile: the patch at row 1, column 2.
void layout_case() {
  const image::Image im = pattern(56, 28);
  const image::Patches p = m5::preprocess(im, {}, 1540);
  CHECK(p.grid_h == 2 && p.grid_w == 4);
  constexpr float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, dev[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  for (uint32_t c = 0; c < 3; ++c)
    for (uint32_t y = 0; y < 14; ++y)
      for (uint32_t x = 0; x < 14; ++x)
        CHECK_EQ(p.bf16[6 * 588 + (c * 14 + y) * 14 + x],
                 common::f32_to_bf16((float(im.rgb[((14 + y) * 56 + 28 + x) * 3 + c]) / 255.0f - mean[c]) / dev[c]));
}

// preprocess_bytes() covers the heap preprocess() holds at its peak, the picture's among it, by less than 2 MiB: on a
// picture whose long side alone has 6 MB of weights, and on a page.
void memory_case() {
  const m5::ProcessorConfig cfg;
  for (const auto& [width, height] :
       std::initializer_list<std::pair<uint32_t, uint32_t>>{{1'500'000, 28}, {1920, 1080}}) {
    const uint64_t charged = m5::preprocess_bytes(height, width, m5::patch_grid(height, width, cfg, 1540), cfg);
    const int64_t before = g_live;
    g_peak = before;
    (void)m5::preprocess({width, height, std::vector<uint8_t>(size_t(width) * height * 3)}, cfg, 1540);
    const uint64_t held = uint64_t(g_peak - before);
    std::printf("%u x %u: %.1f MB held at the peak, %.1f MB charged\n", width, height, held / 1e6, charged / 1e6);
    CHECK(held <= charged && charged < held + (2 << 20));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <tests/model/mistral5> <tests/mqb/media_tower/image/fixtures>\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1], fixtures = dir + "/mistral5_fixtures";
  config_cases(dir);
  grid_cases(fixtures);
  layout_case();
  memory_case();
  if (!image::webp_available()) {
    std::printf("SKIP: no libwebp.so.7\n");
    return 77;
  }
  fixture_cases(fixtures, argv[2]);
  std::printf("PASS\n");
  return 0;
}
