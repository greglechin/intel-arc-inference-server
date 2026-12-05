// host only: server/images.h - an encoded prompt with its images expanded, against transformers' own layout. The cases
// of tests/server/qwen4_mrope_cases.json (tools/oracle/qwen4_mrope_fixture.py: Qwen4MoeModel.get_rope_index over
// prompts with no image, one, a tall one, two, one first and a screenshot-sized one) give the expanded ids, the three
// positions of every token and the rope delta; the axis each of the 32 rotary frequencies takes is the fixture's too
// (checked here against the rule the kernels follow: H at i % 3 == 1 below 33, W at i % 3 == 2 below 30, else T).
// Then: the keys (each image's tokens ids from its digest, bit 31 set; the text as it is), the rows (each image's
// features at its first token), two images of the same digest keyed alike, two whose digests differ only in the last
// byte keyed apart, and a prompt whose pads are not one an image refused.
//
// usage: images_test <repo root>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "server/images.h"

namespace {

constexpr uint32_t kPad = 248056, kStart = 248053, kEnd = 248054;

// a made-up image of a grid: features [tokens][4] filled with the image's number, the digest its number too
server::VisionIface::Image image(uint32_t t, uint32_t h, uint32_t w, uint8_t n) {
  server::VisionIface::Image im;
  im.grid_t = t;
  im.grid_h = h;
  im.grid_w = w;
  im.digest.fill(n);
  im.features = std::make_shared<const std::vector<uint16_t>>(size_t(t) * h * w / 4 * 4, uint16_t(n));
  return im;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: images_test <repo root>\n");
    return 2;
  }
  std::ifstream file(std::string(argv[1]) + "/tests/server/qwen4_mrope_cases.json");
  CHECK(file.good());
  std::stringstream text;
  text << file.rdbuf();
  const nlohmann::json fixture = nlohmann::json::parse(text.str());
  const uint32_t merge = fixture.at("merge").get<uint32_t>();
  CHECK_EQ(merge, 2U);

  // the frequency axes
  const std::vector<int> axes = fixture.at("axes").get<std::vector<int>>();
  CHECK_EQ(axes.size(), size_t(32));
  for (int i = 0; i < 32; ++i) CHECK_EQ(axes[i], i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0);

  size_t checked = 0;
  for (const nlohmann::json& c : fixture.at("cases")) {
    const std::vector<uint32_t> expanded = c.at("ids").get<std::vector<uint32_t>>();
    std::vector<server::VisionIface::Image> images;
    for (const nlohmann::json& g : c.at("grids"))
      images.push_back(image(g[0], g[1], g[2], uint8_t(images.size() + 1)));
    // the prompt as the chat format writes it: one pad an image
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < expanded.size(); ++i)
      if (expanded[i] != kPad || i == 0 || expanded[i - 1] != kPad) ids.push_back(expanded[i]);
    const server::ImagePrompt p = server::expand_images(ids, images, kPad, merge);
    CHECK(p.ids == expanded);
    const auto pos = c.at("pos").get<std::vector<std::vector<uint32_t>>>();
    CHECK_EQ(p.media->pos.size(), expanded.size());
    for (size_t i = 0; i < expanded.size(); ++i)
      for (int a = 0; a < 3; ++a)
        if (p.media->pos[i][a] != pos[a][i]) {
          std::fprintf(stderr, "%s: token %zu axis %d at %u, transformers' %u\n",
                       c.at("name").get<std::string>().c_str(), i, a, p.media->pos[i][a], pos[a][i]);
          return 1;
        }
    CHECK_EQ(p.media->shift, c.at("delta").get<int32_t>());
    // keys and rows
    CHECK_EQ(p.keys.size(), p.ids.size());
    CHECK_EQ(p.media->rows.size(), images.size());
    size_t k = 0;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      if (p.ids[i] != kPad) {
        CHECK_EQ(p.keys[i], p.ids[i]);
        continue;
      }
      if (i == 0 || p.ids[i - 1] != kPad) {
        CHECK_EQ(p.media->rows[k].at, uint32_t(i));
        CHECK(p.media->rows[k].bf16 == *images[k].features);
        ++k;
      }
      const uint32_t n = uint32_t(k);   // the image's number fills its digest
      CHECK_EQ(p.keys[i], 0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK_EQ(k, images.size());
    ++checked;
  }

  // the same image twice: both keyed alike; a different one apart
  {
    const std::vector<uint32_t> ids = {1, kStart, kPad, kEnd, 2, kStart, kPad, kEnd, 3, kStart, kPad, kEnd};
    const server::ImagePrompt p =
        server::expand_images(ids, {image(1, 4, 4, 7), image(1, 4, 4, 7), image(1, 4, 4, 9)}, kPad, merge);
    CHECK_EQ(p.keys[2], p.keys[2 + 4 + 3]);
    CHECK(p.keys[2] != p.keys[2 + 2 * (4 + 3)]);
  }
  // digests equal but for their last byte: the image's eighth token tells them apart
  {
    server::VisionIface::Image b = image(1, 6, 6, 7);
    b.digest[31] = 8;
    const std::vector<uint32_t> ids = {1, kStart, kPad, kEnd};
    const server::ImagePrompt pa = server::expand_images(ids, {image(1, 6, 6, 7)}, kPad, merge);
    const server::ImagePrompt pb = server::expand_images(ids, {b}, kPad, merge);
    CHECK(std::equal(pa.keys.begin(), pa.keys.begin() + 2 + 7, pb.keys.begin()));
    CHECK(pa.keys[2 + 7] != pb.keys[2 + 7]);
  }
  // pads and images that do not pair up
  for (const size_t n : {size_t(0), size_t(2)}) {
    bool refused = false;
    try {
      (void)server::expand_images({1, kStart, kPad, kEnd},
                                  std::vector<server::VisionIface::Image>(n, image(1, 2, 2, 1)), kPad, merge);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }
  std::printf("images_test: %zu prompts laid out as transformers lays them out\n", checked);
  return 0;
}
