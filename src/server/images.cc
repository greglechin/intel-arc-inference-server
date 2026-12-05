#include "server/images.h"

#include <algorithm>
#include <stdexcept>

namespace server {

ImagePrompt expand_images(const std::vector<uint32_t>& ids, const std::vector<VisionIface::Image>& images, uint32_t pad,
                          uint32_t merge) {
  const size_t pads = size_t(std::count(ids.begin(), ids.end(), pad));
  if (pads != images.size())
    throw std::invalid_argument("the prompt holds " + std::to_string(pads) + " image pads for " +
                                std::to_string(images.size()) + " images");
  ImagePrompt out;
  out.media = std::make_shared<runtime::PromptMedia>();
  runtime::PromptMedia& m = *out.media;
  uint32_t c = 0, top = 0;   // the running position, the largest given
  size_t k = 0;
  for (const uint32_t id : ids) {
    if (id != pad) {
      out.ids.push_back(id);
      out.keys.push_back(id);
      m.pos.push_back({c, c, c});
      top = std::max(top, c++);
      continue;
    }
    const VisionIface::Image& im = images[k++];
    const uint32_t rows = im.grid_h / merge, cols = im.grid_w / merge;
    m.rows.push_back({uint32_t(out.ids.size()), *im.features});
    uint32_t j = 0;   // the image's token: its key is the digest's 32-bit word j % 8
    for (uint32_t t = 0; t < im.grid_t; ++t)
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t col = 0; col < cols; ++col, ++j) {
          const uint8_t* w = im.digest.data() + 4 * (j % 8);
          out.ids.push_back(pad);
          out.keys.push_back(0x80000000u | ((uint32_t(w[0]) << 24 | uint32_t(w[1]) << 16 | uint32_t(w[2]) << 8 | w[3]) &
                                            0x7fffffffu));
          m.pos.push_back({c + t, c + r, c + col});
          top = std::max({top, c + t, c + r, c + col});
        }
    c += std::max(rows, cols);
  }
  m.shift = int32_t(int64_t(top) + 1 - int64_t(out.ids.size()));
  return out;
}

}  // namespace server
