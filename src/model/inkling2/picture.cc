#include "model/inkling2/picture.h"

#include <cstring>
#include <stdexcept>

#include "common/parallel_for.h"
#include "mqb/media_tower/image/patches.h"
#include "mqb/media_tower/image/processor_file.h"
#include "mqb/media_tower/image/units.h"

namespace model::inkling2 {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument(what); }

}  // namespace

InklingProcessorConfig inkling_processor_config(const std::string& snapshot_dir) {
  const img::ProcessorFile f(snapshot_dir, "processor_config.json", "image_processor");
  f.type({"Inkling2ImageProcessor"});
  f.steps({"do_rescale", "do_normalize", "do_convert_rgb"});
  f.rescale_255();
  InklingProcessorConfig cfg;
  cfg.tile = f.count("height", "size");
  if (f.count("width", "size") != cfg.tile || cfg.tile > 65536)
    throw std::runtime_error(snapshot_dir + ": the image processor's size must be square, 65536 at most: an image "
                             "token is a square tile of pixels");
  f.mean_std(cfg.mean, cfg.std);
  cfg.image_token = f.text("image_token");
  return cfg;
}

InklingGrid inkling_grid(uint32_t height, uint32_t width, const InklingProcessorConfig& cfg, uint32_t max_tokens) {
  if (height == 0 || width == 0) refuse("image has no pixels");
  const InklingGrid grid{(height + cfg.tile - 1) / cfg.tile, (width + cfg.tile - 1) / cfg.tile};
  img::tiles_within(height, width, grid.rows, grid.cols, cfg.tile, max_tokens, "a smaller image or raise --vision-max-pixels");
  return grid;
}

img::Patches preprocess_inkling(const img::Picture& picture, const InklingProcessorConfig& cfg, uint32_t patch,
                           uint32_t max_tokens) {
  const img::Image& im = picture.image;
  const uint32_t tile = cfg.tile;
  if (patch == 0 || tile % patch != 0) refuse("the patch size does not divide the image token's tile");
  const InklingGrid grid = inkling_grid(im.height, im.width, cfg, max_tokens);

  const img::Levels levels(cfg.mean, cfg.std, 1.0 / 255.0);
  const uint16_t pad[3] = {levels.of(0, -1), levels.of(1, -1), levels.of(2, -1)};

  img::Patches out;
  out.grid_t = 1;
  out.grid_h = grid.rows;
  out.grid_w = grid.cols;
  const uint32_t split = tile / patch;
  const size_t token_values = size_t(3) * tile * tile;
  out.bf16.resize(size_t(grid.tokens()) * token_values);
  // A token is its tile's split x split patches in row-major order, each patch row by row, a pixel's three channels
  // together. A pixel of the transparency key's colour is the processor's checkerboard of 204 and 153 (8-pixel
  // squares); a pixel past the picture is padding.
  common::parallel_for(size_t(grid.tokens()), 0, [&](size_t token) {
    const uint32_t tr = uint32_t(token / grid.cols), tc = uint32_t(token % grid.cols);
    uint16_t* dst = &out.bf16[token * token_values];
    for (uint32_t pr = 0; pr < split; ++pr)
      for (uint32_t pc = 0; pc < split; ++pc)
        for (uint32_t y = 0; y < patch; ++y)
          for (uint32_t x = 0; x < patch; ++x, dst += 3) {
            const uint32_t gy = tr * tile + pr * patch + y, gx = tc * tile + pc * patch + x;
            if (gy >= im.height || gx >= im.width) {
              for (int c = 0; c < 3; ++c) dst[c] = pad[c];
              continue;
            }
            const uint8_t* px = &im.rgb[3 * (size_t(gy) * im.width + gx)];
            const bool clear = picture.key && std::memcmp(px, picture.key->data(), 3) == 0;
            const uint8_t background = ((gy / 8 + gx / 8) % 2 == 0) ? 204 : 153;
            for (int c = 0; c < 3; ++c) dst[c] = levels(c, clear ? background : px[c]);
          }
  }, &img::image_threads());
  out.digest = img::patches_digest(out.grid_t, out.grid_h, out.grid_w, out.bf16);
  return out;
}

}  // namespace model::inkling2
