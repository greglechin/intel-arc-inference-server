#include "mqb/media_tower/image/units.h"

#include <format>
#include <stdexcept>
#include <utility>

#include "kernels/media/kernels.h"
#include "mqb/media_tower/config.h"

namespace mqb::media_tower::image {

// 4 of the largest pictures decode_image takes (100 MP), 64 screenshots of 1,920 x 1,080 (133 MP) with room to spare
constexpr uint64_t kRequestPixels = 400'000'000;

media_tower::Probed PictureUnits::probe(const media_tower::File& file) const {
  const ImageInfo picture = probe_image(file.bytes, transparency_);
  const Size s = size(picture.height, picture.width);
  return {.kind = media_tower::Kind::Image, .grid = s.rows, .host_bytes = std::max(picture.peak_bytes, s.host_bytes),
          .size = uint64_t(picture.width) * picture.height};
}

media_tower::Input PictureUnits::prepare(const media_tower::File& file) const {
  return patches(decode_picture(file.bytes, transparency_));
}

void PictureUnits::describe(std::string_view dir, uint32_t width, const media_tower::Layout& layout,
                            const media_tower::Bounds& bounds, bool scales, uint32_t most_rows, uint32_t usual) {
  info_ = {.name = "image tower", .kind = media_tower::Kind::Image, .width = width, .layout = layout, .bounds = bounds,
           .scales = scales, .most_rows = most_rows, .run_files = 1, .usual_rows = std::min(usual, most_rows),
           .request_most = kRequestPixels,
           .identity = identity_of(dir, bounds)};
}

media_tower::Input input_of(Patches p, uint32_t merge) {
  constexpr uint32_t m = kernels::media::kMerge;
  media_tower::Input in;
  in.grid = {p.grid_t, p.grid_h * merge, p.grid_w * merge};
  in.digest = p.digest;
  in.out = {in.grid.t, in.grid.h / m, in.grid.w / m};
  in.dim = uint32_t(p.bf16.size() / in.grid.rows());
  in.values = std::move(p.bf16);
  return in;
}

uint32_t most_tiles(uint64_t most, uint32_t tile) {
  const uint64_t pixels = uint64_t(tile) * tile;
  if (most < pixels)
    throw std::runtime_error(std::format("--vision-max-pixels {} is below one image token's {} x {} pixels; give at "
                                         "least that", most, tile, tile));
  return uint32_t(std::min<uint64_t>(most / pixels, UINT32_MAX));
}

uint32_t most_tiles_of(std::string_view dir, uint32_t tile, uint32_t tower, uint64_t asked, uint32_t own) {
  if (tile != tower)
    throw std::runtime_error(std::format("{}: an image token is {} pixels a side in processor_config.json and {} in the "
                                         "vision tower", dir, tile, tower));
  return asked != 0 ? std::min(own, most_tiles(asked, tile)) : own;
}

void tiles_within(uint32_t height, uint32_t width, uint32_t rows, uint32_t cols, uint32_t tile, uint32_t most,
                  std::string_view send) {
  if (const uint64_t n = uint64_t(rows) * cols; n > most)
    throw std::invalid_argument(std::format("image is {} x {} pixels: {} x {} = {} image tokens ({} x {} pixels each), "
                                            "over the limit of {}: send {}", width, height, cols, rows, n, tile, tile,
                                            most, send));
}

}  // namespace mqb::media_tower::image
