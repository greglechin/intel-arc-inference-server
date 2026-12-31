#pragma once
// A model's side of pictures (mqb::media_tower::Units), what every model with a vision tower answers alike: a picture read as far
// as its header, decoded and handed to its processor, and what the server is told of the sizes. A model gives its
// processor's grid and patches, its limits and its tower.
#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

#include "mqb/media_tower/units.h"
#include "mqb/media_tower/image/decode.h"

namespace mqb::media_tower::image {

class PictureUnits : public media_tower::Units {
 public:
  const media_tower::Info& info() const final { return info_; }
  media_tower::Probed probe(const media_tower::File& file) const final;
  media_tower::Input prepare(const media_tower::File& file) const final;

 protected:
  // The rows of a height x width picture and the host memory its preprocess holds at its peak, the picture included.
  // Throws std::invalid_argument for a size the processor or the tower does not take.
  struct Size {
    media_tower::Grid rows{};
    uint64_t host_bytes = 0;
  };
  virtual Size size(uint32_t height, uint32_t width) const = 0;
  virtual media_tower::Input patches(Picture picture) const = 0;

  // info() of a tower in `dir` that gives rows of `width` values, with the bounds as the processor runs them and the
  // rows of the largest picture. `usual`: of one of 1,920 x 1,080 without the bounds.
  void describe(std::string_view dir, uint32_t width, const media_tower::Layout& layout, const media_tower::Bounds& bounds,
                bool scales, uint32_t most_rows, uint32_t usual);
  Transparency transparency_ = Transparency::Key;   // how patches() takes a picture's transparent pixels

 private:
  media_tower::Info info_;
};

// A processor's output as the tower's input. `merge`: how many patches a side its grid counts as one (1: patches).
media_tower::Input input_of(Patches patches, uint32_t merge);

// The most rows a picture may have where a row is a square of `tile` pixels a side and a picture may have `most` pixels;
// throws std::runtime_error naming --vision-max-pixels where that is less than one.
uint32_t most_tiles(uint64_t most, uint32_t tile);
// The same for a processor with a limit of its own, `own` rows, under the `asked` pixels (0: none asked); its `tile` is
// held to the tower's.
uint32_t most_tiles_of(std::string_view dir, uint32_t tile, uint32_t tower, uint64_t asked, uint32_t own);
// Throws std::invalid_argument, naming the picture's size and its rows, where rows x cols tiles are more than `most`;
// `send`: what to send in its place.
void tiles_within(uint32_t height, uint32_t width, uint32_t rows, uint32_t cols, uint32_t tile, uint32_t most,
                  std::string_view send);

}  // namespace mqb::media_tower::image
