#include "model/inkling2/media.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "model/inkling2/picture.h"
#include "model/inkling2/tower.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/units.h"

namespace model::inkling2 {
namespace {

// The largest picture where none is asked: the processor names no limit of its own.
constexpr uint64_t kMostPixels = 4'194'304;

class Pictures final : public img::PictureUnits {
 public:
  Pictures(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower)
      : dir_(ask.dir), cfg_(inkling_processor_config(dir_)), desc_(tower_desc(dir_, tower)),
        most_(img::most_tiles_of(dir_, cfg_.tile, desc_.tile(), ask.bounds.most != 0 ? ask.bounds.most : kMostPixels, UINT32_MAX)) {
    describe(dir_, desc_.out, {.pad = mqb::media_tower::token_id(ask.served, cfg_.image_token)},
             {.least = 0, .most = uint64_t(most_) * cfg_.tile * cfg_.tile}, false, most_,
             uint32_t(inkling_grid(1080, 1920, cfg_, UINT32_MAX).tokens()));
  }

  mqb::media_tower::Tower::Memory memory() const override { return tower_memory(desc_, patches_most()); }
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context& card) const override {
    return make_tower(card, dir_, desc_, patches_most());
  }

 protected:
  Size size(uint32_t height, uint32_t width) const override {
    const InklingGrid g = inkling_grid(height, width, cfg_, most_);
    // the picture (3 bytes a pixel) and the tiles' bf16 values (6 bytes a tiled pixel), under 1 MiB beside them
    return {{1, g.rows, g.cols},
            3 * uint64_t(width) * height + 6 * g.tokens() * cfg_.tile * cfg_.tile + (1 << 20)};
  }
  mqb::media_tower::Input patches(img::Picture picture) const override {
    return img::input_of(preprocess_inkling(picture, cfg_, desc_.tower.patch, most_), desc_.tower.merge);
  }

 private:
  uint32_t patches_most() const { return most_ * desc_.tower.merge * desc_.tower.merge; }
  std::string dir_;
  InklingProcessorConfig cfg_;
  TowerDesc desc_;
  uint32_t most_;   // image tokens a picture
};

}  // namespace

std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower) {
  if (ask.kind != mqb::media_tower::Kind::Image || !has_tower(std::string(ask.dir))) return nullptr;
  return std::make_unique<Pictures>(ask, tower);
}

}  // namespace model::inkling2
