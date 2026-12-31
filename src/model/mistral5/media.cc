#include "model/mistral5/media.h"

#include <string>

#include "model/mistral5/picture.h"
#include "model/mistral5/tower.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/units.h"

namespace model::mistral5 {
namespace {

class Pictures final : public img::PictureUnits {
 public:
  Pictures(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower)
      : dir_(ask.dir), cfg_(processor_config(dir_)), desc_(tower_desc(dir_, tower)), side_(most_side(ask.bounds.most, cfg_)) {
    const auto ids = mqb::media_tower::Config::of(std::string(ask.served), "vision_encoder");
    const auto id = [&](const char* key) {
      if (ids.find(key) == nullptr) ids.refuse(key, "is missing");
      return ids.width(key, 0);
    };
    const uint32_t tiles = side_ / cfg_.tile();
    transparency_ = img::Transparency::White;
    // the aspect ratio is kept under the longest side; a small picture is not scaled up
    describe(dir_, desc_.out,
             {.pad = id("image_token_id"), .wrap = {0, id("image_end_token_id")}, .line = id("image_break_token_id")},
             {.least = 0, .most = uint64_t(side_) * side_}, false, tiles * tiles,
             patch_grid(1080, 1920, cfg_, cfg_.most_side).tokens(cfg_.merge));
  }

  mqb::media_tower::Tower::Memory memory() const override { return tower_memory(desc_, patches_most()); }
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context& card) const override { return make_tower(card, dir_, desc_, patches_most()); }

 protected:
  Size size(uint32_t height, uint32_t width) const override {
    const img::PatchGrid g = patch_grid(height, width, cfg_, side_);
    return {{1, g.h / cfg_.merge, g.w / cfg_.merge}, preprocess_bytes(height, width, g, cfg_)};
  }
  mqb::media_tower::Input patches(img::Picture picture) const override {
    return img::input_of(preprocess(picture.image, cfg_, side_), 1);
  }

 private:
  uint32_t patches_most() const { return (side_ / cfg_.patch) * (side_ / cfg_.patch); }
  std::string dir_;
  ProcessorConfig cfg_;
  TowerDesc desc_;
  uint32_t side_;   // pixels of the longer side at most
};

}  // namespace

std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower) {
  return mqb::media_tower::units_of<Pictures>(ask, mqb::media_tower::Kind::Image, has_tower, tower);
}

}  // namespace model::mistral5
