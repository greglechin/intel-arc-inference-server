#include "model/qwen_vision/media.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/qwen_vision/picture.h"
#include "model/qwen_vision/tower.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/units.h"

namespace model::qwen_vision {
namespace {

uint32_t pixels(uint64_t asked) { return uint32_t(std::min<uint64_t>(asked, UINT32_MAX)); }

class Pictures final : public img::PictureUnits {
 public:
  Pictures(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower)
      : dir_(ask.dir), cfg_(processor_config(dir_, pixels(ask.bounds.most), pixels(ask.bounds.least))),
        desc_(tower_desc(dir_, tower)) {
    check_tower_processor_compatibility(desc_.tower.patch, desc_.tower.temporal, desc_.tower.merge, cfg_);
    check_mrope(std::string(ask.served.empty() ? ask.dir : ask.served));
    describe(dir_, desc_.out,
             {.pad = mqb::media_tower::config_id("image_token_id", ask.served, dir_), .positions = mqb::media_tower::Positions::Grid},
             {.least = cfg_.min_pixels, .most = cfg_.max_pixels}, true, patches_most() / (cfg_.merge * cfg_.merge),
             patch_grid(1080, 1920, processor_config(dir_)).tokens(cfg_.merge));
  }

  mqb::media_tower::Tower::Memory memory() const override { return tower_memory(desc_, patches_most()); }
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context& card) const override {
    return make_tower(card, dir_, desc_, patches_most());
  }

 protected:
  Size size(uint32_t height, uint32_t width) const override {
    const img::PatchGrid g = patch_grid(height, width, cfg_);
    if (uint64_t(g.t) * g.h * g.w > patches_most())
      throw std::invalid_argument("the image is sized to " + std::to_string(g.h * cfg_.patch) + " x " +
                                  std::to_string(g.w * cfg_.patch) + " pixels, over --vision-max-pixels " +
                                  std::to_string(cfg_.max_pixels) + ": send a smaller image or lower " +
                                  "--vision-min-pixels");
    return {{g.t, g.h / cfg_.merge, g.w / cfg_.merge}, preprocess_peak_bytes(height, width, cfg_)};
  }
  mqb::media_tower::Input patches(img::Picture picture) const override {
    return img::input_of(preprocess(img::on_white(std::move(picture)), cfg_), 1);
  }

 private:
  uint32_t patches_most() const { return cfg_.max_pixels / (cfg_.patch * cfg_.patch); }
  std::string dir_;
  ProcessorConfig cfg_;
  TowerDesc desc_;
};

}  // namespace

std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower) {
  if (ask.kind != mqb::media_tower::Kind::Image || !has_tower(std::string(ask.dir))) return nullptr;
  return std::make_unique<Pictures>(ask, tower);
}

}  // namespace model::qwen_vision
