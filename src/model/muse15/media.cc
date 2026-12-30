#include "model/muse15/media.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/muse15/picture.h"
#include "model/muse15/tower.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/units.h"

namespace model::muse {
namespace {

class Pictures final : public img::PictureUnits {
 public:
  Pictures(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower)
      : dir_(ask.dir), cfg_(muse_processor_config(dir_)), desc_(tower_desc(dir_, tower)),
        most_(img::most_tiles_of(dir_, cfg_.tile(), desc_.tile(), ask.bounds.most, cfg_.max_image_tokens)) {
    check_tower_layout(dir_);
    const uint32_t tile = cfg_.tile();
    const mqb::media_tower::Layout layout{.pad = mqb::media_tower::config_id("image_token_id", ask.served, dir_),
                               .wrap = {mqb::media_tower::token_id(ask.served, "<|image_start|>"),
                                        mqb::media_tower::token_id(ask.served, "<|image_end|>")}};
    // the aspect ratio is kept under the largest size; a small picture is not scaled up
    describe(dir_, desc_.out, layout, {.least = 0, .most = uint64_t(most_) * tile * tile}, false, most_,
             muse_patch_grid(1080, 1920, cfg_).tokens(cfg_.merge_size));
  }

  mqb::media_tower::Tower::Memory memory() const override { return tower_memory(desc_, patches_most()); }
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context& card) const override {
    return make_tower(card, dir_, desc_, patches_most());
  }

 protected:
  Size size(uint32_t height, uint32_t width) const override {
    const img::PatchGrid g = muse_patch_grid(height, width, cfg_, most_);
    return {{1, g.h / cfg_.merge_size, g.w / cfg_.merge_size}, muse_preprocess_bytes(height, width, g, cfg_)};
  }
  mqb::media_tower::Input patches(img::Picture picture) const override {
    return img::input_of(preprocess_muse(img::on_white(std::move(picture)), cfg_, most_), 1);
  }

 private:
  uint32_t patches_most() const { return most_ * desc_.tower.merge * desc_.tower.merge; }
  std::string dir_;
  MuseProcessorConfig cfg_;
  TowerDesc desc_;
  uint32_t most_;   // image tokens a picture
};

}  // namespace

std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower) {
  if (ask.kind != mqb::media_tower::Kind::Image || !has_tower(std::string(ask.dir))) return nullptr;
  return std::make_unique<Pictures>(ask, tower);
}

}  // namespace model::muse
