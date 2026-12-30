#pragma once
// The Qwen family's vision tower on one card: a ViT of 27 layers and its patch merger (model.visual.*), the rows the
// prompt's <|image_pad|> positions are filled with. Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B ship the same
// tower; only the merger's output width differs (their text hidden size: 5120, 2560, 2048). Layouts and rounding:
// docs/12-kernels.md ("Vision tower kernels") and docs/13-loader.md ("The vision tower's weights"); the reference is
// the transformers class each checkpoint builds (tools/oracle/qwen4_vision_ref.py).
#include <cstdint>
#include <memory>
#include <string>

#include "kernels/media/kernels.h"
#include "mqb/media_tower/image/desc.h"
#include "mqb/media_tower/units.h"

namespace model::qwen_vision {

namespace img = mqb::media_tower::image;

using TowerDesc = img::Desc;
// What its kernels (media_layer_norm, media_flash_attn, media_embed, media_qkv) are compiled for.
inline constexpr mqb::media_tower::ImageBuilt kBuilt{.width = 1152, .heads = kernels::media::kHeads, .merge = kernels::media::kMerge};
// The settings' tower with the checkpoint's row width; throws naming a field of config.json's vision_config that is
// another tower's.
TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& tower);
// The checkpoint holds this tower: a vision_config and tensors named model.visual.*.
bool has_tower(const std::string& dir);
// Throws where the text model of a checkpoint names other M-RoPE sections than the ones its kernels are built for
// (kernels::media::kMropeSection): a picture's rows would take other positions.
void check_mrope(const std::string& dir);

// The card memory for pictures of up to `patches` patches (t * h * w), and the tower that makes them.
mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches);
std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                         uint32_t patches);

}  // namespace model::qwen_vision
