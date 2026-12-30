#pragma once
// Inkling 2 Mini's vision tower on one card: a ViT of 23 layers (width 1024, 16 heads of 64, layer-scaled, layer norm
// 1e-5, exact GELU, axial 2D RoPE, a class token in front of the patches) and its projector of two linears
// (model.visual.*), the rows the prompt's image pads are replaced with. Layouts and rounding: docs/12-kernels.md
// ("Inkling's vision tower") and docs/13-loader.md ("Inkling's vision tower weights"); the reference is transformers'
// Inkling2VisionModel (tools/oracle/inkling2_vision_ref.py).
#include <cstdint>
#include <memory>
#include <string>

#include "kernels/media/kernels.h"
#include "mqb/media_tower/image/desc.h"
#include "mqb/media_tower/units.h"

namespace model::inkling2 {

namespace img = mqb::media_tower::image;

using TowerDesc = img::Desc;
// What its kernels (media_layer_norm_1024, media_flash_attn_hd64, media_embed_halfpix, media_qkv_pairs) are compiled for.
inline constexpr mqb::media_tower::ImageBuilt kBuilt{.width = 1024, .heads = kernels::media::kHeads, .merge = kernels::media::kMerge};
// The settings' tower with the checkpoint's row width (transformers' default where it names none: 4,608); throws naming a
// field of config.json's vision_config that is another tower's.
TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& tower);
// The checkpoint holds this tower: its vision_config's model_type and the tensors' names.
bool has_tower(const std::string& dir);

// The card memory for pictures of up to `patches` patches (the class token's row counted in), and the tower that
// makes them.
mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches);
std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                         uint32_t patches);

}  // namespace model::inkling2
