#pragma once
// Muse Glimmer 1.5's vision tower on one card: a ViT of 50 layers (hidden 1536, 16 heads of 96, layer norm 1e-5, exact
// GELU, half-split axial 2D RoPE on (w + 1, h + 1), attention in 32 x 32 windows or over the whole picture by
// vision_config.layer_types, a bilinear zero-padded 32 x 32 position table), a 2 x 2 channel-interleaved pixel shuffle
// (6144), the two layers of the vision adapter (GELU, 4096), the projection to the text model's width and an RMS norm
// without weights. The layers' linears stay as the release stores them, 4-bit affine and int8 symmetric in groups of 32
// (1.66 GB), and are unpacked one at a time into one bf16 slab of 27.5 MB ahead of their product.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/media/kernels.h"
#include "mqb/media_tower/image/desc.h"
#include "mqb/media_tower/units.h"

namespace model::muse {

namespace img = mqb::media_tower::image;

struct TowerDesc : img::Desc {
  float text_rms_eps = 1e-5f;   // of the norm behind the projection
  std::vector<bool> full_attn;  // a layer: over the whole picture, else in windows
  bool operator==(const TowerDesc&) const = default;
};
// What its kernels (media_layer_norm_1536, media_flash_attn_hd96, media_tower_int4_int8) are compiled for.
inline constexpr mqb::media_tower::ImageBuilt kBuilt{.width = 1536, .heads = kernels::media::kHeads, .merge = kernels::media::kMerge};

// The settings' tower with what only the checkpoint says; throws naming a field of config.json that is another tower's.
TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& tower);
// The checkpoint holds this tower: its vision_config's model_type and the tensors' names.
bool has_tower(const std::string& dir);
// Throws, naming the tensor, where the blocks' linears are not packed as the INT4 release holds them. Reads the files'
// headers only.
void check_tower_layout(const std::string& dir);

// The card memory for pictures of up to `patches` patches, and the tower that makes them.
mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches);
std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                         uint32_t patches);

}  // namespace model::muse
