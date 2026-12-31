#pragma once
// Mistral 5's vision tower on one card: a ViT of 30 layers without a bias (width 2048, 16 heads of 128, RMS norms 1e-5,
// SiLU-gated feed-forward 6144, axial 2D RoPE whose rows and columns have frequencies of their own) over the whole picture,
// an RMS norm, the merger of 2 x 2 patches into one row and an adapter of two linears with a tanh GELU between them. Its
// tensors are the release's vision_encoder.*, pre_mm_projector_norm, patch_merger.* and vision_language_adapter.*, bf16
// (3.3 GB). tools/oracle/nemochonk_vision_ref.py is the reference.
#include <cstdint>
#include <memory>
#include <string>

#include "kernels/media/kernels.h"
#include "mqb/media_tower/image/desc.h"
#include "mqb/media_tower/units.h"

namespace model::mistral5 {

namespace img = mqb::media_tower::image;

using TowerDesc = img::Desc;
// What its kernels (media_rms_norm_2048, media_qkv_rows_first, media_flash_attn_hd128) are compiled for.
inline constexpr mqb::media_tower::ImageBuilt kTowerBuilt{.width = 2048, .heads = kernels::media::kHeads, .merge = kernels::media::kMerge};

// The settings' tower with the text model's width; throws naming a field of params.json that is another tower's.
TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& tower);
// The checkpoint holds this tower: params.json's vision_encoder and the tensors' names.
bool has_tower(const std::string& dir);

// The card memory for pictures of up to `patches` patches, and the tower that makes them.
mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches);
std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d, uint32_t patches);

}  // namespace model::mistral5
