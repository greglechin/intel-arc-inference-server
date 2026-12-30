#pragma once
// d1-Omni-2B's sound: a clip's rows fill the run of <|audio|> ids its markup holds in the prompt. The encoder is
// mqb::media_tower::audio's (encoder.h) at the settings' sizes; what stands here is what no other model shares: the names
// its checkpoint gives the encoder's weights (model.audio_encoder.*, model.audio_projector.*), the config.json fields its
// layers are read from, and the binaries compiled for its sizes (kernels/shapes.h, window_audio).
#include <cstdint>
#include <memory>
#include <string>

#include "kernels/shapes.h"
#include "l0/context.h"
#include "mqb/media_tower/audio/encoder.h"
#include "mqb/media_tower/units.h"

namespace model::d1 {

namespace snd = mqb::media_tower::audio;

// What the encoder's kernels are compiled for.
inline constexpr mqb::media_tower::AudioBuilt kBuiltSound{
    .bands = kernels::window_audio::kMel, .channels = kernels::window_audio::kConvCh, .width = kernels::window_audio::kHidden,
    .heads = kernels::window_audio::kQHeads, .kv_heads = kernels::window_audio::kKvHeads, .head = kernels::window_audio::kHd,
    .taps = kernels::window_audio::kTaps, .reach = kernels::window_audio::kWindow};

// config.json names an audio encoder (audio_encoder_config) and the checkpoint holds its tensors: d1-Omni-2B yes,
// d1-2B no.
bool has_audio(const std::string& dir);
// The settings' encoder with its layers and its rows' width from the checkpoint; throws naming a field of config.json that
// is another encoder's.
snd::Desc sound_desc(const std::string& dir, const mqb::media_tower::AudioTower& tower);

// The encoder for clips of up to `rows` rows on `card`, and what it takes there.
std::unique_ptr<mqb::media_tower::Tower> make_sound(l0::Context& card, const std::string& dir, const snd::Desc& desc, uint32_t rows,
                                                    uint32_t chunk_rows = snd::Encoder::kChunkRows);
mqb::media_tower::Tower::Memory sound_memory(const snd::Desc& desc, uint32_t rows, uint32_t chunk_rows = snd::Encoder::kChunkRows);

// `request_seconds`: the most sound of one request. Null: another kind of file, or a checkpoint without the encoder.
std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask, const mqb::media_tower::AudioTower& tower,
                                                     uint32_t request_seconds);

}  // namespace model::d1
