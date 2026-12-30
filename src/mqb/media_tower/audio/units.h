#pragma once
// A model's side of sound (mqb::media_tower::Units), what every model with a sound encoder answers alike: a clip decoded,
// resampled to the encoder's rate, laid out as its spectrum, and what the server is told of the sizes. A model gives its
// tower.
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/media_tower/audio/log_mel.h"
#include "mqb/media_tower/units.h"

namespace mqb::media_tower::audio {

class ClipUnits : public media_tower::Units {
 public:
  const media_tower::Info& info() const final { return info_; }
  media_tower::Probed probe(const media_tower::File& file) const final;
  media_tower::Input prepare(const media_tower::File& file) const final;

 protected:
  // The tower in `ask.dir`, its rows `width` values wide at the prompt's `pad`; `request_seconds`: the most sound of one
  // request.
  ClipUnits(const media_tower::Ask& ask, const AudioTower& tower, uint32_t width, uint32_t pad, uint32_t request_seconds);
  uint32_t most_rows() const { return info_.most_rows; }

 private:
  AudioTower tower_;
  LogMel spectrum_;
  media_tower::Info info_;
};

// A clip as the encoder hears it: at the tower's rate, one channel. Throws Refused for what is no sound it takes.
std::vector<float> heard(const media_tower::File& file, const AudioTower& tower);

}  // namespace mqb::media_tower::audio
