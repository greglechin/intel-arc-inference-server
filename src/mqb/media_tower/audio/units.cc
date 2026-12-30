#include "mqb/media_tower/audio/units.h"

#include <algorithm>
#include <format>
#include <optional>
#include <stdexcept>
#include <utility>

#include "mqb/media_tower/audio/decode.h"
#include "mqb/media_tower/audio/resample.h"
#include "mqb/media_tower/config.h"
#include "server/sha256.h"

namespace mqb::media_tower::audio {

std::vector<float> heard(const media_tower::File& file, const AudioTower& tower) {
  Clip clip;
  if (!file.samples.empty()) {
    clip.samples.assign(file.samples.begin(), file.samples.end());
    clip.rate = file.rate;
    clip.channels = file.channels;
    check(clip, tower.seconds);
  } else {
    const std::optional<Format> format = format_named(file.format);
    if (!format) throw Refused("the format \"" + std::string(file.format) + "\": this server reads wav, mp3 and flac");
    clip = decode(file.bytes, *format, tower.seconds);
  }
  if (clip.rate == tower.rate && clip.channels == 1) return std::move(clip.samples);
  return to_rate(clip, tower.rate);
}

ClipUnits::ClipUnits(const media_tower::Ask& ask, const AudioTower& t, uint32_t width, uint32_t pad, uint32_t request_seconds)
    : tower_(t), spectrum_(t) {
  const Bounds bounds{.least = ask.bounds.least, .most = ask.bounds.most != 0 ? std::min(ask.bounds.most, t.samples()) : t.samples()};
  info_ = {.name = "audio encoder", .kind = Kind::Audio, .width = width, .layout = {.pad = pad}, .bounds = bounds,
           .scales = false, .most_rows = uint32_t(rows(t, bounds.most)), .run_files = 1,
           .usual_rows = uint32_t(rows(t, std::min<uint64_t>(bounds.most, uint64_t(60) * t.rate))),
           .request_most = uint64_t(request_seconds) * t.rate, .identity = identity_of(ask.dir, bounds)};
}

// The samples are what a clip's rows are counted from, and only the decode tells how many a file holds.
media_tower::Probed ClipUnits::probe(const media_tower::File& file) const {
  const std::vector<float> samples = heard(file, tower_);
  if (samples.size() > info_.bounds.most)
    throw Refused(std::format("a clip holds at most {} s of sound", info_.bounds.most / tower_.rate));
  return {.kind = Kind::Audio, .grid = {.w = uint32_t(rows(tower_, samples.size()))},
          .host_bytes = 2 * samples.size() * sizeof(float) + frames(tower_, samples.size()) * tower_.bands * 2,
          .size = samples.size()};
}

media_tower::Input ClipUnits::prepare(const media_tower::File& file) const {
  const std::vector<float> samples = heard(file, tower_);
  media_tower::Input in;
  in.values = spectrum_.features(samples);
  in.dim = tower_.bands;
  in.grid = {.w = uint32_t(in.values.size() / tower_.bands)};
  in.out = {.w = uint32_t(rows(tower_, samples.size()))};
  in.digest = server::sha256(in.values.data(), in.values.size() * 2);
  return in;
}

}  // namespace mqb::media_tower::audio
