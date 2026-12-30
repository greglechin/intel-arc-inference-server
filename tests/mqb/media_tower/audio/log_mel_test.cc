// log_mel_test - d1-Omni-2B's log-mel front end (src/mqb/media_tower/audio/log_mel.h) against d1's own feature extractor
// (tests/mqb/media_tower/audio/fixtures/mel.json, from tools/oracle/audio_fixtures.py), host only:
// - the mel filters bitwise ([201][128] fp32);
// - for clips of 1, 399, 400, 401, 559, 560 and 4,800 samples, the frame and encoder token counts, and the fp32
//   log-mel within 2e-6 of torch's (whose fp32 STFT sums in its own order), at most 1 in 1,000 bf16 features one ulp
//   off and none further.
//   log_mel_test <tests/mqb/media_tower/audio/fixtures>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/settings.h"
#include "mqb/media_tower/audio/log_mel.h"
#include "check.h"

namespace {

uint16_t bf16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  constexpr mqb::media_tower::AudioTower kTower = *model::kD1.media.audio;
  const mqb::media_tower::audio::LogMel spectrum(kTower);
  std::ifstream f(std::string(argv[1]) + "/mel.json");
  CHECK(f.good());
  const nlohmann::json fixture = nlohmann::json::parse(f);

  const auto& want_filters = fixture.at("filters");
  const std::vector<float>& filters = spectrum.filters();
  CHECK_EQ(want_filters.size(), size_t(spectrum.bins()));
  for (uint32_t i = 0; i < spectrum.bins(); ++i) {
    CHECK_EQ(want_filters[i].size(), size_t(kTower.bands));
    for (uint32_t j = 0; j < kTower.bands; ++j)
      CHECK(filters[size_t(i) * kTower.bands + j] == want_filters[i][j].get<float>());
  }
  std::printf("mel filters: [201][128] bitwise\n");

  size_t features = 0, off = 0;
  for (const auto& c : fixture.at("clips")) {
    const auto samples = c.at("samples").get<std::vector<float>>();
    const size_t t = mqb::media_tower::audio::frames(kTower, samples.size());
    CHECK_EQ(t, c.at("frames").get<size_t>());
    CHECK_EQ(mqb::media_tower::audio::rows(kTower, samples.size()), c.at("tokens").get<size_t>());
    const std::vector<float> mel = spectrum.log_mel(samples);
    const std::vector<uint16_t> feat = spectrum.features(samples);
    const auto& want = c.at("log_mel");
    CHECK_EQ(want.size(), t);
    double worst = 0;
    size_t clip_off = 0;
    for (size_t r = 0; r < t; ++r)
      for (uint32_t j = 0; j < kTower.bands; ++j) {
        const float w = want[r][j].get<float>();
        worst = std::max(worst, std::fabs(double(mel[r * kTower.bands + j]) - double(w)));
        const int d = ulps16(feat[r * kTower.bands + j], bf16(w));
        CHECK(d <= 1);
        clip_off += size_t(d);
      }
    std::printf("  %5zu samples: %zu frames, %zu tokens, largest fp32 difference %.3g, %zu of %zu bf16 features 1 ulp"
                " off\n", samples.size(), t, mqb::media_tower::audio::rows(kTower, samples.size()), worst, clip_off, t * kTower.bands);
    CHECK(worst <= 2e-6);   // measured 5.4e-7 at 4,800 samples
    features += t * kTower.bands;
    off += clip_off;
  }
  CHECK(off * 1000 <= features);
  std::printf("log-mel: d1's counts, %zu of %zu bf16 features 1 ulp off\nPASS\n", off, features);
  return 0;
}
