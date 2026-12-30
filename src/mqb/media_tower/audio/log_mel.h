#pragma once
// A clip's log-mel spectrum on the host, at a tower's settings (AudioTower: rate, window, hop, bands, floor, stride):
//
// - padding: right zeros to whole frames (one window at least);
// - the STFT: each Hann-windowed frame's real DFT (center off, window / 2 + 1 bins) in double, by a mixed-radix FFT, with
//   the window torch builds (fp32 cos of n x fp32(2 pi / window), x -0.5 + 0.5);
// - the power: |X| rounded to fp32, then squared in fp32 (torch's abs then square);
// - the mel: the slaney filters from 0 to half the rate built in double as transformers' mel_filter_bank builds them, cast
//   to fp32, summed against the fp32 powers in double and rounded to fp32;
// - log10 (in double, rounded to fp32), clamped at the floor, (x + 4) / 4 in fp32, then one bf16 rounding (the encoder's
//   input cast).
//
// The frames are independent and run over half the hardware threads (common::parallel_for), as the resampler's output
// samples do.
//
// torch's fp32 STFT sums in its own order, so a feature here can differ from the reference by one bf16 ulp where its
// exact value sits within torch's fp32 error of a rounding boundary: the front end is held by a count (at most 1 in
// 1,000 features off, each by one ulp), the filters bitwise.
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "mqb/media_tower/settings.h"

namespace mqb::media_tower::audio {

// Of `samples` samples: with the zeros behind them, in frames, and in the encoder's rows.
constexpr size_t padded_length(const AudioTower& t, size_t samples) {
  if (samples < t.window) return t.window;
  const size_t r = (samples - t.window) % t.hop;
  return samples + (r ? t.hop - r : 0);
}
constexpr size_t frames(const AudioTower& t, size_t samples) { return 1 + (padded_length(t, samples) - t.window) / t.hop; }
constexpr size_t rows(const AudioTower& t, size_t samples) { return (frames(t, samples) + t.stride - 1) / t.stride; }

class LogMel {
 public:
  // Throws std::invalid_argument for a window that is no product of 2, 3 and 5.
  explicit LogMel(const AudioTower& tower);
  uint32_t bins() const { return bins_; }
  // mel_filter_bank(norm="slaney", mel_scale="slaney") in fp32, [bins][bands] as it is laid out (frequency bin major)
  const std::vector<float>& filters() const { return filters_; }
  // The fp32 log-mel of mono samples at the tower's rate, time-major [frames][bands] (before the bf16 cast)
  std::vector<float> log_mel(std::span<const float> samples) const;
  // The encoder's input: log_mel rounded to bf16 (round to nearest even), [frames][bands]
  std::vector<uint16_t> features(std::span<const float> samples) const;

 private:
  using cplx = std::complex<double>;
  void fft(const cplx* in, size_t stride, cplx* out, size_t len, size_t level) const;
  AudioTower t_;
  uint32_t bins_;
  std::vector<uint32_t> factors_;      // of the window: fours first
  std::vector<cplx> twiddles_;         // exp(-2 pi i m / window)
  std::vector<float> window_, filters_;
  std::vector<uint32_t> lo_, hi_;      // each band's nonzero bins [lo, hi)
};

}  // namespace mqb::media_tower::audio
