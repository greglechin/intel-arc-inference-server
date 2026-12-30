#include "mqb/media_tower/audio/log_mel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>

#include "common/parallel_for.h"

namespace mqb::media_tower::audio {
namespace {

using cplx = std::complex<double>;

// a x b of finite values: std::complex's operator* without its call for NaN operands, the same bits
cplx mul(cplx a, cplx b) {
  return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

// transformers.audio_utils: hertz_to_mel / mel_to_hertz with mel_scale="slaney"
double hertz_to_mel(double freq) {
  const double logstep = 27.0 / std::log(6.4);
  double mels = 3.0 * freq / 200.0;
  if (freq >= 1000.0) mels = 15.0 + std::log(freq / 1000.0) * logstep;
  return mels;
}

double mel_to_hertz(double mels) {
  const double logstep = std::log(6.4) / 27.0;
  double freq = 200.0 * mels / 3.0;
  if (mels >= 15.0) freq = 1000.0 * std::exp(logstep * (mels - 15.0));
  return freq;
}

uint16_t bf16(float v) {   // round to nearest even (the features are finite)
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

LogMel::LogMel(const AudioTower& tower) : t_(tower), bins_(tower.window / 2 + 1) {
  uint32_t left = t_.window;
  for (const uint32_t p : {4u, 2u, 3u, 5u})
    for (; left % p == 0; left /= p) factors_.push_back(p);
  if (left != 1) throw std::invalid_argument("a spectrum's window is a product of 2, 3 and 5, not " + std::to_string(t_.window));
  const double n = t_.window;
  // torch.hann_window (periodic): cos of i x fp32(2 pi / window) in fp32, x -0.5, + 0.5
  const float c = float(std::numbers::pi * 2.0 / n);
  for (uint32_t i = 0; i < t_.window; ++i) {
    const double a = 2.0 * std::numbers::pi * double(i) / n;
    twiddles_.emplace_back(std::cos(a), -std::sin(a));
    window_.push_back(std::cos(float(i) * c) * -0.5f + 0.5f);
  }
  const uint32_t bands = t_.bands, points = bands + 2;
  const double top = double(t_.rate) / 2.0, mel_max = hertz_to_mel(top), mel_min = hertz_to_mel(0.0);
  const double step = (mel_max - mel_min) / double(points - 1);   // np.linspace(mel_min, mel_max, bands + 2)
  std::vector<double> freqs(points), diff(points - 1);
  for (uint32_t i = 0; i < points; ++i) freqs[i] = mel_to_hertz(double(i) * step + mel_min);
  freqs[points - 1] = mel_to_hertz(mel_max);
  for (uint32_t j = 0; j + 1 < points; ++j) diff[j] = freqs[j + 1] - freqs[j];
  filters_.resize(size_t(bins_) * bands);
  for (uint32_t i = 0; i < bins_; ++i) {
    const double at = double(i) * (top / double(bins_ - 1));   // np.linspace(0, rate / 2, bins)
    for (uint32_t j = 0; j < bands; ++j) {
      const double down = -(freqs[j] - at) / diff[j], up = (freqs[j + 2] - at) / diff[j + 1];
      const double v = std::max(0.0, std::min(down, up)) * (2.0 / (freqs[j + 2] - freqs[j]));
      filters_[size_t(i) * bands + j] = float(v);
    }
  }
  for (uint32_t j = 0; j < bands; ++j) {
    uint32_t lo = bins_, hi = 0;
    for (uint32_t i = 0; i < bins_; ++i)
      if (filters_[size_t(i) * bands + j] != 0.0f) lo = std::min(lo, i), hi = i + 1;
    lo_.push_back(std::min(lo, hi));
    hi_.push_back(hi);
  }
}

// out[k] = sum over n < len of in[n x stride] W_len^(n k), decimation in time over factors_[level..]
void LogMel::fft(const cplx* in, size_t stride, cplx* out, size_t len, size_t level) const {
  if (len == 1) {
    out[0] = in[0];
    return;
  }
  const size_t N = t_.window, p = factors_[level], m = len / p, step = N / len;
  for (size_t q = 0; q < p; ++q) fft(in + q * stride, stride * p, out + q * m, m, level + 1);
  std::array<cplx, 5> y;
  for (size_t k = 0; k < m; ++k) {
    for (size_t q = 0; q < p; ++q) y[q] = mul(out[q * m + k], twiddles_[(q * k * step) % N]);
    for (size_t s = 0; s < p; ++s) {
      cplx sum = y[0];
      for (size_t q = 1; q < p; ++q) sum += mul(y[q], twiddles_[(q * s * m * step) % N]);
      out[k + s * m] = sum;
    }
  }
}

std::vector<float> LogMel::log_mel(std::span<const float> samples) const {
  const size_t t = frames(t_, samples.size()), N = t_.window, bands = t_.bands;
  const float floor = float(t_.floor);
  std::vector<float> out(t * bands);
  constexpr size_t kFramesPerTask = 64;   // the frames share nothing
  common::parallel_for((t + kFramesPerTask - 1) / kFramesPerTask, 0, [&](size_t task) {
    std::vector<cplx> in(N), spectrum(N);
    std::vector<float> power(bins_);
    for (size_t f = task * kFramesPerTask; f < std::min(t, (task + 1) * kFramesPerTask); ++f) {
      const size_t at = f * t_.hop;
      for (size_t n = 0; n < N; ++n)
        in[n] = cplx(at + n < samples.size() ? double(samples[at + n]) * double(window_[n]) : 0.0, 0.0);
      fft(in.data(), 1, spectrum.data(), N, 0);
      for (uint32_t k = 0; k < bins_; ++k) {
        const float mag = float(std::hypot(spectrum[k].real(), spectrum[k].imag()));
        power[k] = mag * mag;
      }
      for (size_t j = 0; j < bands; ++j) {
        double sum = 0.0;
        for (uint32_t i = lo_[j]; i < hi_[j]; ++i) sum += double(filters_[size_t(i) * bands + j]) * double(power[i]);
        const float lg = std::max(float(std::log10(double(float(sum)))), floor);
        out[f * bands + j] = (lg + 4.0f) / 4.0f;
      }
    }
  });
  return out;
}

std::vector<uint16_t> LogMel::features(std::span<const float> samples) const {
  const std::vector<float> mel = log_mel(samples);
  std::vector<uint16_t> out(mel.size());
  for (size_t i = 0; i < mel.size(); ++i) out[i] = bf16(mel[i]);
  return out;
}

}  // namespace mqb::media_tower::audio
