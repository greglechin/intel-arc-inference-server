#pragma once
// A clip as a sound encoder's processor hears it: its channels averaged to mono, then resampled to the rate the spectrum
// is taken at with torchaudio's default filter (a Hann-windowed sinc over 6 zero crossings, cut at 0.99 of the lower
// Nyquist, one filter a phase of the reduced ratio), built as torch builds it.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "mqb/media_tower/audio/decode.h"

namespace mqb::media_tower::audio {

// The largest input step `old` of a rate's reduced ratio to the target (rate / gcd) this server resamples: each output
// sample costs about `old` + 12 x rate / target products and the filter holds `new` x that many taps, so to 16 kHz a rate
// prime to it (44,099 Hz: old 44,099, 706 M taps) is refused. Every common rate is far inside: 44.1, 22.05, 11.025 and
// 88.2 kHz have old 441, 48 and 96 kHz 3 and 6.
inline constexpr uint32_t kMaxResampleStep = 1000;

// The channels averaged as numpy does it (its float32 mean over the channel axis: summed in channel order
// from 0, then divided by the channel count); a mono clip's samples as they are.
std::vector<float> mono(const Clip& clip);

// The output length kept: ceil(new x n / old) of the reduced ratio.
size_t resampled_length(size_t n, uint32_t rate, uint32_t target);

// `samples` at `rate` -> `target` with that filter: the taps built in fp32 exactly as torch code builds them (the same
// arange values, clamp, cos^2 window, sin(t) / t with 1 at 0), applied as its strided convolution (each output a sum
// over the taps in double, rounded to fp32 once: torch's fp32 sum differs from it in the last bits). `rate` ==
// `target`: the samples unchanged. Refused when the reduced ratio's step passes kMaxResampleStep.
std::vector<float> resample(std::span<const float> samples, uint32_t rate, uint32_t target);

// mono, then resampled to `target`: what a processor reads from a clip.
std::vector<float> to_rate(const Clip& clip, uint32_t target);

}  // namespace mqb::media_tower::audio
