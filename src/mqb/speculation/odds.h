#pragma once
// The odds of what a drafter offers: how often a draft is the id the model writes. Host arithmetic for every kind.
//
// Before a pass a request's odds are its own kept rate by position (Rate). After a pass a kind with scores gives each
// candidate of a row odds from the row's scores through one curve a source (Curve), which learns from what the model
// keeps; a kind without scores keeps the rate; a step drafter's probability of its drafted id goes through the
// curve. The draft made of them is a mqb::draft_tree::DraftTree.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "common/noise.h"

namespace mqb::speculation {

// How often a candidate is the model's id, given the odds its row's scores state: softmax(sharp x scores) states
// odds, the curve maps them to the measured ones (straight lines between its points, from {0, 0} to {1, 1}), and
// observe() moves the curve by what the model keeps. The measured odds also hold that the id may be none of a row's
// candidates.
class Curve {
 public:
  static constexpr uint32_t kPoints = 12;
  using Points = std::array<std::pair<double, double>, kPoints>;   // {stated, measured}, both rising
  // Measured on 66,000 draft rows of 40 answers of a block drafter with pair scores, greedy and sampled; it states
  // the other block drafters' odds within a few per cent.
  static constexpr Points kStart{{{0.014, 0.009},
                                  {0.032, 0.0205},
                                  {0.071, 0.0525},
                                  {0.142, 0.103},
                                  {0.265, 0.197},
                                  {0.418, 0.32},
                                  {0.6, 0.508},
                                  {0.777, 0.685},
                                  {0.906, 0.834},
                                  {0.976, 0.944},
                                  {0.9985, 0.996},
                                  {1.0, 0.9999}}};
  // The same stated odds as they are: for scores that are a distribution's logits.
  static constexpr Points kPlain{{{0.014, 0.014},
                                  {0.032, 0.032},
                                  {0.071, 0.071},
                                  {0.142, 0.142},
                                  {0.265, 0.265},
                                  {0.418, 0.418},
                                  {0.6, 0.6},
                                  {0.777, 0.777},
                                  {0.906, 0.906},
                                  {0.976, 0.976},
                                  {0.9985, 0.9985},
                                  {1.0, 1.0}}};
  static constexpr double kStartWeight = 200;   // a point's start is worth this many observed candidates
  static constexpr double kDecay = 0.998;       // of what a point has observed, a candidate it observes

  explicit Curve(double sharpness = 0.7, const Points& start = kStart) : sharp(sharpness), start_(start), at_(start) {}

  double sharp;
  double measured(double stated) const {
    const auto [i, f] = place(stated, [&](uint32_t k) { return at_[k].first; });
    const double lo = i ? at_[i - 1].second : 0.0;
    return lo + f * (at_[i].second - lo);
  }
  // A candidate of measured odds `p` whose sender was the model's id: whether it was the model's next.
  void observe(double p, bool hit) {
    const auto [i, f] = place(p, [&](uint32_t k) { return at_[k].second; });
    if (i > 0) learn(i - 1, 1.0 - f, hit);
    learn(i, f, hit);
    double last = 0.0;   // the curve keeps rising: a likelier candidate stays the likelier
    for (uint32_t k = 0; k < kPoints; ++k) {
      const double y = (start_[k].second * kStartWeight + hits_[k]) / (kStartWeight + seen_[k]);
      last = at_[k].second = std::max(y, last + 1e-9);
    }
  }

 private:
  // the point at or after x and how far x is from the one before it
  template <class X>
  static std::pair<uint32_t, double> place(double x, X&& at) {
    double lo = 0.0;
    for (uint32_t k = 0; k < kPoints; ++k) {
      const double hi = at(k);
      if (x <= hi || k + 1 == kPoints) return {k, std::clamp((x - lo) / (hi - lo), 0.0, 1.0)};
      lo = hi;
    }
    return {kPoints - 1, 1.0};
  }
  void learn(uint32_t k, double weight, bool hit) {
    hits_[k] = hits_[k] * kDecay + (hit ? weight : 0.0);
    seen_[k] = seen_[k] * kDecay + weight;
  }
  Points start_, at_;
  std::array<double, kPoints> hits_{}, seen_{};
};

// A request's kept rate by position: how often its draft j stood when draft j - 1 did. It starts at kStart, worth
// kStartWeight drafts, and forgets slowly.
class Rate {
 public:
  static constexpr uint32_t kDepth = 16;
  static constexpr double kStart = 0.8, kStartWeight = 10, kDecay = 0.98;
  double at(uint32_t j) const {
    j = std::min(j, kDepth - 1);
    return (kStart * kStartWeight + hits_[j]) / (kStartWeight + seen_[j]);
  }
  void observe(uint32_t j, bool hit) {
    j = std::min(j, kDepth - 1);
    hits_[j] = hits_[j] * kDecay + (hit ? 1.0 : 0.0);
    seen_[j] = seen_[j] * kDecay + 1.0;
  }
  // The odds that drafts 0..j all stand, j < n.
  void chain(uint32_t n, std::vector<double>& out) const {
    out.clear();
    double all = 1.0;
    for (uint32_t j = 0; j < n; ++j) out.push_back(all *= at(j));
  }

 private:
  std::array<double, kDepth> hits_{}, seen_{};
};

// The walk's salt: draft j of a block is keyed at the anchor's position + j + kNoiseSalt, the noise the model's
// sampler draws row j with.
inline constexpr uint32_t kNoiseSalt = 1u << 30;

// A draft row's `width` scores as each candidate's measured odds. `unit`: the scores' unit. A sampled
// request's row (T > 0) is read as the walk reads it and as the model draws there: score / T plus the noise of the
// row's position and each id.
struct RowOdds {
  const Curve& curve;
  uint32_t width = 16;
  float unit = 1.0f, T = 0.0f;
  uint64_t seed = 0;
  uint32_t pos = 0;   // the anchor's position

  void operator()(uint32_t j, const uint32_t* cand, const float* s, double* out) const {
    double x[64], top = -INFINITY, sum = 0.0;
    for (uint32_t c = 0; c < width; ++c) {
      x[c] = double(s[c]) / unit;
      if (T > 0.0f) {
        const float u = common::murmur3_uniform(seed, pos + j + kNoiseSalt, cand[c]);
        x[c] = x[c] / T - std::log(-std::log1p(-double(u)));
      }
      x[c] = std::isnan(x[c]) ? -INFINITY : x[c] * curve.sharp;
      top = std::max(top, x[c]);
    }
    for (uint32_t c = 0; c < width; ++c) sum += x[c] = std::exp(x[c] - top);
    for (uint32_t c = 0; c < width; ++c) out[c] = curve.measured(x[c] / sum);
  }
};

// A card's part of a row: the logits of the ids from `first` on.
struct RowShare {
  uint32_t first = 0;
  std::span<const float> logits{};
};
struct Drawn {
  uint32_t id = 0;
  float p = 0.0f;
};
// A drafting layer's draw at a row's position over the whole softmax at `temperature` (> 0), the row in its cards'
// shares: the id with the largest logit / temperature + g (the noise of the model's own draw there), the first of
// equals, and p, its share of the softmax over these sums. An id whose sum is more than 16 under the largest seen is
// left out of p's: it weighs under 2e-7 of the drawn one.
inline Drawn draw_shares(std::span<const RowShare> shares, float temperature, uint64_t seed, uint32_t pos) {
  constexpr size_t kBlock = 64;
  constexpr double kFar = 16.0;
  float most = -INFINITY;
  for (const RowShare& s : shares)
    for (const float l : s.logits) most = std::max(most, l);
  const double T = temperature;
  std::vector<double> x;
  Drawn d;
  double top = -INFINITY;
  std::array<float, kBlock> u;
  for (const RowShare& s : shares)
    for (size_t b = 0; b < s.logits.size(); b += kBlock) {
      const size_t m = std::min(kBlock, s.logits.size() - b);
      for (size_t i = 0; i < m; ++i) u[i] = common::murmur3_uniform(seed, pos + kNoiseSalt, s.first + uint32_t(b + i));
      for (size_t i = 0; i < m; ++i) {
        const double z = (s.logits[b + i] - most) / T;
        // g = -log(-log1p(-u)) stays under -log(u), and u is at least two to its exponent: most ids of a vocabulary end
        // here, without a logarithm
        const int e = int(std::bit_cast<uint32_t>(u[i]) >> 23) - 127;
        if (!(z - double(e) * 0.6931471805599454 >= top - kFar)) continue;
        x.push_back(z - std::log(-std::log1p(-double(u[i]))));
        if (x.back() > top) top = x.back(), d.id = s.first + uint32_t(b + i);
      }
    }
  double sum = 0.0;
  for (const double v : x) sum += std::exp(v - top);
  d.p = sum > 0.0 ? float(1.0 / sum) : 0.0f;
  return d;
}

}  // namespace mqb::speculation
