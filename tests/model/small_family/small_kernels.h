#pragma once
// What the small test family and its drafter compute with, and how their kernels in host code reach card memory: the
// model's arithmetic, one value at a time, the rows that cross between the cards, and the module that
// names the kernels.
#include <array>
#include <cstdint>
#include <span>
#include <string>

#include "l0/cmdlist.h"
#include "l0/module.h"
#include "l0/ze_null.h"
#include "model/model_family.h"
#include "model/small_family/small_family.h"

namespace small {

// --- the arithmetic ------------------------------------------------------------------------------------------------

constexpr uint32_t embed(uint32_t id) { return id * 0x9E3779B1u + 0x7F4A7C15u; }
// A K/V row's part of one head. Its low six bits are the row's id in another form, so that a row names its id on every
// card and at both widths.
constexpr uint32_t key_of(uint32_t x, uint32_t head, uint32_t width) {
  const uint32_t k = ((x >> 3) * (2 * head + 3) ^ (x >> 17)) << 6 | ((x + 5 * head) & 63u);
  return width == 1 ? k & 0xFFu : k;
}
constexpr uint32_t id_of(uint32_t key, uint32_t head) {
  uint32_t id = 0;
  while (((embed(id) + 5 * head) ^ key) & 63u) ++id;
  return id;
}
static_assert(id_of(key_of(embed(17), 3, 1), 3) == 17 && id_of(key_of(embed(63), 0, 4), 0) == 63);
constexpr uint32_t attend(uint32_t key, uint32_t pos, uint32_t head) { return key * (2 * pos + 1 + head); }
constexpr uint32_t head_state(uint32_t g, uint32_t x, uint32_t head) { return g * 3 + x + head; }
constexpr uint32_t recur(uint32_t s, uint32_t x) { return s * 5 + x; }
constexpr float logit(uint32_t x, uint32_t s, uint32_t id) {
  uint32_t v = (x ^ s * 0x85EBCA6Bu) + id * 0xC2B2AE35u;
  v = (v ^ v >> 15) * 0x27D4EB2Fu;
  return float((v ^ v >> 13) >> 8);
}
constexpr uint32_t width_of(model::KvForm kv) { return kv == model::KvForm::Int8 ? 1 : 4; }
// The routed experts over a row's embedding x: two of sixteen by x and one more for every row, each a sum over an inner
// width that the cards cut between them (small_experts.h).
constexpr uint32_t kExperts = 16, kChosen = 2, kSlots = kChosen + 1, kInner = 4;
constexpr uint32_t up_of(uint32_t e, uint32_t i) { return (e * 0x9E3779B1u + i * 0x85EBCA6Bu) | 1u; }
constexpr uint32_t down_of(uint32_t e, uint32_t i) { return e * 0xC2B2AE35u ^ i * 0x27D4EB2Fu; }
constexpr std::array<uint32_t, kChosen> chosen_by(uint32_t x) {
  const uint32_t a = x >> 7 & 15;
  return {a, (a + 1 + (x >> 13) % 15) & 15};
}
constexpr uint32_t experts_of(uint32_t x) {
  uint32_t sum = 0;
  for (const uint32_t e : {chosen_by(x)[0], chosen_by(x)[1], kExperts})
    for (uint32_t i = 0; i < kInner; ++i) sum += (x * up_of(e, i)) ^ down_of(e, i);
  return sum;
}
struct Hidden {   // behind the last id of a history: what the head reads, and what the first layer read
  uint32_t x = 0, s = 0, in = 0;
};
class Walk {   // the model over a history, a row at a time
 public:
  explicit Walk(uint32_t width) : width_(width) {}
  const Hidden& next(uint32_t id) {
    out_.in = embed(id);
    out_.x = out_.in + experts_of(out_.in);
    for (uint32_t h = 0; h < kHeads; ++h) {
      sum_[h] += attend(key_of(out_.in, h, width_), at_, h);
      g_[h] = head_state(g_[h], out_.in, h);
      out_.x += sum_[h] + g_[h];
    }
    out_.s = recur(out_.s, out_.x);
    ++at_;
    return out_;
  }
  const Hidden& now() const { return out_; }

 private:
  uint32_t width_, at_ = 0;
  Hidden out_{};
  std::array<uint32_t, kHeads> g_{}, sum_{};
};
inline Hidden hidden_of(std::span<const uint32_t> history, uint32_t width) {
  Walk w(width);
  for (uint32_t id : history) w.next(id);
  return w.now();
}
using Tap = std::array<uint32_t, 2>;   // a row's two slots

// --- card memory from a kernel ---------------------------------------------------------------------------------------

template <class T>
T get(const uint8_t* p) {
  T v;
  ze_null::read(p, &v, sizeof v);
  return v;
}
template <class T>
void put(uint8_t* p, const T& v) {
  ze_null::write(p, &v, sizeof v);
}

// --- the crossing ----------------------------------------------------------------------------------------------------

// The rows of `partial` ([kMaxRows] words) to every other card, and theirs added to it, over landing `l`: a launch a
// card each way. A card that sends to nobody (one card) records nothing.
void send(l0::Module& m, l0::CmdList& into, void* partial, const model::CardSeat::Landing& l);
void take(l0::Module& m, l0::CmdList& into, void* partial, const model::CardSeat::Landing& l);
void crossing_kernels();   // gives the stand-in driver the two

std::string module_file();   // the file of the kernels' module: the stand-in compiles nothing, any bytes are a binary

}  // namespace small
