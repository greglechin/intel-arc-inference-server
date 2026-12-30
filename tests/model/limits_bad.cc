// Not built: the model_limits_refusal tests run the compiler over this file, a CASE each, and hold its message. A
// model's settings against its plug-in's limits with one of them lowered, a struct with a field that names no holder, a
// drafter's entry with another width, and experts asked of a CPU without arithmetic for them.
#include "model/settings.h"
#if CASE == 1
#include "model/inkling2/limits.h"
#elif CASE == 2
#include "model/qwen38/limits.h"
#elif CASE == 3
#include "model/qwen4/limits.h"
#elif CASE == 4
#include "model/muse15/limits.h"
#elif CASE == 6 || CASE == 7
#include "model/qwen4/limits.h"
#endif

using namespace model;

#if CASE == 1   // a number
constexpr Limits kLowered = [] {
  Limits l = inkling2::kLimits;
  l.by.v[1]->rows_l0 = 4096;
  return l;
}();
constexpr Check kCheck = fits(kInkling2, "src/model/inkling2/config.jsonc", kLowered);
#elif CASE == 2   // true or false, outside every number of cards
constexpr Limits kLowered = [] {
  Limits l = q38::kLimits;
  l.by.v[0]->trees = false;
  return l;
}();
constexpr Check kCheck = fits(kQwen38, "src/model/qwen38/config.jsonc", kLowered);
#elif CASE == 3   // a form
constexpr Limits kLowered = [] {
  Limits l = qwen4::kLimits;
  l.by.v[1]->sums_l0_int8 = Forms(SumForm::Bf16);
  return l;
}();
constexpr Check kCheck = fits(kQwen4, "src/model/qwen4/config.jsonc", kLowered);
#elif CASE == 4   // a number of cards
constexpr Limits kLowered = [] {
  Limits l = muse::kLimits;
  l.by.v[1].reset();
  return l;
}();
constexpr Check kCheck = fits(kMuse15, "src/model/muse15/config.jsonc", kLowered);
#elif CASE == 5   // a field without a holder
struct Bare {
  uint32_t rows = 0;
};
constexpr Check kCheck = held<Bare>("tests/model/limits_bad.cc");
#elif CASE == 6   // a drafter no kernels are compiled for
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  s.drafters.v[0].inter = 7680;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#elif CASE == 7   // experts on a CPU that has no arithmetic for them
constexpr Settings kOther = [] {
  Settings s = kQwen4;
  s.experts->host = mqb::experts::HostMode::Cpu;
  return s;
}();
constexpr Check kCheck = fits(kOther, "src/model/qwen4/config.jsonc", qwen4::kLimits);
#endif
static_assert(kCheck.ok, kCheck.error);

int main() { return 0; }
