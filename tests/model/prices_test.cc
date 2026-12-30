// The times of the models' settings as the rounds read them (mqb/engine/sides/prices.h): entries met, the line between
// two of them, nothing past a step's widest, the time of the widest pass held, trees dearer than chains. Host only.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "check.h"
#include "model/settings.h"
#include "mqb/engine/sides/prices.h"

namespace {
using mqb::berghain::Timed;
using model::KvForm;

double at(const std::vector<Timed>& t, uint32_t requests, uint32_t depth) {
  for (const Timed& x : t)
    if (x.requests == requests && x.depth == depth) return x.ms;
  return -1;
}
}  // namespace

int main() {
  const model::Prices& one = model::kQwen38.prices.at(1);
  CHECK_NEAR(at(mqb::engine::step_ms(one, 8, false, KvForm::Bf16), 1, 4096), 31.2, 1e-9);
  CHECK_NEAR(at(mqb::engine::step_ms(one, 6, false, KvForm::Int8), 1, 24000), (31.6 + 33.7) / 2, 1e-9);
  CHECK_NEAR(at(mqb::engine::step_ms(one, 16, true, KvForm::Bf16), 1, 4096), 37.6, 1e-9);
  CHECK(mqb::engine::step_ms(one, 64, false, KvForm::Bf16).empty());
  const model::Prices& shared = model::kQwen4.prices.at(2);
  const std::vector<Timed> s = mqb::engine::step_ms(shared, 16, false, KvForm::Bf16);
  CHECK_NEAR(at(s, 9, 0), 14.9, 1e-9);
  CHECK_NEAR(at(s, 2, 0), 13.64, 1e-9);
  CHECK_NEAR(at(s, 1, 0), -1, 1e-9);   // one request's entries end at 8 rows
  const mqb::speculation::PassTable table{.lists = {{.rows = 8}, {.rows = 24}, {.rows = 64}}};
  const std::vector<Timed> p = mqb::engine::pass_ms(one, mqb::speculation::kDFlash2, table);
  CHECK_EQ(p.size(), size_t(5));   // one time for 8 rows, one a depth for the others
  for (const Timed& t : p) CHECK(t.rows == 8 ? t.ms == 3.44 : t.rows == 24 ? t.ms > 4.3 && t.ms < 5.9 : t.ms >= 5.8);
  CHECK(mqb::engine::pass_ms(one, mqb::speculation::kDSpark, table).empty());
  // the MTP head's one pass for sixteen requests: a time of its own, above that of four and below four passes of four
  const mqb::speculation::PassTable steps{.lists = {{.rows = 1}, {.rows = 4}, {.rows = 8}, {.rows = 16}}};
  for (const model::Settings* m : {&model::kQwen4, &model::kFlashNext}) {
    const std::vector<Timed> t = mqb::engine::pass_ms(m->prices.at(2), mqb::speculation::kMtp, steps);
    CHECK_EQ(t.size(), steps.lists.size());
    CHECK(std::ranges::is_sorted(t, {}, &Timed::ms) && t[1].ms < t[3].ms && t[3].ms < 4 * t[1].ms);
  }
  for (const model::Settings* m : model::kAllSettings)
    for (const uint32_t cards : model::kSplits)
      if (const model::Prices* prices = m->prices.find(cards)) {
        for (const auto pass : {model::PromptPass::L0, model::PromptPass::L0Int8})
          CHECK(std::ranges::is_sorted(mqb::engine::call_ms(*prices, pass), {}, &Timed::ms));
        CHECK_EQ(mqb::engine::step_ms(*prices, 1, false, KvForm::Bf16).empty(), m == &model::kD1);   // it does not write
      }
  std::printf("prices_test OK\n");
}
