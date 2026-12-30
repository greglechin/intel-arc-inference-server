// The models' cuts of a prompt (settings prompt.cut.<cards>, model/settings.h) as XMXCaesar reads them
// (mqb/prefill/cut.h's cut_of). Host only.
//   1. Every number a model's settings give its cut changes a plan or what the rounds are told: none is there for show.
//      A value of one pass changes that pass alone.
//   2. The chunks in flight are the exchange's, one on one card; under --deterministic the int8 pass is cut as the
//      lossless one.
//   3. Qwen4's and Flash-Next's chunk rows on two cards are a quarter of a long prompt, up to 16,384 rows.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <meta>
#include <string>
#include <type_traits>
#include <vector>

#include "check.h"
#include "common/jsonc_reflect.h"
#include "model/settings.h"
#include "mqb/prefill/cut.h"

namespace {

mqb::prefill::Plan plan_of(const std::vector<mqb::prefill::RunAt>& runs, const mqb::prefill::Cut& cut,
                           const mqb::prefill::Room& room) {
  const mqb::prefill::PlanAsk ask{runs, mqb::prefill::Pass::L0, 2, room, 0, 0, 1u << 20};
  CHECK(mqb::prefill::refused(ask, cut).empty());
  return mqb::prefill::plan(ask, cut, [](uint32_t rows, uint32_t) { return mqb::fiber::UbersMeerFiber::whole(1, rows); });
}

// What a cut answers: what the rounds are told, the snapshot points, and the plans of one run and of two.
std::string answers(const model::Settings& s, uint32_t cards, mqb::prefill::Pass pass, uint32_t room_rows) {
  const mqb::prefill::Cut cut = mqb::prefill::cut_of(s, cards, pass, false);
  const mqb::prefill::Room room{.rows = room_rows, .requests = 64, .image = true};
  const mqb::prefill::Facts f = mqb::prefill::facts(cut, room);
  std::string out;
  const auto add = [&](uint32_t v) { out += std::to_string(v) + ","; };
  // (stride, tail and margin reach the rounds through next_point alone)
  for (const uint32_t v : {f.most_rows, f.least_rows, f.requests, f.block, f.grid, uint32_t(f.reads_on)}) add(v);
  for (const uint32_t end : {960u, 1033u, 2060u, 4097u, 5000u, 9100u, 40000u, 70001u, 200000u})
    for (uint32_t at = 0; at < end;) add(at = mqb::prefill::next_point(f, at, end));
  for (const uint32_t n : {100u, 700u, 1000u, 1100u, 1500u, 2100u, 4200u, 4500u, 5500u, 6000u, 9000u, 12100u, 20000u, 33000u, 50000u,
                           65536u, 100000u, 140000u}) {
    std::vector<std::vector<mqb::prefill::RunAt>> calls{{{.request = 0, .n = n}}};
    if (cut.runs > 1) calls.push_back({{.request = 0, .n = n / 3}, {.request = 1, .n = n - n / 3}});
    for (const uint32_t last : {300u, 600u})   // a short run that a chunk's end falls into
      if (cut.runs > 1 && n > last) calls.push_back({{.request = 0, .n = n - last}, {.request = 1, .n = last}});
    // a snapshot point 100 rows before a run's end: in an image, or the end of a walk
    const uint32_t point[1] = {n > 200 ? n - 100 : 0};
    if (point[0] != 0) calls.push_back({{.request = 0, .n = n, .snaps = point}});
    const uint32_t far[1] = {n > 6000 ? n - 6000 : 0};   // ... and one 6,000 rows before it
    if (far[0] != 0) calls.push_back({{.request = 0, .n = n, .snaps = far}});
    for (const auto& runs : calls) {
      for (const mqb::prefill::Chunk& c : plan_of(runs, cut, room).chunks)
        for (const mqb::prefill::Part& t : c.parts) add(c.walk), add(c.index), add(t.run), add(t.rows);
      out += ";";
    }
  }
  return out;
}

uint32_t cut_values() {
  using mqb::prefill::Pass;
  uint32_t values = 0;
  for (const model::Settings* m : model::kAllSettings)
    for (size_t i = 0; i < m->prompt.cut.v.size(); ++i) {
      if (!m->prompt.cut.v[i]) continue;
      const uint32_t cards = model::BySplit<model::Cut>::kKeys[i];
      uint32_t room = 32768;   // room for twice the model's longest chunk: a changed length shows
      for (const auto& step : m->prompt.cut.v[i]->rows) room = std::max(room, 2 * step.rows);
      const std::string l0 = answers(*m, cards, Pass::L0, room), l0_int8 = answers(*m, cards, Pass::L0Int8, room);
      const auto changes = [&](const std::string& what, bool lossless, bool int8, auto&& set) {
        model::Settings other = *m;
        set(*other.prompt.cut.v[i]);
        const bool a = answers(other, cards, Pass::L0, room) != l0, b = answers(other, cards, Pass::L0Int8, room) != l0_int8;
        if (lossless && int8 ? !(a || b) : a != lossless || b != int8) {
          std::fprintf(stderr, "%.*s: cut.%u.%s changes %s\n", int(m->name.size()), m->name.data(), cards, what.c_str(),
                       a || b ? "the other pass" : "nothing");
          std::exit(1);
        }
        ++values;
      };
      const model::Cut& now = *m->prompt.cut.v[i];
      for (size_t r = 0; r < now.rows.size(); ++r) {
        if (r != 0) changes("rows.from", true, true, [&](model::Cut& c) { c.rows.v[r].from *= 2; });
        changes("rows.rows", true, true, [&](model::Cut& c) { c.rows.v[r].rows *= 2; });
      }
      if (now.wide_l0_int8)
        for (size_t r = 0; r < now.wide_l0_int8->rows.size(); ++r)
          changes("wide_l0_int8.rows.rows", false, true, [&](model::Cut& c) { c.wide_l0_int8->rows.v[r].rows /= 2; });
      changes("joined", true, true, [](model::Cut& c) { c.joined = !c.joined; });
      template for (constexpr std::meta::info f : common::jsonc::members<model::Cut>()) {
        const std::string name(std::meta::identifier_of(f));
        if constexpr (std::is_same_v<typename [:std::meta::type_of(f):], uint32_t>) {
          if (now.[:f:] != 0) changes(name, true, true, [](model::Cut& c) { c.[:f:] *= 2; });
        } else if constexpr (std::is_same_v<typename [:std::meta::type_of(f):], model::CutPass>) {
          const bool lossless = name == "l0";
          template for (constexpr std::meta::info v : common::jsonc::members<model::CutPass>()) {
            if (now.[:f:].[:v:] == 0) continue;   // none
            changes(name + "." + std::string(std::meta::identifier_of(v)), lossless, !lossless, [](model::Cut& c) {
              uint32_t& x = c.[:f:].[:v:];
              // a tail of any number of rows up to a block is the prompt's last block end
              x = std::string_view(std::meta::identifier_of(v)) == "tail" ? 0 : 2 * x;
            });
          }
        }
      }
    }
  return values;
}

}  // namespace

int main() {
  const uint32_t values = cut_values();
  CHECK(values > 0);
  for (const model::Settings* m : model::kAllSettings) {
    if (!m->prompt.cut.find(2)) continue;   // a model of one card
    const mqb::prefill::Cut two = mqb::prefill::cut_of(*m, 2, mqb::prefill::Pass::L0, false);
    if (m->prompt.cut.find(1)) {
      const mqb::prefill::Cut one = mqb::prefill::cut_of(*m, 1, mqb::prefill::Pass::L0, false);
      CHECK_EQ(one.lanes, 1u);
    }
    CHECK_EQ(two.lanes, m->prompt.exchange.at(2).lanes);
    for (const uint32_t cards : {1u, 2u}) {
      if (!m->prompt.cut.find(cards)) continue;   // a model that does not fit one card
      const mqb::prefill::Cut l0 = mqb::prefill::cut_of(*m, cards, mqb::prefill::Pass::L0, true), i8 = mqb::prefill::cut_of(*m, cards, mqb::prefill::Pass::L0Int8, true);
      CHECK_EQ(l0.multiple, i8.multiple);
      CHECK_EQ(l0.least, i8.least);
      CHECK_EQ(l0.tail, i8.tail);
      CHECK_EQ(l0.margin, i8.margin);
    }
  }
  for (const model::Settings* m : {&model::kQwen4, &model::kFlashNext})
    for (const uint32_t scratch : {4096u, 8192u, 16384u})
      for (const uint32_t n : {8193u, 16384u, 32767u, 32768u, 32769u, 40000u, 49153u, 65536u, 65537u, 131072u, 1048576u}) {
        const mqb::prefill::Plan p = plan_of({{.request = 0, .n = n}}, mqb::prefill::cut_of(*m, 2, mqb::prefill::Pass::L0, false),
                                    {.rows = scratch, .requests = 16, .image = true});
        // 4,096 rows, from 32,768 ids on a quarter of the prompt in whole 2,048 rows, at most the scratch
        const uint32_t quarter = std::max((n + 3) / 4 + 2047, 4096u) / 2048 * 2048;
        CHECK_EQ(p.chunks[0].rows, std::min(n, n < 32768 ? 4096 : std::min(quarter, scratch)));
      }
  std::printf("cut_settings_test: %u values OK\n", values);
  return 0;
}
