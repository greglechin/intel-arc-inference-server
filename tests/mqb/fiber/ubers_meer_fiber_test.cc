// mqb::fiber::UbersMeerFiber (mqb/fiber/ubers_meer_fiber.h): which rows of a prompt chunk each of the cards
// that share a copy computes itself, and the plan of what crosses. Host only.
//   1. The cuts on two cards: a chunk under the rule's rows stays whole; shares on the rule's step, the odd rows to
//      the last card; whole tiles nearest the even share from the rule's tile rows on; each model's settings give the
//      cuts its pass is built on.
//   2. Every row is exactly one card's, at 1, 2, 4 and 8 cards, every length up to 16,384 rows and every rule.
//   3. The rows of a partial sum a card reads: its own, the rows behind them inside a prompt, each prompt's last rows;
//      one prompt and several, a prompt across a cut, a prompt wholly on one side.
//   4. The plan at 1, 2, 4 and 8 cards: no entry on one card; on a split chunk every card gets, from every other, the
//      sum's rows it reads and that card's finished rows; a whole chunk every row of the sum and no finished rows.
//   5. What crosses, in bytes a row: bf16 rows and int8 rows with their scales, whole chunks and split ones.
//   6. B70_TP_I8_SUMS' seam: the model's own form, or the flag's.
#include <cstdint>
#include <cstdio>
#include <meta>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/jsonc_reflect.h"
#include "model/muse15/sizes.h"
#include "model/qwen4/sizes.h"
#include "mqb/fiber/ubers_meer_fiber.h"

namespace {
using P = mqb::fiber::UbersMeerFiber;
// What the fiber answers on a prompt pass for chunks of 1 to 8,192 rows under a row split, in walks of one chunk,
// two and three: the cuts, and the rows each card reads of one prompt and of two.
std::string answers(const model::BySplit<model::RowSplit>& by_split, uint32_t cards, bool int8_pass) {
  std::string out;
  for (uint32_t i = 0; i < 3 * 8192; i += i % 8192 < 64 ? 1 : 61) {
    const uint32_t rows = i % 8192 + 1;
    const P s(cards, P::rule(by_split, cards, int8_pass, i / 8192 + 1), rows);
    for (const uint32_t c : s.cuts()) out += std::to_string(c) + ",";
    const P::Rows two[] = {{0, rows / 2}, {rows / 2, rows - rows / 2}};
    for (uint32_t r = 0; r < cards; ++r) {
      for (const P::Rows& x : s.reads(r)) out += std::to_string(x.first) + "+" + std::to_string(x.count) + " ";
      for (const P::Rows& x : s.reads(r, two)) out += std::to_string(x.first) + "+" + std::to_string(x.count) + " ";
    }
    out += ";";
  }
  return out;
}
// Every number a model's settings give its row split changes an answer of the fiber: none is there for show. A
// pass's range changes that pass's answers and no other's; a number of the grid changes a pass that is on.
uint32_t row_split_values() {
  uint32_t values = 0;
  const auto nothing = [](const model::Settings* m, uint32_t cards, const std::string& what) {
    std::fprintf(stderr, "%.*s: row_split.%u.%s changes nothing\n", int(m->name.size()), m->name.data(), cards,
                 what.c_str());
    std::exit(1);
  };
  for (const model::Settings* m : model::kAllSettings)
    for (size_t i = 0; i < m->prompt.row_split.v.size(); ++i) {
      if (!m->prompt.row_split.v[i]) continue;
      const model::BySplit<model::RowSplit>& now = m->prompt.row_split;
      const uint32_t cards = model::BySplit<model::RowSplit>::kKeys[i];
      const auto both = [&](const model::BySplit<model::RowSplit>& s) { return answers(s, cards, false) + answers(s, cards, true); };
      for (const bool int8_pass : {false, true}) {
        const char* const pass = int8_pass ? "l0_int8" : "l0";
        const auto range = [&](model::BySplit<model::RowSplit>& s) -> std::optional<model::RowRange>& {
          return int8_pass ? s.v[i]->l0_int8 : s.v[i]->l0;
        };
        model::BySplit<model::RowSplit> other = now;
        if (!range(other)) {   // a pass that is off: on, it answers otherwise
          range(other) = model::RowRange{1, std::nullopt, std::nullopt, {}};
          if (answers(other, cards, int8_pass) == answers(now, cards, int8_pass)) nothing(m, cards, pass);
          ++values;
          continue;
        }
        range(other)->min_rows *= 2;
        if (answers(other, cards, int8_pass) == answers(now, cards, int8_pass)) nothing(m, cards, std::string(pass) + ".min_rows");
        CHECK(answers(other, cards, !int8_pass) == answers(now, cards, !int8_pass));
        ++values;
        if (range(other)->max_rows) {
          other = now;
          range(other)->max_rows = range(other)->min_rows;
          if (answers(other, cards, int8_pass) == answers(now, cards, int8_pass)) nothing(m, cards, std::string(pass) + ".max_rows");
          ++values;
        }
        if (range(other)->max_chunks) {
          other = now;
          ++*range(other)->max_chunks;
          if (answers(other, cards, int8_pass) == answers(now, cards, int8_pass)) nothing(m, cards, std::string(pass) + ".max_chunks");
          ++values;
        }
      }
      template for (constexpr std::meta::info f : common::jsonc::members<model::RowSplit>()) {
        if constexpr (std::is_same_v<typename [:std::meta::type_of(f):], uint32_t>) {
          if (now.v[i]->[:f:] != model::RowSplit{}.[:f:]) {
            model::BySplit<model::RowSplit> other = now;
            other.v[i]->[:f:] *= 2;
            if (both(other) == both(now)) nothing(m, cards, std::string(std::meta::identifier_of(f)));
            ++values;
          }
        }
      }
    }
  return values;
}
}  // namespace

int main() {
  CHECK(row_split_values() > 0);
  using S = mqb::fiber::UbersMeerFiber;
  using Rows = S::Rows;
  using V = std::vector<Rows>;
  using Kind = S::Kind;

  // 1. The cuts on two cards.
  {
    const S::Rule halves{.min_rows = 64, .step = 8};
    CHECK(!S(2, halves, 63).split());
    CHECK_EQ(S(2, halves, 63).own(0), (Rows{0, 63}));
    CHECK_EQ(S(2, halves, 63).own(1), (Rows{0, 63}));   // whole: every row on both
    CHECK_EQ(S::cut_of(halves, 64), 32u);
    CHECK_EQ(S::cut_of(halves, 79), 32u);
    CHECK_EQ(S::cut_of(halves, 80), 40u);
    CHECK_EQ(S(2, halves, 4097).own(0), (Rows{0, 2048}));
    CHECK_EQ(S(2, halves, 4097).own(1), (Rows{2048, 2049}));   // the odd row is the last card's
    const S::Rule tiles{.min_rows = 512, .tile = 256, .tile_rows = 512};
    CHECK(!S(2, tiles, 511).split());
    CHECK_EQ(S::cut_of(tiles, 512), 256u);
    CHECK_EQ(S::cut_of(tiles, 767), 256u);
    CHECK_EQ(S::cut_of(tiles, 768), 512u);   // nearest half, the upper tile at a tie
    CHECK_EQ(S::cut_of(tiles, 1000), 512u);
    CHECK_EQ(S::cut_of(tiles, 3919), 2048u);
    CHECK_EQ(S::cut_of(tiles, 8192), 4096u);
    const S::Rule mixed{.tile = 256, .tile_rows = 1024};   // even shares below the tile rows
    CHECK_EQ(S::cut_of(mixed, 1), 0u);
    CHECK_EQ(S::cut_of(mixed, 101), 50u);
    CHECK_EQ(S::cut_of(mixed, 1023), 511u);
    CHECK_EQ(S::cut_of(mixed, 1024), 512u);
    CHECK_EQ(S::cut_of(mixed, 1871), 1024u);
    // each model's settings
    for (uint32_t C = 0; C <= 16384; ++C) {
      const S ink = S::of(model::kInkling2, 2, C, C % 2, 1 + C % 3);
      CHECK_EQ(ink.split() ? ink.cuts()[0] : 0u, C >= 64 ? C / 2 / 8 * 8 : 0u);
      CHECK_EQ(model::qwen4::tp_rows_cut(model::qwen4exp(), C), C < 1024 ? C / 2 : (C + 256) / 512 * 256);
      // Muse Glimmer 1.5: whole on the lossless pass, on the int8 pass a walk's one chunk of 512 to 1,023 rows
      const S muse = S::of(model::kMuse15, 2, C, true, 1);
      CHECK(!S::of(model::kMuse15, 2, C, false, 1).split() && !S::of(model::kMuse15, 2, C, true, 2).split());
      CHECK_EQ(muse.split(), C >= 512 && C < 1024);
      if (muse.split()) CHECK(muse.cuts()[0] % 256 == 0 && muse.cuts()[0] >= 256 && muse.cuts()[0] < C);
      // one card: nothing to exchange, with no rule asked for
      CHECK(!S::of(model::kMuse15, 1, C, true, 1).split() && S::of(model::kMuse15, 1, C, true, 1).plan().empty());
    }
    // a number of cards the settings name no rule for, and a chunk below the settings' rows: whole
    CHECK(!S::of(model::kMuse15, 4, 768, true, 1).split() && S::of(model::kMuse15, 4, 768, true, 1).cards() == 4);
    CHECK(!S::of(model::kQwen38, 2, 1024, false, 2).split());
    CHECK_EQ(S::of(model::kQwen38, 2, 1024, false, 2).plan(S::Kind::Sum).size(), 2u);
    CHECK(S::of(model::kQwen38, 2, 4096, false, 2).split() && S::of(model::kQwen38, 2, 4096, false, 2).cuts()[0] == 2048);
    // Qwen3.8-27B's int8 pass names no rows: whole
    CHECK(!S::of(model::kQwen38, 2, 4096, true, 2).split());
  }

  // 2. Every row is exactly one card's.
  for (const uint32_t cards : {1u, 2u, 4u, 8u})
    for (const S::Rule& rule :
         {S::Rule{.min_rows = 64, .step = 8}, S::Rule{.min_rows = 512, .tile = 256, .tile_rows = 512},
          S::Rule{.tile = 256, .tile_rows = 1024}, S::Rule{.min_rows = 2}}) {
      for (uint32_t C = 1; C <= 16384; ++C) {
        const S s(cards, rule, C);
        CHECK(cards > 1 || !s.split());
        if (!s.split()) {
          for (uint32_t r = 0; r < cards; ++r) CHECK_EQ(s.own(r), (Rows{0, C}));
          continue;
        }
        CHECK_EQ(s.cuts().size(), size_t(cards - 1));
        uint32_t next = 0;
        for (uint32_t r = 0; r < cards; ++r) {
          CHECK_EQ(s.own(r).first, next);
          CHECK(s.own(r).count > 0);
          if (r > 0 && rule.tile && C >= rule.tile_rows) CHECK(s.own(r).first % rule.tile == 0);
          if (r > 0 && !(rule.tile && C >= rule.tile_rows)) CHECK(s.own(r).first % rule.step == 0);
          next = s.own(r).end();
        }
        CHECK_EQ(next, C);
      }
    }
  // four cards on 256-row tiles: 4,096 rows in even quarters, 1,000 rows on the tiles nearest them; a chunk too short
  // for every card to have rows stays whole
  CHECK((S(4, {.min_rows = 512, .tile = 256, .tile_rows = 512}, 4096).own(2) == Rows{2048, 1024}));
  CHECK((S(4, {.min_rows = 512, .tile = 256, .tile_rows = 512}, 1000).own(3) == Rows{768, 232}));
  CHECK((!S(8, {.min_rows = 512, .tile = 256, .tile_rows = 512}, 1000).split()));

  // 3. The rows of a partial sum a card reads.
  {
    const S plain(2, {.min_rows = 512, .tile = 256, .tile_rows = 512}, 1536);   // rows read no others
    CHECK((plain.reads(0) == V{{0, 768}}));
    CHECK((plain.reads(1) == V{{768, 768}}));
    const S whole(2, {.min_rows = 512, .tile = 256, .tile_rows = 512}, 300);
    CHECK((whole.reads(0) == V{{0, 300}} && whole.reads(1) == V{{0, 300}}));

    const S::Rule conv{.min_rows = 64, .step = 8, .back = 3, .last = 3};
    const S one(2, conv, 100);   // one prompt: cut 48
    CHECK((one.reads(0) == (V{{0, 48}, {97, 3}})));
    CHECK((one.reads(1) == V{{45, 55}}));
    // three prompts: [0, 40), [40, 70) across the cut, [70, 100)
    const V prompts{{0, 40}, {40, 30}, {70, 30}};
    CHECK((one.reads(0, prompts) == (V{{0, 48}, {67, 3}, {97, 3}})));
    CHECK((one.reads(1, prompts) == (V{{37, 3}, {45, 55}})));
    // a prompt that starts at the cut reads no row behind it; a short prompt's last rows are all of it
    const V at_cut{{0, 48}, {48, 2}, {50, 50}};
    CHECK((one.reads(1, at_cut) == V{{45, 55}}));
    CHECK((one.reads(0, at_cut) == (V{{0, 50}, {97, 3}})));
    // every row a card owns is among the rows it reads, at every cut of two prompts and every number of cards
    for (const uint32_t cards : {2u, 4u, 8u})
      for (uint32_t split_at = 1; split_at < 100; ++split_at) {
        const S s(cards, conv, 100);
        const V two{{0, split_at}, {split_at, 100 - split_at}};
        for (uint32_t rank = 0; rank < cards; ++rank) {
          const V reads = s.reads(rank, two);
          for (uint32_t row = s.own(rank).first; row < s.own(rank).end(); ++row) {
            bool in = false;
            for (const Rows& r : reads) in = in || (row >= r.first && row < r.end());
            CHECK(in);
          }
          for (size_t i = 1; i < reads.size(); ++i) CHECK(reads[i - 1].end() < reads[i].first);   // in order, merged
        }
      }
  }

  // 4. The plan.
  {
    const S::Rule tiles{.min_rows = 512, .tile = 256, .tile_rows = 512};
    CHECK((S(1, {}, 4096).plan().empty()));
    // two cards, split: each sends the other's rows of the sum, then its own finished rows
    using P = std::vector<S::Copy>;
    CHECK(S(2, tiles, 2048).plan() == (P{{0, 1, {1024, 1024}, Kind::Sum}, {0, 1, {0, 1024}, Kind::Finished},
                                         {1, 0, {0, 1024}, Kind::Sum}, {1, 0, {1024, 1024}, Kind::Finished}}));
    // two cards, whole: every row of the sum each way
    CHECK((S(2, tiles, 256).plan() == (P{{0, 1, {0, 256}, Kind::Sum}, {1, 0, {0, 256}, Kind::Sum}})));
    for (const uint32_t cards : {2u, 4u, 8u}) {
      const S s(cards, tiles, 8192);
      const P plan = s.plan();
      CHECK(s.split());
      CHECK_EQ(plan.size(), size_t(cards) * (cards - 1) * 2);
      for (uint32_t to = 0; to < cards; ++to) {
        // from every other card: its part of the rows `to` adds, and that card's own finished rows; together the
        // finished rows are every row but `to`'s own
        uint32_t sums = 0, finished = 0;
        for (const S::Copy& c : plan) {
          if (c.to != to) continue;
          CHECK(c.from != to && c.from < cards);
          if (c.kind == Kind::Sum) {
            CHECK_EQ(c.rows, s.own(to));
            ++sums;
          } else {
            CHECK_EQ(c.rows, s.own(c.from));
            finished += c.rows.count;
          }
        }
        CHECK_EQ(sums, cards - 1);
        CHECK_EQ(finished, 8192 - s.own(to).count);
      }
      for (uint32_t from = 0; from < cards; ++from) {
        CHECK_EQ(S::sent(plan, from, Kind::Sum).size(), size_t(cards - 1));
        CHECK_EQ(S::sent(plan, from, Kind::Finished).size(), size_t(cards - 1));
      }
    }
    // rows a card reads beside its own are in the plan's sums: three prompts on two cards
    const S conv(2, {.min_rows = 64, .step = 8, .back = 3, .last = 3}, 100);
    const V prompts{{0, 40}, {40, 30}, {70, 30}};
    CHECK((S::sent(conv.plan(prompts), 0, Kind::Sum) == (P{{0, 1, {37, 3}, Kind::Sum}, {0, 1, {45, 55}, Kind::Sum}})));
  }

  // 5. What crosses, in bytes.
  {
    CHECK_EQ(S::int8_row_bytes(6656), size_t(6656 + 104 * 4));
    CHECK_EQ(S::row_bytes(S::Form::Bf16, 6656), size_t(13312));
    CHECK_EQ(S::row_bytes(S::Form::Int8, 6656), size_t(7072));
    const S::Rule tiles{.min_rows = 512, .tile = 256, .tile_rows = 512};
    const uint32_t H = 6656;
    const S whole(2, tiles, 256), split(2, tiles, 2048);
    // a whole chunk: every row of the sum; a split one: half the sum's rows and half the output's
    CHECK_EQ(whole.sent_bytes(0, S::row_bytes(S::Form::Bf16, H), H), size_t(256) * 13312);
    CHECK_EQ(split.sent_bytes(0, S::row_bytes(S::Form::Bf16, H), size_t(H) * 2),
             size_t(1024) * 13312 + size_t(1024) * 13312);
    CHECK_EQ(split.sent_bytes(1, S::row_bytes(S::Form::Bf16, H), H), size_t(1024) * 13312 + size_t(1024) * 6656);
    CHECK_EQ(split.sent_bytes(1, S::row_bytes(S::Form::Int8, H), H), size_t(1024) * 7072 + size_t(1024) * 6656);
    CHECK_EQ(S(1, {}, 2048).sent_bytes(0, 13312, H), size_t(0));
  }

  // 6. The form's flag.
  {
    S::set_sums_flag(-1);
    CHECK(S::sums_int8(true) && !S::sums_int8(false));
    CHECK(S::sum_form(true) == S::Form::Int8 && S::sum_form(false) == S::Form::Bf16);
    S::set_sums_flag(0);
    CHECK(!S::sums_int8(true));
    S::set_sums_flag(1);
    CHECK(S::sums_int8(false));
    S::set_sums_flag(-1);
  }
  std::printf("ubers_meer_fiber_test: OK\n");
  return 0;
}
