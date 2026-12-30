// mqb::berghain::Book, host only: which lists take a deal, held against every way to hand its shares out; positions a list is
// built for; the line between two measured depths; a list without a time is not planned with; the server's own times
// replace shipped ones and hold where some calls ran beside other work; the rows of a prompt call that fit a pause.
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#include "fake.h"
#include "mqb/berghain/book.h"

namespace {

using mqb::berghain::Book;
using mqb::berghain::CardFacts;
using mqb::berghain::ListFacts;
using mqb::berghain::PassRows;

// The rows laid out by hand: a request a share, in order, the places behind them empty where the shares are alike.
bool by_hand(const ListFacts& l, const std::vector<uint32_t>& rows) {
  uint32_t left = l.rows;
  for (size_t i = 0; i < rows.size(); ++i) {
    if (l.run != 0 && rows[i] > l.run) return false;
    if (rows[i] > left || (!l.deal.empty() && (i >= l.deal.size() || rows[i] > l.deal[i]))) return false;
    left -= rows[i];
  }
  return l.deal.empty() || rows.size() == l.deal.size() || std::ranges::count(l.deal, l.deal[0]) == int(l.deal.size());
}

void test_deals() {
  CardFacts cards;
  const std::vector<std::vector<uint32_t>> deals{{8, 8}, {8, 4, 4}, {4, 8, 4}, {4, 4, 8}, {4, 4, 4, 4}, std::vector<uint32_t>(16, 1), {}};
  for (const auto& d : deals) cards.lists.push_back({.rows = 16, .deal = d, .ms = fake::over_depth(16, 1, 13)});
  const Book book(cards, {}, {});
  std::mt19937 rng(3);
  uint32_t taken = 0, asked = 0;
  for (uint32_t m = 1; m <= 16; ++m)
    for (uint32_t t = 0; t < 400; ++t) {
      std::vector<uint32_t> rows(m);
      for (uint32_t& r : rows) r = 1 + rng() % (m > 6 ? 2 : 9);
      std::vector<Book::Pick> lists;
      book.lists({.requests = m}, false, lists);
      for (size_t i = 0; i < cards.lists.size(); ++i) {
        const bool here = std::ranges::contains(lists, int(i), &Book::Pick::list) &&
                          book.takes(int(i), rows, std::vector<uint32_t>(m, 100));
        CHECK_EQ(here, by_hand(cards.lists[i], rows));
        taken += here;
        ++asked;
      }
    }
  std::printf("deals: %u of %u taken, as laying the rows out by hand says\n", taken, asked);

  cards.lists = {{.rows = 16, .deal = {8, 4, 4}, .padded = true, .ms = fake::over_depth(16, 1, 13)}};
  const Book padded(cards, {}, {});
  const std::vector<uint32_t> rows{2, 1, 1};
  CHECK(padded.takes(0, rows, std::vector<uint32_t>{8, 4, 4}));
  CHECK(!padded.takes(0, rows, std::vector<uint32_t>{8, 4, 3}));   // its run would write past the request's pages
  CHECK(!padded.takes(0, rows, std::vector<uint32_t>{7, 9, 9}));

  cards.lists = {{.rows = 4, .whole = true, .ms = fake::over_depth(4, 1, 13)}, {.rows = 5, .ms = fake::over_depth(5, 1, 13)}};
  const Book whole(cards, {}, {});
  const std::vector<uint32_t> room(3, 9);
  const std::vector<uint32_t> fewer(3, 1);
  CHECK(whole.fills(0, rows) && whole.fills(1, rows));
  CHECK(whole.takes(0, fewer, room) && !whole.fills(0, fewer) && whole.fills(1, fewer));
  const Book::Shape shape{.requests = 3, .depth = 0};
  CHECK_EQ(whole.list(shape, false, rows, room).list, 0);
  CHECK_EQ(whole.list(shape, false, fewer, room).list, 1);
}

// The most requests one list takes: by its shares, the rooms, and the positions it is for.
void test_together() {
  CardFacts cards;
  cards.requests = 8;
  const auto ms = [](uint32_t rows) { return fake::over_depth(rows, 1, 10 + rows); };
  cards.lists = {{.rows = 8, .most = 1, .ms = ms(8)},
                 {.rows = 16, .least = 3, .most = 3, .deal = {8, 4, 4}, .padded = true, .until = 1000, .ms = ms(16)},
                 {.rows = 8, .least = 2, .most = 2, .deal = {4, 4}, .padded = true, .from = 1000, .ms = ms(8)}};
  const Book book(cards, {}, {});
  using Stands = std::vector<Book::Stand>;
  using Of = std::vector<uint32_t>;
  CHECK(book.together(Stands{{10, 9}, {10, 9}, {10, 9}}) == Of({0, 1, 2}));
  CHECK(book.together(Stands{{10, 5}, {10, 9}, {10, 9}, {10, 3}, {10, 4}}) == Of({1, 2, 4}));   // room for 8, 4 and 4
  CHECK(book.together(Stands{{10, 9}, {2000, 9}, {10, 9}, {10, 9}}) == Of({0, 2, 3}));           // the deep one is left
  CHECK(book.together(Stands{{10, 9}, {10, 9}, {2000, 9}}) == Of({0, 2}));                       // ... or takes another along
  CHECK(book.together(Stands{{10, 9}, {10, 9}}) == Of({0}));
  CHECK(book.together(Stands{{10, 0}}).empty());
}

void test_facts() {
  CardFacts cards;
  cards.lists = {{.rows = 8, .ms = {{8, 1, 0, 10}, {8, 1, 10000, 12}, {8, 1, 30000, 20}, {8, 8, 0, 11}}},
                 {.rows = 16, .from = 16384, .ms = {{16, 1, 0, 8}}},              // a deep form
                 {.rows = 16, .until = 16384, .ms = {{16, 1, 0, 9}}},
                 {.rows = 32},                                                    // no time
                 {.rows = 16, .trees = true, .ms = {{16, 1, 0, 9.5}}}};
  const Book book(cards, {}, {});
  std::vector<Book::Pick> l;
  const auto ms = [&](uint32_t depth, uint32_t requests, int list) {
    book.lists({.requests = requests, .depth = depth, .deepest = depth}, false, l);
    const auto p = std::ranges::find(l, list, &Book::Pick::list);
    return p == l.end() ? -1.0 : p->ms;
  };
  CHECK_NEAR(ms(5000, 1, 0), 11, 1e-9);
  CHECK_NEAR(ms(20000, 1, 0), 16, 1e-9);
  CHECK_NEAR(ms(40000, 1, 0), 24, 1e-9);   // past the last depth: on the last line
  CHECK_NEAR(ms(0, 7, 0), 11, 1e-9);       // the nearest number of requests
  CHECK(ms(16383, 1, 1) < 0 && ms(16384, 1, 1) > 0);
  CHECK(ms(16383, 1, 2) > 0 && ms(16384, 1, 2) < 0);
  const std::vector<uint32_t> wide{20}, room{100};
  CHECK_EQ(book.list({.requests = 1}, false, wide, room).list, -1);
  std::printf("a list of %u rows without a time is never picked: list 3\n", cards.lists[3].rows);
  book.lists({.requests = 1}, true, l);
  CHECK_EQ(l.size(), size_t(1));
  CHECK_EQ(l[0].list, 4);
}

void test_learning() {
  fake::Fake f(16);
  const Book::Shape s{.requests = 8, .depth = 4000, .deepest = 4000};
  Book book(f.cards.facts_, f.drafters.facts_, f.prompts.facts_);
  std::vector<Book::Pick> l;
  const auto pick = [&](const Book& b, const Book::Shape& at) {
    b.lists(at, false, l);
    return *std::ranges::find(l, 4, &Book::Pick::list);
  };
  const double shipped = pick(book, s).ms;
  for (int i = 0; i < 4; ++i) {
    CHECK(pick(book, s).untimed);
    book.list_took(4, s, 1.3 * shipped);
  }
  CHECK(!pick(book, s).untimed);
  CHECK_NEAR(pick(book, s).ms, 1.3 * shipped, 1e-5);
  const Book::Shape deep{.requests = 8, .depth = 30000, .deepest = 30000};   // no calls there: the list's last figure
  CHECK(pick(book, deep).untimed);
  CHECK_NEAR(pick(book, deep).ms / mqb::berghain::shipped_ms(f.cards.facts_.lists[4].ms, 16, 8, 30000), 1.3, 1e-5);
  for (int i = 0; i < 48; ++i) {
    book.list_took(4, s, (i % 3 == 0 ? 2.6 : 1.3) * shipped);   // one call in three beside other work
    CHECK_NEAR(pick(book, s).ms, 1.3 * shipped, 1e-5);
  }
  const std::vector<PassRows> two{{64, 8, 7}, {32, 2, 7}}, step{{16, 5, 3}};
  CHECK_NEAR(book.pass(0, two, 0), 5.5, 1e-9);
  CHECK_NEAR(book.pass(1, step, 0), 2.4, 1e-9);
  CHECK_NEAR(book.pass(1, step, fake::kDeep), 3.6, 1e-9);
  for (int i = 0; i < 4; ++i) book.pass_took(0, two, 0, 11);
  CHECK_NEAR(book.pass(0, two, 0), 11, 1e-5);

  CardFacts bound = f.cards.facts_;
  bound.rows_free = false;
  Book still(bound, f.drafters.facts_, f.prompts.facts_);
  for (int i = 0; i < 8; ++i) still.list_took(4, s, 3 * shipped);
  CHECK_NEAR(pick(still, s).ms, shipped, 1e-9);
  CHECK(!pick(still, s).untimed);

  auto held = f.drafters.facts_;
  held[0].passes = 1;
  CHECK(Book(f.cards.facts_, held, f.prompts.facts_).pass(0, two, 0) < 0);   // more passes than a round may hold
  std::printf("learning: 1.3 x the shipped time after 4 calls, whatever one call in three took\n");
}

void test_prompt() {
  fake::Fake f(1);
  Book book(f.cards.facts_, f.drafters.facts_, f.prompts.facts_);
  CHECK_NEAR(book.prompt(512, 0), 20 + 0.09 * 512, 1e-9);
  const uint32_t rows = book.prompt_rows(150, 0);
  CHECK_EQ(rows % 64, 0u);
  CHECK(20 + 0.09 * rows <= 150 && 20 + 0.09 * (rows + 64) > 150);
  CHECK_EQ(book.prompt_rows(20, 0), 0u);
  CHECK_EQ(book.prompt_rows(1e9, 0), 4096u);
  for (int i = 0; i < 4; ++i) book.prompt_took(rows, rows, 2 * (20 + 0.09 * rows));
  CHECK(book.prompt(rows, rows) > 290);
  std::printf("prompt: %u rows fit 150 ms\n", rows);
}

}  // namespace

int main() {
  test_deals();
  test_together();
  test_facts();
  test_learning();
  test_prompt();
  std::printf("berghain book_test: ok\n");
}
