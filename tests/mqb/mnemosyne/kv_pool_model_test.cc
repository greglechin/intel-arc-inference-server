// mqb::mnemosyne::KvPool against a model of it, every call in one random sequence: take, release with and without kept pages,
// share, make_private, grow and shrink. No device. Then mqb::mnemosyne::MQBMnemosyne, the engines' paged memory over the pool,
// with a card that is host memory (below).
//
// After every call:
//   - a page's count is the number of tables that hold it, and free + the pages held == the pool's pages;
//   - no table is longer than the cap;
//   - a call that says false changed nothing;
//   - a take gets pages that were free, one of the first pages while any of them is free, else the lowest grown ones,
//     and the page behind the table's last one when that is free;
//   - a release names, in table order, exactly the pages that became free with rows to zero: a page that was ever
//     shared whole, another one up to the written bound, none above it;
//   - a shrink takes the last pages only while every one of them is a free grown page.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "check.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace {
using mqb::mnemosyne::KvPool;
using mqb::mnemosyne::kKvPage;
using mqb::mnemosyne::kv_pages;

struct Model {
  uint32_t base = 0, total = 0, cap = 0;
  std::vector<std::vector<uint32_t>> tables;
  std::vector<uint32_t> refs;   // per page
  std::vector<bool> whole;      // per page: shared once since it was last free

  uint32_t free_pages() const { return uint32_t(std::count(refs.begin(), refs.end(), 0u)); }
  uint32_t free_base() const { return uint32_t(std::count(refs.begin(), refs.begin() + base, 0u)); }
};

void check_same(const KvPool& pool, const Model& m) {
  CHECK_EQ(pool.pages_total(), m.total);
  CHECK_EQ(pool.pages_base(), m.base);
  CHECK_EQ(pool.pages_free(), m.free_pages());
  std::vector<uint32_t> seen(m.total, 0);
  for (uint32_t s = 0; s < pool.seqs(); ++s) {
    CHECK(pool.pages_of(s) == m.tables[s]);
    CHECK(pool.pages_of(s).size() <= m.cap);
    for (const uint32_t p : pool.pages_of(s)) {
      CHECK(p < m.total);
      ++seen[p];
    }
  }
  uint32_t held = 0;
  for (uint32_t p = 0; p < m.total; ++p) {
    CHECK_EQ(pool.refs(p), seen[p]);
    CHECK_EQ(m.refs[p], seen[p]);
    held += seen[p] != 0;
  }
  CHECK_EQ(held + pool.pages_free(), m.total);
}

void run(uint32_t seed) {
  std::mt19937 rng(seed);
  const auto pick = [&](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
  Model m;
  m.base = m.total = pick(1, 12);
  m.cap = pick(1, 10);
  const uint32_t seqs = pick(1, 5), seg = pick(1, 3);
  m.tables.resize(seqs);
  m.refs.assign(m.total, 0);
  m.whole.assign(m.total, false);
  KvPool pool(m.total, seqs, m.cap);
  check_same(pool, m);
  for (int step = 0; step < 4000; ++step) {
    const uint32_t s = pick(0, seqs - 1);
    std::vector<uint32_t>& t = m.tables[s];
    switch (pick(0, 9)) {
      case 0:
      case 1:
      case 2: {   // take
        const uint32_t want = pick(0, m.cap);
        const uint32_t upto = want == 0 ? 0 : (want - 1) * kKvPage + pick(1, kKvPage);
        const uint32_t more = want > t.size() ? want - uint32_t(t.size()) : 0;
        const bool fits = more <= m.free_pages();
        const uint32_t base_free = m.free_base();
        const std::vector<uint32_t> before = t;
        const bool next_free = !before.empty() && before.back() + 1 < m.base && m.refs[before.back() + 1] == 0;
        CHECK_EQ(pool.take(s, upto), fits);
        if (!fits) break;
        const std::vector<uint32_t>& now = pool.pages_of(s);
        CHECK_EQ(now.size(), before.size() + more);
        if (more != 0 && next_free) CHECK_EQ(now[before.size()], before.back() + 1);   // in order where it can
        CHECK(std::equal(before.begin(), before.end(), now.begin()));
        uint32_t from_base = 0, highest_grown = 0;
        for (size_t i = before.size(); i < now.size(); ++i) {
          const uint32_t p = now[i];
          CHECK_EQ(m.refs[p], 0u);   // it was free
          m.refs[p] = 1;
          CHECK(!m.whole[p]);
          t.push_back(p);
          if (p < m.base) ++from_base;
          else highest_grown = std::max(highest_grown, p);
        }
        CHECK_EQ(from_base, std::min(more, base_free));   // the first pages while any of them is free
        for (uint32_t p = m.base; p < highest_grown; ++p) CHECK(m.refs[p] != 0);   // then the lowest grown ones
        break;
      }
      case 3:
      case 4: {   // release, some pages kept
        const uint32_t keep = pick(0, 2) == 0 ? pick(0, uint32_t(t.size())) : 0;
        const uint32_t written = pick(0, uint32_t(t.size()) * kKvPage);
        std::vector<KvPool::Zero> expect;
        for (uint32_t i = keep; i < t.size(); ++i) {
          const uint32_t p = t[i];
          if (--m.refs[p] != 0) continue;
          const uint64_t first = uint64_t(i) * kKvPage;
          if (m.whole[p]) expect.push_back({p, kKvPage});
          else if (written > first) expect.push_back({p, uint32_t(std::min<uint64_t>(written - first, kKvPage))});
          m.whole[p] = false;
        }
        if (keep < t.size()) t.resize(keep);
        const std::vector<KvPool::Zero> got = pool.release(s, written, keep);
        CHECK_EQ(got.size(), expect.size());
        for (size_t i = 0; i < got.size(); ++i) {
          CHECK_EQ(got[i].page, expect[i].page);
          CHECK_EQ(got[i].rows, expect[i].rows);
        }
        break;
      }
      case 5: {   // share the next page of another sequence
        const uint32_t from = pick(0, seqs - 1), index = uint32_t(t.size());
        if (from == s || m.tables[from].size() <= index || index >= m.cap) break;
        const uint32_t p = pool.share(s, index, from);
        CHECK_EQ(p, m.tables[from][index]);
        ++m.refs[p];
        m.whole[p] = true;
        t.push_back(p);
        break;
      }
      case 6: {   // a page of its own before a write
        if (t.empty()) break;
        const uint32_t index = pick(0, uint32_t(t.size()) - 1);
        const uint32_t was = t[index];
        uint32_t old = UINT32_MAX, fresh = UINT32_MAX;
        const bool ok = pool.make_private(s, index, &old, &fresh);
        CHECK_EQ(old, was);
        if (m.refs[was] == 1) {
          CHECK(ok);
          CHECK_EQ(fresh, was);
        } else if (m.free_pages() == 0) {
          CHECK(!ok);
        } else {
          CHECK(ok);
          CHECK(fresh != was);
          CHECK_EQ(m.refs[fresh], 0u);
          --m.refs[was];
          m.refs[fresh] = 1;
          t[index] = fresh;
        }
        break;
      }
      case 7: {   // grow by a segment
        if (m.total > 40) break;
        pool.grow(seg);
        m.total += seg;
        m.refs.resize(m.total, 0);
        m.whole.resize(m.total, false);
        break;
      }
      default: {   // the last segment back
        bool can = seg <= m.total - m.base;
        for (uint32_t p = m.total - std::min(seg, m.total); can && p < m.total; ++p) can = m.refs[p] == 0;
        CHECK_EQ(pool.shrink(seg), can);
        if (can) {
          m.total -= seg;
          m.refs.resize(m.total);
          m.whole.resize(m.total);
        }
        break;
      }
    }
    check_same(pool, m);
  }
  // every sequence ends: the pool is whole again and shrinks back to its first pages
  for (uint32_t s = 0; s < seqs; ++s) {
    for (const uint32_t p : m.tables[s]) --m.refs[p];
    m.tables[s].clear();
    (void)pool.release(s, 0);
  }
  check_same(pool, m);
  CHECK_EQ(pool.pages_free(), pool.pages_total());
  while (pool.pages_total() > pool.pages_base()) CHECK(pool.shrink(seg));
}

// mqb::mnemosyne::MQBMnemosyne over a card that is host memory: a value a row of every page, and the tables as the card holds
// them. Requests write their positions (a value of their own a position), share whole pages of a common start, cut
// their pages back, and their rows are read by copies to host memory that end later. After every call:
//   - the card's tables are the pool's, 0 past a request's pages;
//   - every row of a free page is zero, and no row a copy still reads has changed, whoever holds its page by then;
//   - every request reads back, through its table, what it wrote or shares;
//   - a take that says false changed nothing, and one that says true left no page of the written range shared;
//   - one request alone in a pool holds its pages in order (page i of the pool at index i), whatever happened before;
//   - the figures for other threads are the pool's.
uint64_t g_tables = 0, g_ordered = 0;   // tables of two pages or more seen after a call, and those in order

struct Card {
  std::vector<std::vector<uint32_t>> rows;    // [page][row]
  std::vector<std::vector<uint32_t>> table;   // [request][index]
  uint32_t copies = 0, waits = 0;
  bool ended = true;
};

void run_paged(uint32_t seed) {
  std::mt19937 rng(seed);
  const auto pick = [&](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
  const uint32_t seqs = pick(1, 4), cap = pick(1, 6), seg = pick(1, 2);
  uint32_t total = pick(1, 10);
  const uint32_t base = total;
  Card card;
  card.rows.assign(total, std::vector<uint32_t>(kKvPage, 0));
  card.table.assign(seqs, std::vector<uint32_t>(cap, 0));
  mqb::mnemosyne::MQBMnemosyne kv(total, seqs, cap);
  kv.add_card({[&](std::span<const KvPool::Zero> pages) {
                 for (const KvPool::Zero& z : pages) std::fill_n(card.rows.at(z.page).begin(), z.rows, 0u);
               },
               [&](uint32_t from, uint32_t to, uint32_t rows) {
                 std::copy_n(card.rows.at(from).begin(), rows, card.rows.at(to).begin());
                 ++card.copies;
               },
               [&](uint32_t seq, uint32_t index, std::span<const uint32_t> entries) {
                 std::copy(entries.begin(), entries.end(), card.table.at(seq).begin() + index);
               }});
  kv.add_copies({[&] { return card.ended; },
                 [&] {
                   card.ended = true;
                   ++card.waits;
                 }});
  std::vector<std::vector<uint32_t>> wrote(seqs);   // per request: the value at each position it holds KV for
  // the rows a copy reads, a page each: the request's rows below its position when the copy started
  std::vector<std::pair<uint32_t, std::vector<uint32_t>>> read;
  uint32_t next = 1;
  const auto check = [&] {
    std::vector<uint32_t> held(total, 0);
    for (uint32_t s = 0; s < seqs; ++s) {
      const std::vector<uint32_t>& t = kv.pages_of(s);
      CHECK(t.size() <= cap);
      for (uint32_t i = 0; i < cap; ++i) CHECK_EQ(card.table[s][i], i < t.size() ? t[i] : 0u);
      for (const uint32_t p : t) ++held.at(p);
      CHECK(wrote[s].size() <= t.size() * size_t{kKvPage});
      CHECK(wrote[s].size() <= kv.written(s));
      for (uint32_t pos = 0; pos < wrote[s].size(); ++pos)
        if (card.rows[t[pos / kKvPage]][pos % kKvPage] != wrote[s][pos]) {
          CHECK_EQ(card.rows[t[pos / kKvPage]][pos % kKvPage], wrote[s][pos]);
          return;
        }
      CHECK_EQ(kv.held_now(s), uint32_t(t.size()));
      uint32_t first = 0;
      const bool ordered = kv.in_order(s, &first);
      if (seqs == 1) CHECK(ordered && first == 0);   // one request: its pages in order from page 0, always
      if (t.size() >= 2) {
        ++g_tables;
        g_ordered += ordered;
      }
    }
    uint32_t in_use = 0;
    for (uint32_t p = 0; p < total; ++p) {
      CHECK_EQ(kv.refs(p), held[p]);
      in_use += held[p] != 0;
    }
    CHECK_EQ(in_use + kv.pages_free(), total);
    CHECK_EQ(kv.free_now(), kv.pages_free());
    CHECK_EQ(kv.total_now(), total);
    if (!card.ended)
      for (const auto& [page, was] : read) CHECK(std::equal(was.begin(), was.end(), card.rows[page].begin()));
    if (kv.pages_leaving() == 0)
      for (uint32_t p = 0; p < total; ++p)
        if (held[p] == 0)
          CHECK(std::all_of(card.rows[p].begin(), card.rows[p].end(), [](uint32_t v) { return v == 0; }));
  };
  check();
  for (int step = 0; step < 600; ++step) {
    const uint32_t s = pick(0, seqs - 1);
    switch (pick(0, 11)) {
      case 0:
      case 1:
      case 2:
      case 3: {   // write on from its position: the pages first
        const uint32_t pos = uint32_t(wrote[s].size());
        const uint32_t upto = std::min<uint32_t>(cap * kKvPage, pos + pick(1, 3 * kKvPage));
        if (upto <= pos) break;
        const std::vector<std::vector<uint32_t>> tables = [&] {
          std::vector<std::vector<uint32_t>> t;
          for (uint32_t q = 0; q < seqs; ++q) t.push_back(kv.pages_of(q));
          return t;
        }();
        uint32_t need = kv_pages(upto) > kv.held(s) ? kv_pages(upto) - kv.held(s) : 0;
        for (uint32_t i = pos / kKvPage; i < std::min(kv.held(s), kv_pages(upto)); ++i) need += kv.refs(kv.pages_of(s)[i]) > 1;
        const bool fits = need <= kv.pages_free();
        CHECK_EQ(kv.take(s, upto, pos), fits);
        if (!fits) {
          for (uint32_t q = 0; q < seqs; ++q) CHECK(kv.pages_of(q) == tables[q]);
          break;
        }
        kv.wrote(s, upto);
        for (uint32_t at = pos; at < upto; ++at) {
          const uint32_t page = kv.pages_of(s)[at / kKvPage];
          CHECK_EQ(kv.refs(page), 1u);
          card.rows[page][at % kKvPage] = next;
          wrote[s].push_back(next++);
        }
        break;
      }
      case 4:
      case 5: {   // the next whole page of another request's start
        const uint32_t from = pick(0, seqs - 1), index = kv.held(s);
        const bool can = from != s && wrote[s].size() == size_t{index} * kKvPage && index < cap &&
                         wrote[from].size() >= size_t{index + 1} * kKvPage &&
                         std::equal(wrote[s].begin(), wrote[s].end(), wrote[from].begin());
        if (!can) break;
        CHECK(kv.share(s, index, from));
        wrote[s].insert(wrote[s].end(), wrote[from].begin() + size_t{index} * kKvPage,
                        wrote[from].begin() + size_t{index + 1} * kKvPage);
        kv.wrote(s, (index + 1) * kKvPage);
        break;
      }
      case 6:
      case 7: {   // its pages cut back to a position, or all of them
        const uint32_t upto = pick(0, 2) == 0 ? 0 : pick(0, uint32_t(wrote[s].size()));
        kv.cut(s, upto);
        wrote[s].resize(upto);
        CHECK_EQ(kv.held(s), kv_pages(upto));
        break;
      }
      case 8: {   // a copy to host memory starts to read its rows
        if (wrote[s].empty()) break;
        card.ended = false;
        kv.reading(s, uint32_t(wrote[s].size()));
        for (uint32_t i = 0; i < kv.held(s); ++i) {   // its rows below its position, a page each
          const uint32_t n = uint32_t(std::min<size_t>(wrote[s].size() - std::min<size_t>(wrote[s].size(), size_t{i} * kKvPage), kKvPage));
          const std::vector<uint32_t>& page = card.rows[kv.pages_of(s)[i]];
          if (n != 0) read.push_back({kv.pages_of(s)[i], std::vector<uint32_t>(page.begin(), page.begin() + n)});
        }
        break;
      }
      case 9: {   // the copies end
        card.ended = true;
        read.clear();
        kv.settle();
        CHECK_EQ(kv.pages_leaving(), 0u);
        break;
      }
      case 10: {   // a segment more
        if (total > 24) break;
        kv.grow(seg);
        total += seg;
        card.rows.resize(total, std::vector<uint32_t>(kKvPage, 0));
        break;
      }
      default: {   // the last segment back
        const bool ok = kv.shrink(seg);
        if (!ok) break;
        CHECK(total - seg >= base);
        total -= seg;
        for (uint32_t p = total; p < total + seg; ++p)
          CHECK(std::all_of(card.rows[p].begin(), card.rows[p].end(), [](uint32_t v) { return v == 0; }));
        card.rows.resize(total);
        break;
      }
    }
    if (card.ended) read.clear();   // a call that had to wait for the copies
    check();
  }
  card.ended = true;
  for (uint32_t s = 0; s < seqs; ++s) kv.give_back(s);
  kv.settle();
  CHECK_EQ(kv.pages_free(), kv.pages_total());
  for (const auto& page : card.rows) CHECK(std::all_of(page.begin(), page.end(), [](uint32_t v) { return v == 0; }));
  while (kv.pages_total() > kv.pages_base()) CHECK(kv.shrink(seg));
}

// A copy that has ended keeps no row from a write, also when nobody asked the pool to settle in between: the step
// that rewrites the row before its position (a head's) writes in place, with no fresh page and no row copied. While
// the copy runs, the same write goes to a fresh page and the old one is handed out only after the copy.
void ended_copies() {
  for (const bool ended : {true, false}) {
    uint32_t copies = 0, zeroed = 0;
    bool done = false;
    mqb::mnemosyne::MQBMnemosyne kv(3, 2, 2);
    kv.add_card({[&](std::span<const KvPool::Zero> pages) { zeroed += uint32_t(pages.size()); },
                 [&](uint32_t, uint32_t, uint32_t) { ++copies; }, [](uint32_t, uint32_t, std::span<const uint32_t>) {}});
    kv.add_copies({[&] { return done; }, [&] { done = true; }});
    CHECK(kv.take(0, 100, 0));
    kv.wrote(0, 100);
    const uint32_t page = kv.pages_of(0)[0];
    kv.reading(0, 100);
    done = ended;
    CHECK(kv.take(0, 101, 99, 100));
    CHECK_EQ(copies, ended ? 0u : 1u);
    CHECK_EQ(kv.pages_of(0)[0] == page, ended);
    CHECK_EQ(kv.pages_leaving(), ended ? 0u : 1u);
    CHECK_EQ(kv.pages_free(), 2u);   // a leaving page counts as free
    CHECK(kv.take(1, 2 * kKvPage, 0));   // the other request's two pages: the second one waits for the copy
    CHECK(done);
    CHECK_EQ(kv.pages_leaving(), 0u);
    CHECK_EQ(zeroed, ended ? 0u : 1u);
  }
}

// A copy split over four cards: one pool, and every card hears the same pages, rows and table entries.
void four_cards() {
  struct Heard {
    std::vector<std::pair<uint32_t, uint32_t>> zero, copy;
    std::vector<uint32_t> table = std::vector<uint32_t>(8, 0);
  };
  std::array<Heard, 4> cards;
  mqb::mnemosyne::MQBMnemosyne kv(6, 2, 4);
  for (Heard& h : cards)
    kv.add_card({[&h](std::span<const KvPool::Zero> pages) {
                   for (const KvPool::Zero& z : pages) h.zero.push_back({z.page, z.rows});
                 },
                 [&h](uint32_t from, uint32_t to, uint32_t) { h.copy.push_back({from, to}); },
                 [&h](uint32_t seq, uint32_t index, std::span<const uint32_t> entries) {
                   std::copy(entries.begin(), entries.end(), h.table.begin() + seq * 4 + index);
                 }});
  CHECK(kv.take(0, 3 * kKvPage, 0));
  kv.wrote(0, 3 * kKvPage);
  CHECK(kv.share(1, 0, 0));
  CHECK(kv.take(1, kKvPage + 10, 100, 100));   // a write into the shared page: its own, on every card
  kv.wrote(1, kKvPage + 10);
  kv.give_back(0);
  kv.give_back(1);
  for (const Heard& h : cards) {
    CHECK(h.zero == cards[0].zero && h.copy == cards[0].copy && h.table == cards[0].table);
    CHECK_EQ(h.copy.size(), size_t{1});
    CHECK_EQ(h.zero.size(), size_t{5});
  }
  CHECK_EQ(kv.pages_free(), 6u);
}

}  // namespace

int main() {
  for (uint32_t seed = 1; seed <= 200; ++seed) run(seed);
  for (uint32_t seed = 1; seed <= 100; ++seed) run_paged(seed);
  ended_copies();
  four_cards();
  std::printf("kv_pool_model_test: 200 random sequences of 4000 calls each agree with the model; 100 sequences of 600 "
              "calls on the paged memory keep every request's rows, zero every free page and leave a copied page alone; "
              "%.1f %% of the tables of two pages or more lie in order\n",
              100.0 * double(g_ordered) / double(g_tables ? g_tables : 1));
  return 0;
}
