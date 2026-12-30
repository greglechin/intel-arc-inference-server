// Muse Glimmer 1.5's plug-in, the part that is host arithmetic (src/model/muse15/lists.h, src/mqb/speculation/chat_pieces.h):
//   1. the table of decode lists for one request and several, with and without the build's optional kernels;
//   2. a step's words: every row's id, position and request, the rows no run has, the active rows of each half, a draft
//      tree's rows, and the form that reads the keys once for all rows only where the rows' key blocks are of one length;
//   3. a step that does not fit is refused;
//   4. a chat's image: the bytes a save writes are the same from one card and from two, and a restore on either puts
//      every row back and zeroes the rest of the rings, over windows that wrap and pages in any order.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "model/muse15/lists.h"
#include "model/muse15/sizes.h"
#include "mqb/speculation/chat_pieces.h"

namespace {
using namespace model;
using model::muse::Built;
using mqb::blocks::Control;

const Built kAll{.rows32 = true, .tree8 = true, .tree16 = true};

ListRow row_of(ListRole role, uint32_t rows, uint32_t requests = 8) {
  for (const ListRow& l : muse::lists(requests, kAll))
    if (l.role == role && l.rows == rows) return l;
  std::fprintf(stderr, "no list of %u rows\n", rows);
  std::exit(1);
}
uint32_t count(std::span<const ListRow> t, ListRole role) {
  return uint32_t(std::ranges::count(t, role, &ListRow::role));
}
bool refuses(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void table() {
  const auto one = muse::lists(1, kAll), several = muse::lists(8, kAll), plain = muse::lists(8, {});
  CHECK(one[0].role == ListRole::Step && one[0].rows == 1 && one[0].at_start);
  CHECK_EQ(model::most_rows(one), 16u);       // 32 rows are for several requests
  CHECK_EQ(model::most_rows(several), 32u);
  CHECK_EQ(model::most_rows(plain), 16u);
  CHECK_EQ(count(several, ListRole::Step), 6u);
  CHECK_EQ(count(several, ListRole::Tree), 3u);   // as wide as the chains', so that a step of several requests may branch
  CHECK_EQ(count(several, ListRole::Keep), 3u);
  CHECK_EQ(count(one, ListRole::Tree), 2u);
  CHECK_EQ(count(one, ListRole::Keep), 2u);
  CHECK_EQ(count(muse::lists(8, {.tree8 = true, .tree16 = true}), ListRole::Tree), 2u);   // no linears of 32 rows
  for (const ListRow& l : several)
    if (l.role == ListRole::Tree) CHECK_EQ(l.run, std::min(l.rows, 16u));
  CHECK_EQ(count(several, ListRole::Best), 6u);   // one for each row count of a step
  CHECK_EQ(count(plain, ListRole::Best), 5u);   // whatever the build holds
  CHECK_EQ(plain.size(), size_t(10));
  for (const ListRow& l : several) {
    CHECK(l.exact && !l.bound && l.deal.empty() && l.upto == 0);
    CHECK(l.least >= 1 && l.most <= 8 && l.most <= std::max(l.rows, 1u));
    CHECK_EQ(l.at_start, &l == &several[0]);
    if (l.role == ListRole::Keep) CHECK_EQ(l.kept, ListRow::kAny);
  }
}

// Rows at the words the kernels read: `pos`, `request` and `id` of row r.
struct Row {
  uint32_t id, pos, request;
};
Row row(const muse::Fill& f, uint32_t rows, uint32_t r) {
  const Control& c = f.ctrl[rows > 16 ? r / 16 : 0];
  const uint32_t i = r % 16;
  return {rows > 8 ? c.wide_cur[i] : c.cur_token[i], c.deep_cur[i], c.deep_cur[16 + i]};
}
#define CHECK_ROW(f, rows, r, i, p, q)                       \
  do {                                                       \
    const Row got = row(f, rows, r);                         \
    CHECK_EQ(got.id, uint32_t(i));                           \
    CHECK_EQ(got.pos, uint32_t(p));                          \
    CHECK_EQ(got.request, uint32_t(q));                      \
  } while (0)

void words() {
  constexpr uint32_t kStride = 65536, kLen = 65536;
  const std::vector<uint32_t> a{11, 12, 13}, b{21, 22}, one{5};
  {   // one request's plain step names its row too
    const StepRun run{.request = 3, .pos = 100, .ids = one};
    const muse::Fill f = muse::fill(row_of(ListRole::Step, 1), {&run, 1}, kStride, 8, kLen);
    CHECK_ROW(f, 1, 0, 5, 100, 3);
    CHECK_EQ(f.ctrl[0].n_active, 1u);
    CHECK_EQ(f.ctrl[0].deep_cur[32], kStride);
    CHECK_EQ(f.halves, 1u);
  }
  {   // two requests in a list of 8: the rows behind them repeat the first run's pending row
    const std::vector<StepRun> runs{{.request = 1, .pos = 40, .ids = a}, {.request = 6, .pos = 900, .ids = b, .row0 = 3}};
    const muse::Fill f = muse::fill(row_of(ListRole::Step, 8), runs, kStride, 8, kLen);
    for (uint32_t i = 0; i < 3; ++i) CHECK_ROW(f, 8, i, 11 + i, 40 + i, 1);
    for (uint32_t i = 0; i < 2; ++i) CHECK_ROW(f, 8, 3 + i, 21 + i, 900 + i, 6);
    for (uint32_t r = 5; r < 8; ++r) CHECK_ROW(f, 8, r, 11, 40, 1);
    CHECK_EQ(f.ctrl[0].n_active, 5u);
    CHECK_EQ(f.variant, 0u);
  }
  {   // 32 rows: a Control a half, a run across both
    std::vector<uint32_t> ids(14);
    std::iota(ids.begin(), ids.end(), 100u);
    const std::vector<StepRun> runs{{.request = 0, .pos = 10, .ids = ids}, {.request = 2, .pos = 70, .ids = a, .row0 = 14}};
    const muse::Fill f = muse::fill(row_of(ListRole::Step, 32), runs, kStride, 8, kLen);
    CHECK_EQ(f.halves, 2u);
    CHECK_EQ(f.ctrl[0].n_active, 16u);
    CHECK_EQ(f.ctrl[1].n_active, 1u);
    CHECK_EQ(f.ctrl[1].deep_cur[32], kStride);
    CHECK_ROW(f, 32, 15, 12, 71, 2);
    CHECK_ROW(f, 32, 16, 13, 72, 2);
    CHECK_ROW(f, 32, 17, 100, 10, 0);
  }
  {   // a tree beside a chain: a row's position is its depth's, and both have their paths
    const std::vector<uint32_t> ids{1, 2, 3, 4};
    const std::vector<uint8_t> parent{0, 0, 1, 0};
    const std::vector<StepRun> runs{{.request = 4, .pos = 300, .ids = ids, .parent = parent},
                                    {.request = 5, .pos = 600, .ids = b, .row0 = 4}};
    const muse::Fill f = muse::fill(row_of(ListRole::Tree, 8), runs, kStride, 8, kLen);
    const uint32_t depth[] = {0, 1, 2, 1};
    for (uint32_t i = 0; i < 4; ++i) {
      CHECK_ROW(f, 8, i, i + 1, 300 + depth[i], 4);
      CHECK_EQ(uint32_t(f.tree[i].index), i);
    }
    CHECK_ROW(f, 8, 5, 22, 601, 5);
    CHECK_EQ(uint32_t(f.tree[5].depth), 1u);
    CHECK_EQ(uint32_t(f.tree[2].path[1]), 1u);
    CHECK_EQ(uint32_t(f.tree[7].depth), 0u);   // a row no run has is an anchor alone
  }
  {   // 32 rows of trees: one that lies in both halves keeps its paths, counted from its own first row
    const std::vector<uint32_t> ids{1, 2, 3, 4};
    const std::vector<uint8_t> fork{0, 0, 0, 1};
    std::vector<uint32_t> line(14);
    std::iota(line.begin(), line.end(), 100u);
    const std::vector<StepRun> runs{{.request = 0, .pos = 10, .ids = line},
                                    {.request = 7, .pos = 300, .ids = ids, .parent = fork, .row0 = 14}};
    const muse::Fill f = muse::fill(row_of(ListRole::Tree, 32), runs, kStride, 8, kLen);
    CHECK_EQ(f.halves, 2u);
    CHECK_EQ(f.ctrl[0].n_active, 16u);
    CHECK_EQ(f.ctrl[1].n_active, 2u);
    CHECK_EQ(f.variant, 0u);
    const uint32_t depth[] = {0, 1, 1, 2};
    for (uint32_t i = 0; i < 4; ++i) {
      CHECK_ROW(f, 32, 14 + i, i + 1, 300 + depth[i], 7);
      CHECK_EQ(uint32_t(f.tree[14 + i].index), i);
      CHECK_EQ(uint32_t(f.tree[14 + i].depth), depth[i]);
    }
    CHECK_EQ(uint32_t(f.tree[17].path[1]), 1u);
    CHECK_EQ(uint32_t(f.tree[13].depth), 13u);
    CHECK_EQ(uint32_t(f.tree[31].depth), 0u);
  }
  // One request's rows read the keys once where every row's block has one length: 128 keys up to 16,384 keys, 160 past
  // them.
  CHECK_EQ(muse::block_keys(1), 128u);
  CHECK_EQ(muse::block_keys(16384), 128u);
  CHECK_EQ(muse::block_keys(16385), 160u);
  const std::vector<uint32_t> four(4, 9);
  const auto form = [&](uint32_t rows, uint32_t pos) {
    const StepRun run{.request = 0, .pos = pos, .ids = four};
    return muse::fill(row_of(ListRole::Step, rows), {&run, 1}, kStride, 8, kLen).variant;
  };
  CHECK_EQ(form(4, 16380), 1u);    // keys 16,381 to 16,384
  CHECK_EQ(form(4, 16381), 0u);    // the last row has 16,385
  CHECK_EQ(form(4, 16384), 1u);
  CHECK_EQ(form(16, 100), 1u);
  CHECK_EQ(form(32, 100), 0u);

  const auto step = [&](ListRole role, uint32_t rows, std::vector<StepRun> runs) {
    return [=] { muse::fill(row_of(role, rows), runs, kStride, 8, kLen); };
  };
  static const std::vector<uint8_t> fork{0, 0, 0};
  CHECK(refuses(step(ListRole::Step, 4, {})));
  CHECK(refuses(step(ListRole::Step, 2, {{.request = 0, .pos = 0, .ids = a}})));                     // more rows
  CHECK(refuses(step(ListRole::Step, 4, {{.request = 8, .pos = 0, .ids = a}})));                     // no such request
  CHECK(refuses(step(ListRole::Step, 4, {{.request = 0, .pos = kLen - 2, .ids = a}})));              // past its end
  CHECK(refuses(step(ListRole::Step, 4, {{.request = 0, .pos = 0, .ids = a, .parent = fork}})));     // a tree
  CHECK(refuses(step(ListRole::Step, 8, {{.request = 0, .pos = 0, .ids = a}, {.request = 1, .pos = 0, .ids = b, .row0 = 2}})));
  CHECK(refuses(step(ListRole::Keep, 8, {{.request = 0, .pos = 0, .ids = a}})));
}

// ---- a chat's image -----------------------------------------------------------------------------------------------

// Tensors of rows on N cards: row r's byte b of the whole row, split among the cards by their share of it.
struct Tensors {
  uint32_t cards;
  std::vector<size_t> row_bytes;                      // the whole row of each tensor
  size_t rows;
  std::vector<std::vector<std::vector<uint8_t>>> mem;   // [card][tensor]
  Tensors(uint32_t cards, std::vector<size_t> row_bytes, size_t rows) : cards(cards), row_bytes(row_bytes), rows(rows) {
    for (uint32_t c = 0; c < cards; ++c) {
      mem.emplace_back();
      for (const size_t b : row_bytes) mem.back().emplace_back(rows * b / cards, 0xEE);
    }
  }
  static uint8_t value(size_t t, size_t row, size_t byte) { return uint8_t((t * 131 + row * 17 + byte * 7 + 1) | 1); }
  void write() {
    each([](uint8_t& at, size_t t, size_t row, size_t byte) { at = value(t, row, byte); });
  }
  template <class F>
  void each(F&& f) {
    for (uint32_t c = 0; c < cards; ++c)
      for (size_t t = 0; t < row_bytes.size(); ++t) {
        const size_t share = row_bytes[t] / cards;
        for (size_t r = 0; r < rows; ++r)
          for (size_t b = 0; b < share; ++b) f(mem[c][t][r * share + b], t, r, c * share + b);
      }
  }
  std::vector<mqb::speculation::CardRows> of(uint32_t c) {
    std::vector<mqb::speculation::CardRows> r;
    for (size_t t = 0; t < row_bytes.size(); ++t) r.push_back({mem[c][t].data(), row_bytes[t] / cards});
    return r;
  }
};
void copy(std::span<const mqb::mnemosyne::CopyPiece> pieces, std::vector<uint8_t>& image, bool load) {
  mqb::mnemosyne::MQBCopier::check_apart(pieces);
  for (const mqb::mnemosyne::CopyPiece& p : pieces) {
    if (p.zero) {
      std::memset(p.dev, 0, p.count * p.row_bytes);
      continue;
    }
    for (size_t i = 0; i < p.count; ++i) {
      uint8_t* const dev = p.dev + i * p.dev_step();
      uint8_t* const host = image.data() + p.at + i * p.host_step();
      CHECK(p.at + i * p.host_step() + p.row_bytes <= image.size());
      std::memcpy(load ? dev : host, load ? host : dev, p.row_bytes);
    }
  }
}

void rings() {
  constexpr uint32_t kRing = 64, kKeep = 15, kRequests = 3, kOf = 1;
  const std::vector<size_t> row_bytes{8, 8, 8, 8};
  for (const uint32_t pos : {0u, 1u, 14u, 15u, 16u, 63u, 64u, 70u, 200u}) {
    const auto pieces = [&](Tensors& t, bool load) {
      std::vector<mqb::mnemosyne::CopyPiece> out;
      for (uint32_t c = 0; c < t.cards; ++c) mqb::speculation::ring_pieces({c, t.cards}, t.of(c), kOf, kRing, kKeep, pos, load, out);
      return out;
    };
    std::vector<uint8_t> image[2];
    for (const uint32_t cards : {1u, 2u}) {
      Tensors t(cards, row_bytes, size_t(kRing) * kRequests);
      t.write();
      image[cards - 1].assign(row_bytes.size() * kKeep * 8, 0);
      copy(pieces(t, false), image[cards - 1], false);
    }
    CHECK(image[0] == image[1]);
    for (const uint32_t cards : {1u, 2u}) {   // either card count takes it up: the window as it was, zeros around it
      Tensors t(cards, row_bytes, size_t(kRing) * kRequests);
      copy(pieces(t, true), image[0], true);
      t.each([&](uint8_t& at, size_t tensor, size_t row, size_t byte) {
        if (row / kRing != kOf) {   // another request's
          CHECK_EQ(int(at), 0xEE);
          return;
        }
        bool kept = false;
        for (uint32_t back = 1; back <= std::min(pos, kKeep); ++back) kept = kept || (pos - back) % kRing == row % kRing;
        CHECK_EQ(int(at), kept ? int(Tensors::value(tensor, row, byte)) : 0);
      });
    }
  }
}

void pages() {
  constexpr uint32_t kPage = mqb::mnemosyne::kKvPage;
  const std::vector<size_t> row_bytes{8, 8, 4};
  const std::vector<uint32_t> table{3, 4, 0, 2};   // two pages in a row, then back
  for (const auto& [begin, end] : {std::pair{0u, 1u}, {0u, kPage}, {5u, 2 * kPage + 9}, {kPage + 1, 4 * kPage}}) {
    const auto pieces = [&, begin, end](Tensors& t, bool load) {
      std::vector<mqb::mnemosyne::CopyPiece> out;
      for (uint32_t c = 0; c < t.cards; ++c)
        mqb::speculation::kv_pieces({c, t.cards}, t.of(c), begin, end, std::span(table).subspan(begin / kPage), load, out);
      return out;
    };
    std::vector<uint8_t> image[2];
    for (const uint32_t cards : {1u, 2u}) {
      Tensors t(cards, row_bytes, 5 * size_t(kPage));
      t.write();
      image[cards - 1].assign(size_t(end - begin) * 20, 0);
      copy(pieces(t, false), image[cards - 1], false);
    }
    CHECK(image[0] == image[1]);
    size_t at = 0;   // the positions in order, tensor after tensor
    for (size_t t = 0; t < row_bytes.size(); ++t)
      for (uint32_t p = begin; p < end; ++p)
        for (size_t b = 0; b < row_bytes[t]; ++b)
          CHECK_EQ(image[0][at++], Tensors::value(t, size_t(table[p / kPage]) * kPage + p % kPage, b));
    for (const uint32_t cards : {1u, 2u}) {
      Tensors t(cards, row_bytes, 5 * size_t(kPage));
      copy(pieces(t, true), image[0], true);
      std::vector<uint8_t> back(image[0].size(), 0);
      copy(pieces(t, false), back, false);
      CHECK(back == image[0]);
    }
  }
}

// The global layers' pages and the weight copies the pool's segments hold until requests need them.
void pages_and_copies() {
  const Muse15Desc& d = muse15();
  // a position of the global layers: 13 x 320 bytes (4-bit K and V and their scales), half of them on each of two cards
  CHECK_EQ(muse::page_bytes(d), size_t(4160) * mqb::mnemosyne::kKvPage);
  CHECK_EQ(muse::page_bytes(d, 2), size_t(2080) * mqb::mnemosyne::kKvPage);
  for (const uint32_t cards : {1u, 2u}) {
    size_t every = 0;
    for (const MuseLinearId id : d.layer_linears()) every += size_t(d.layers) * d.linear(id).K * d.linear(id).N / cards * 2;
    size_t all = 0;
    for (const muse::CopyPlace& c : muse::copy_places(d, ~size_t(0), 0, cards)) all += c.bytes;
    CHECK_EQ(all, every);
    // the copies in the segments lie back to back in layer order, none past the end
    const size_t own_room = size_t(2) << 30, lent = size_t(40 * muse::kPoolSeg) * muse::page_bytes(d, cards);
    size_t at = 0, own = 0;
    for (const muse::CopyPlace& c : muse::copy_places(d, own_room, lent, cards)) {
      if (c.in == muse::CopyPlace::In::Own) own += c.bytes;
      if (c.in != muse::CopyPlace::In::Segments) continue;
      CHECK_EQ(c.at, at);
      at += c.bytes;
    }
    CHECK(own > 0 && own <= own_room && at > lent / 2 && at <= lent);
  }
}
}  // namespace

// What a card holds of a row other than its share: the cards' parts of a page behind each other, a row for four
// positions the same on every card, and one only the last card has.
void held() {
  using Holds = mqb::speculation::CardRows::Holds;
  constexpr uint32_t kPage = mqb::mnemosyne::kKvPage, kPages = 5;
  const std::vector<uint32_t> table{3, 4, 0, 2};
  const uint32_t begin = 8, end = 2 * kPage + 10;
  for (const uint32_t cards : {1u, 2u}) {
    struct Mem {
      std::vector<uint8_t> parts, keys, alone;
    };
    const auto tensors = [&](Mem& m, uint32_t rank) {
      std::vector<mqb::speculation::CardRows> t{{.base = m.parts.data(), .row_bytes = 8 / cards, .holds = Holds::PageShare},
                                       {.base = m.keys.data(), .row_bytes = 4, .holds = Holds::Whole, .positions = 4}};
      if (rank + 1 == cards)
        t.push_back({.base = m.alone.data(), .row_bytes = 4, .holds = Holds::Alone, .rewritten = true});
      return t;
    };
    const auto pieces = [&](std::vector<Mem>& mem, bool load) {
      std::vector<mqb::mnemosyne::CopyPiece> out;
      for (uint32_t c = 0; c < cards; ++c)
        mqb::speculation::kv_pieces({c, cards}, tensors(mem[c], c), begin, end, table, load, out);
      return out;
    };
    const size_t rows = size_t(kPages) * kPage;
    const std::vector<Mem> none(cards, Mem{std::vector<uint8_t>(rows * 8 / cards, 0xEE), std::vector<uint8_t>(rows, 0xEE),
                                           std::vector<uint8_t>(rows * 4, 0xEE)});
    std::vector<Mem> from = none, to = none;
    for (uint32_t c = 0; c < cards; ++c) {
      for (size_t i = 0; i < from[c].parts.size(); ++i) from[c].parts[i] = uint8_t(i * 7 + i / 251 + c * 101);
      for (size_t i = 0; i < rows; ++i) from[c].keys[i] = uint8_t(i * 5 + i / 253);
      for (size_t i = 0; i < from[c].alone.size(); ++i) from[c].alone[i] = uint8_t(i * 3 + i / 241);
    }
    const uint32_t n = end - begin, keys = end / 4 - begin / 4;
    std::vector<uint8_t> image(size_t(n) * 8 + size_t(keys) * 4 + size_t(n) * 4, 0);
    const std::vector<mqb::mnemosyne::CopyPiece> save = pieces(from, false);
    size_t bytes = 0;
    for (const mqb::mnemosyne::CopyPiece& p : save) {
      CHECK(p.plain());
      CHECK_EQ(p.rewritten, p.at >= size_t(n) * 8 + size_t(keys) * 4);
      bytes += p.count * p.row_bytes;
    }
    CHECK_EQ(bytes, image.size());   // every byte once: a whole row is saved from one card
    copy(save, image, false);
    copy(pieces(to, true), image, true);
    for (uint32_t c = 0; c < cards; ++c)
      for (uint32_t p = begin; p < end; ++p) {
        const size_t row = size_t(table[p / kPage]) * kPage + p % kPage, part = 8 / cards;
        for (size_t b = 0; b < part; ++b) CHECK_EQ(to[c].parts[row * part + b], from[c].parts[row * part + b]);
        if (p / 4 < end / 4)
          for (size_t b = 0; b < 4; ++b) CHECK_EQ(to[c].keys[row / 4 * 4 + b], from[0].keys[row / 4 * 4 + b]);
        if (c + 1 == cards)
          for (size_t b = 0; b < 4; ++b) CHECK_EQ(to[c].alone[row * 4 + b], from[c].alone[row * 4 + b]);
      }
    // card 0's part of the first page's rows, then card 1's
    for (uint32_t c = 0; c < cards; ++c)
      CHECK_EQ(image[size_t(c) * (kPage - begin) * (8 / cards)], from[c].parts[(size_t(table[0]) * kPage + begin) * (8 / cards)]);
    // rows of a page from its first on, a row for four positions whole
    std::vector<mqb::mnemosyne::CopyPiece> page;
    mqb::speculation::page_pieces({0, cards}, tensors(from[0], 0), 2, 5, page);
    CHECK_EQ(page[1].row_bytes, size_t(2 * 4));
    CHECK(page[1].dev == from[0].keys.data() + 2 * (kPage / 4) * 4);
  }
}

// A tensor whose rows lie turned in tiles of 16 positions, as a sparse attention's keys do, held by the first of two cards:
// any run of positions there and back, over pages that lie apart, and nothing else of the tiles touched.
void turned() {
  constexpr uint32_t kPage = mqb::mnemosyne::kKvPage;
  constexpr size_t kRow = 32, kWords = kRow / 4;
  const std::vector<uint32_t> table{2, 0, 1};
  std::vector<uint32_t> from(3 * kPage * kWords), to(from.size(), 7);
  const auto word = [&](uint32_t pos, size_t w) {
    const size_t row = size_t(table[pos / kPage]) * kPage + pos % kPage;
    return row / 16 * 16 * kWords + w * 16 + row % 16;
  };
  for (uint32_t pos = 0; pos < 3 * kPage; ++pos)
    for (size_t w = 0; w < kWords; ++w) from[word(pos, w)] = pos * 100 + uint32_t(w);
  using mqb::speculation::CardRows;
  for (const auto& [begin, end] : {std::pair{0u, 5u}, std::pair{3u, 9u}, std::pair{16u, 48u}, std::pair{2040u, 4111u}}) {
    std::vector<uint8_t> image(size_t(end - begin) * kRow);
    const auto pieces = [&](std::vector<uint32_t>& mem, bool load) {
      std::vector<mqb::mnemosyne::CopyPiece> out;
      for (uint32_t c = 0; c < 2; ++c) {
        const CardRows t{.base = c == 0 ? reinterpret_cast<uint8_t*>(mem.data()) : nullptr, .row_bytes = kRow,
                         .holds = CardRows::Holds::Alone, .turned = 16};
        mqb::speculation::kv_pieces({c, 2}, std::span(&t, 1), begin, end, std::span(table).subspan(begin / kPage), load, out);
      }
      return out;
    };
    std::ranges::fill(to, 7u);
    copy(pieces(from, false), image, false);
    copy(pieces(to, true), image, true);
    for (uint32_t pos = 0; pos < 3 * kPage; ++pos)
      for (size_t w = 0; w < kWords; ++w) CHECK_EQ(to[word(pos, w)], pos >= begin && pos < end ? pos * 100 + uint32_t(w) : 7u);
  }
}

int main() {
  pages_and_copies();
  table();
  words();
  rings();
  pages();
  held();
  turned();
  std::printf("muse15_lists_test: the lists, the steps' words and the images of a chat\n");
}
