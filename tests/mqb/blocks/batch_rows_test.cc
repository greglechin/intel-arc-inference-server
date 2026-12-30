// mqb/blocks/batch_rows.h on the host - the row table's device layout, the rules a table keeps, the slots' KV bases and a
// draft tree's rows. No device.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "check.h"
#include "contract_death.h"
#include "kernels/kernels.h"
#include "mqb/blocks/batch_rows.h"

namespace {
using mqb::blocks::BatchLayout;
using mqb::blocks::BatchRow;
using mqb::blocks::RowRun;
using mqb::blocks::SlotSpec;

void check_device_layout() {
  // The kernels' BROW_* words (src/kernels/CMakeLists.txt) mirror BatchRow's fields: record.cc
  // static_asserts the pair; the values are repeated here so a moved field fails a host test too.
  CHECK_EQ(mqb::blocks::kBatchRowWords, 8u);
  CHECK_EQ(kernels::batch_row::kWords, mqb::blocks::kBatchRowWords);
  CHECK_EQ(kernels::batch_row::kPos, 0u);
  CHECK_EQ(kernels::batch_row::kKvBase, 1u);
  CHECK_EQ(kernels::batch_row::kSrc, 2u);
  CHECK_EQ(kernels::batch_row::kDst, 3u);
  CHECK_EQ(kernels::batch_row::kSlot, 4u);
  CHECK_EQ(kernels::batch_row::kShift, 7u);
  CHECK_EQ(sizeof(mqb::blocks::BatchRowTable), size_t{1024});   // 32 rows
}

void check_rules() {
  const BatchLayout lay{{{36864, true}, {8192, true}, {8192, true}, {8192, true}}};
  CHECK_EQ(lay.total(), 61440u);
  CHECK_EQ(lay.kv_base(0), 0u);
  CHECK_EQ(lay.kv_base(1), 36864u);
  CHECK_EQ(lay.kv_base(3), 36864u + 2 * 8192);
  // 2 slots x 4 rows (an MTP-shaped step): every row's base, src, dst, position.
  const mqb::blocks::RowTable t = mqb::blocks::make_rows(lay, {{0, 32768, 4, 0, {4, 5, 6, 7}}, {2, 4096, 4, 2, {8, 9, 10, 11}}});
  CHECK_EQ(t.size(), size_t{8});
  CHECK_EQ(t[3].pos, 32771u);
  CHECK_EQ(t[4].kv_base, 36864u + 8192);
  CHECK_EQ(t[5].src, 2u);
  CHECK_EQ(t[7].dst, 11u);
  // each run's rotary shift (its request's images) is every one of its rows': the _MR builds read it from the table
  RowRun shifted0{0, 100, 2, 0, {4, 5}}, shifted1{2, 50, 3, 2, {8, 9, 10}};
  shifted0.shift = -37;
  const mqb::blocks::RowTable ts = mqb::blocks::make_rows(lay, {shifted0, shifted1});
  CHECK(ts[0].shift == -37 && ts[1].shift == -37 && ts[2].shift == 0 && ts[4].shift == 0);
  CHECK_EQ(t[0].shift, 0);
  // A run may write its own src (the tile is read before the first write: in-place row 0).
  CHECK(!dies([&] { mqb::blocks::make_rows(lay, {{1, 10, 2, 1, {1, 5}}, {3, 10, 1, 3, {3}}}); }));
  // The rules.
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {}); }));                                            // no row
  // 9 rows in two runs is a step (the 16-row list's); a run of 9 rows is not.
  CHECK(!dies([&] { mqb::blocks::make_rows(lay, {{0, 0, 5, 0, {4, 5, 6, 7, 8}}, {1, 0, 4, 1, {9, 10, 11, 12}}}); }));
  {
    std::vector<mqb::blocks::BatchRow> r9(9);
    for (uint32_t m = 0; m < 9; ++m) r9[m].pos = m;   // slot 0, kv_base 0, one src
    CHECK(dies([&] { mqb::blocks::check_rows(r9, lay, true); }));
    r9.resize(8);
    CHECK(!dies([&] { mqb::blocks::check_rows(r9, lay, true); }));
  }
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{4, 0, 1, 4, {5}}}); }));                             // no slot 4
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{1, 8191, 2, 1, {5, 6}}}); }));                       // past the slot
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{1, 10, 1, 1, {5}}, {2, 10, 1, 2, {6}}, {1, 11, 1, 1, {7}}}); }));  // split
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{1, 10, 2, 1, {5, 5}}}); }));                         // one dst twice
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{1, 10, 1, 1, {2}}, {2, 10, 1, 2, {6}}}); }));          // another run's src
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{1, 10, 1, 3, {5}}, {2, 10, 1, 3, {6}}}); }));          // one src, two runs
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{1, 10, 2, 1, {5}}}); }));                            // dsts != rows
  // Rows built by hand: a position gap and a src change inside a run, a wrong base.
  mqb::blocks::RowTable r = mqb::blocks::make_rows(lay, {{1, 10, 3, 1, {5, 6, 7}}});
  r[2].pos = 13;
  CHECK(dies([&] { mqb::blocks::check_rows(r, lay); }));
  r[2].pos = 12;
  r[1].src = 2;
  CHECK(dies([&] { mqb::blocks::check_rows(r, lay); }));
  r[1].src = 1;
  r[0].kv_base = 0;
  CHECK(dies([&] { mqb::blocks::check_rows(r, lay); }));
}

// a KV page pool's sequences - every one at the per-request cap. A row's base is its sequence's region of
// the page table (kv_pages(cap) entries a sequence, whole pages); a row may sit anywhere below the cap, never at it.
void check_pool_layout() {
  const uint32_t cap = 36864 + 1000;   // 19 pages
  BatchLayout lay;
  for (int q = 0; q < 4; ++q) lay.slots.push_back({cap, true});
  CHECK_EQ(lay.kv_base(1), 19u * mqb::mnemosyne::kKvPage);
  CHECK_EQ(lay.kv_base(3), 3u * 19 * mqb::mnemosyne::kKvPage);
  CHECK_EQ(lay.total(), 4u * 19 * mqb::mnemosyne::kKvPage);   // the table's entries x kKvPage
  const mqb::blocks::RowTable t = mqb::blocks::make_rows(lay, {{0, cap - 4, 4, 0, {4, 5, 6, 7}}, {3, 40, 4, 12, {12, 13, 14, 15}}});
  CHECK_EQ(t[4].kv_base, 3u * 19 * mqb::mnemosyne::kKvPage);
  CHECK(dies([&] { mqb::blocks::make_rows(lay, {{2, cap - 1, 2, 8, {8, 9}}}); }));   // a row at the cap
  std::printf("pool layout: 4 sequences of %u, bases a table region of 19 pages each\n", cap);
}

// A list of draft trees, for every model: a row's position is its depth's and its place in the caches its index's; rows
// past the list's last one are valid anchors (depth and index 0: a kernel may read all of them); and the commit list finds
// the kept path's last row in its request's first one.
void check_trees() {
  BatchLayout lay;
  lay.slots = {{8192}, {8192}, {8192}};
  const std::vector<std::vector<uint8_t>> parents = {
      {0, 0, 1, 2, 1, 0, 5, 6, 7, 5, 8, 10}, {0}, {0, 0, 1}};   // a tree beside a request without drafts and a chain
  const uint32_t pos[] = {2040, 7, 300};
  std::array<mqb::draft_tree::TreeRow, 32> trees;
  std::memset(trees.data(), 0xAA, sizeof(trees));
  mqb::blocks::RowRuns runs;
  uint32_t M = 0;
  for (uint32_t s = 0; s < parents.size(); ++s) {
    mqb::draft_tree::tree_rows(parents[s], uint32_t(parents[s].size()), &trees[M]);
    RowRun r;
    r.slot = r.src = s;
    r.pos = pos[s];
    r.rows = uint32_t(parents[s].size());
    r.dst.assign(r.rows, s);
    r.tree = {&trees[M], r.rows};
    runs.push_back(r);
    M += r.rows;
  }
  mqb::draft_tree::tree_pad(trees.data(), M, uint32_t(trees.size()));
  for (uint32_t r = M; r < trees.size(); ++r) CHECK(trees[r].depth == 0 && trees[r].index == 0 && trees[r].path[0] == 0);
  const mqb::blocks::RowTable t = mqb::blocks::make_rows(lay, runs, /*deferred=*/true);
  CHECK_EQ(t.size(), size_t(M));
  mqb::blocks::BatchRowTable table{};
  uint32_t row = 0;
  for (uint32_t s = 0; s < parents.size(); ++s) {
    const uint32_t row0 = row;
    std::vector<uint32_t> depth(parents[s].size(), 0);
    for (uint32_t i = 0; i < depth.size(); ++i, ++row) {
      if (i > 0) depth[i] = depth[parents[s][i]] + 1;
      CHECK_EQ(t[row].pos, pos[s] + depth[i]);
      CHECK_EQ(t[row].kv_base + t[row].pos, lay.kv_base(s) + pos[s] + i);
      table.row[row] = t[row];
    }
    for (uint32_t kept = 0; kept < depth.size(); ++kept) {   // the path that ends at each row
      std::vector<uint8_t> path{uint8_t(kept)};
      while (path.front() != 0) path.insert(path.begin(), parents[s][path.front()]);
      CHECK_EQ(uint32_t(path.size()), depth[kept] + 1);
      mqb::blocks::mark_kept(table, row0, path);
      CHECK_EQ(table.row[row0].src, kept);
      for (uint32_t i = 1; i < depth.size(); ++i) CHECK_EQ(table.row[row0 + i].src, s);
    }
  }
}
}  // namespace

int main() {
  check_device_layout();
  check_trees();
  check_rules();
  check_pool_layout();
  std::printf("batch_rows_test OK\n");
  return 0;
}
