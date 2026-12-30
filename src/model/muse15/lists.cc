#include "model/muse15/lists.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/muse15/sizes.h"

namespace model::muse {

std::vector<ListRow> lists(uint32_t requests, const Built& built) {
  std::vector<ListRow> t;
  const auto step = [&](ListRole role, uint32_t rows, uint32_t variants, bool at_start, uint32_t least = 1) {
    const ListRow row{.role = role, .rows = rows, .least = least, .most = std::min(requests, rows), .at_start = at_start,
                      .variants = variants, .grouped = role == ListRole::Step || role == ListRole::Tree};
    if (row.held_by(requests)) t.push_back(row);
    return row.held_by(requests);
  };
  step(ListRole::Step, 1, 1, true);
  for (const uint32_t rows : {2u, 4u, 8u, 16u}) step(ListRole::Step, rows, rows >= 4 ? 2 : 1, false);
  if (built.rows32) step(ListRole::Step, kMostRows, 1, false, 2);   // one request's rows are at most a Control's
  for (const uint32_t rows : {8u, kHalf, kMostRows}) {
    // 32 rows run in halves, each with the kernels of 16
    if (!(rows == 8 ? built.tree8 : built.tree16) || (rows == kMostRows && !built.rows32)) continue;
    if (!step(ListRole::Tree, rows, rows > kHalf ? 1 : 2, false, rows > kHalf ? 2 : 1)) continue;
    t.back().run = std::min(rows, mqb::draft_tree::kMostRows);   // a request's tree
    step(ListRole::Keep, rows, 1, false);
    t.back().kept = ListRow::kAny;
  }
  // a row's best ids, for a sampler and a grammar
  for (uint32_t rows = 1; rows <= most_rows(t); rows *= 2) step(ListRole::Best, rows, 1, false);
  return t;
}

bool has_trees(std::span<const ListRow> table) { return std::ranges::contains(table, ListRole::Tree, &ListRow::role); }

uint32_t block_keys(uint32_t len) {
  using namespace model::muse;
  return std::max(kFullBlockMin, ((len + kFullTgt - 1u) / kFullTgt + 31u) & ~31u);
}

Fill fill(const ListRow& list, std::span<const StepRun> runs, uint32_t stride, uint32_t requests, uint32_t max_len) {
  const auto bad = [](const std::string& what) { throw std::invalid_argument("muse: a step: " + what); };
  if (list.role != ListRole::Step && list.role != ListRole::Tree) bad("a list that computes no rows");
  if (runs.empty()) bad("no run");
  const bool tree = list.role == ListRole::Tree;
  std::array<bool, kMostRows> taken{};
  for (const StepRun& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    if (r.request >= requests) bad("request " + std::to_string(r.request) + " of " + std::to_string(requests));
    if (n == 0 || uint64_t(r.row0) + n > list.rows)
      bad("rows " + std::to_string(r.row0) + " to " + std::to_string(r.row0 + n) + " of a list of " +
          std::to_string(list.rows));
    if (uint64_t(r.pos) + n > max_len) bad("positions past " + std::to_string(max_len));
    if (!r.parent.empty() && (r.parent.size() != n || n > kHalf)) bad("a tree of 1 to 16 rows names a parent a row");
    if (!tree && !mqb::draft_tree::is_chain(r.parent)) bad("a draft tree in a list of chains");
    for (uint32_t i = 0; i < n; ++i)
      if (std::exchange(taken[r.row0 + i], true)) bad("two runs on row " + std::to_string(r.row0 + i));
  }

  Fill f;
  const uint32_t per = std::min(list.rows, kHalf);   // a Control's rows
  f.halves = list.rows / per;
  const auto put = [&](uint32_t row, uint32_t id, uint32_t pos, uint32_t request) {
    mqb::blocks::Control& c = f.ctrl[row / per];
    const uint32_t i = row % per;
    (list.rows > 8 ? c.wide_cur : c.cur_token)[i] = id;
    c.deep_cur[i] = pos;
    c.deep_cur[16 + i] = request;
  };
  for (uint32_t h = 0; h < f.halves; ++h) f.ctrl[h].n_active = 1, f.ctrl[h].deep_cur[32] = stride;
  // A row no run has repeats the first run's pending row: the same K and V at the same place.
  for (uint32_t row = 0; row < list.rows; ++row)
    if (!taken[row]) put(row, runs[0].ids[0], runs[0].pos, runs[0].request);
  if (tree) mqb::draft_tree::tree_pad(f.tree.data(), 0, list.rows);
  uint32_t deepest = 0;
  for (const StepRun& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    if (tree) mqb::draft_tree::tree_rows(r.parent, n, &f.tree[r.row0]);   // a chain beside a tree has its rows' paths too
    for (uint32_t i = 0; i < n; ++i) {   // a row's position is its depth's
      const uint32_t row = r.row0 + i, depth = tree ? f.tree[row].depth : i;
      deepest = std::max(deepest, depth);
      put(row, r.ids[i], r.pos + depth, r.request);
      f.ctrl[row / per].n_active = std::max(f.ctrl[row / per].n_active, row % per + 1);
    }
  }
  if (list.variants > 1 && runs.size() == 1)
    f.variant = block_keys(runs[0].pos + 1) == block_keys(runs[0].pos + deepest + 1) ? 1 : 0;
  return f;
}

}  // namespace model::muse
