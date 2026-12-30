#pragma once
// A draft tree's rows in the list that verifies it. A request's run is its pending id (row 0, the anchor) and then its
// nodes, node n in row n + 1. `parent[r]` is the row that row r follows, before it; parent[0] is unused; no parents at
// all: a chain, each row behind the one before. A row's position is the anchor's plus its depth.
//
// The kernels read a list of trees through one of two tables: a TreeRow a list row, any number of requests in one list,
// or the one description of a list that holds a single request (kernels/drafter/tree_desc.h).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

#include "mqb/blocks/control.h"
#include "mqb/draft_tree/draft_tree.h"
#include "mqb/draft_tree/schedule.h"

namespace mqb::draft_tree {

inline constexpr uint32_t kMostRows = 16;   // of one request in a list of trees

// The row of a node's parent, or of a node: kRoot's is row 0.
inline uint8_t row_of(uint8_t node) { return uint8_t(node + 1); }

// Whether rows with these parents are a chain.
inline bool is_chain(std::span<const uint8_t> parent) {
  for (uint32_t r = 1; r < parent.size(); ++r)
    if (parent[r] != r - 1) return false;
  return true;
}

// How deep the deepest row lies; 0: the anchor alone.
inline uint32_t depth_of(std::span<const uint8_t> parent) {
  std::vector<uint32_t> at(parent.size());
  for (uint32_t r = 1; r < parent.size(); ++r) at[r] = at[parent[r]] + 1;
  return at.empty() ? 0 : std::ranges::max(at);
}

// One verify row as a tree list's kernels read it: 32 bytes a list row, rows of several requests in one list.
struct TreeRow {
  uint8_t depth;     // the row's depth in its request's tree (the anchor: 0): its position is anchor + depth
  uint8_t index;     // its place among its request's rows (0 the anchor): its K, V, ring row and taps are at anchor + index
  // A recurrent state's order, by step: the entry at place s says which row of the request the state visits at step s, the
  // saved state it takes first and where it is saved after (TREE_NONE: none; schedule.h).
  uint8_t visit, restore, save;
  uint8_t zero[11];
  uint8_t path[16];  // [t]: the place of its ancestor at depth t, itself at `depth`; TREE_NONE past it
};
static_assert(sizeof(TreeRow) == 32 && offsetof(TreeRow, visit) == 2 && offsetof(TreeRow, path) == 16);

// The table's rows of one run of `rows` rows with these parents. A row's ancestors come before it, so path[] ascends
// and `index` is the last place a row reads.
inline void tree_rows(std::span<const uint8_t> parent, uint32_t rows, TreeRow* out) {
  if (rows == 0 || rows > kMostRows || (!parent.empty() && parent.size() != rows))
    throw std::invalid_argument("tree_rows: 1..16 rows, a parent a row");
  std::vector<uint8_t> behind(rows - 1);
  for (uint32_t r = 1; r < rows; ++r) behind[r - 1] = parent.empty() ? uint8_t(r - 1) : parent[r];
  const std::vector<TreeStep> steps = tree_schedule(behind);   // refuses a row before its parent
  for (uint32_t r = 0; r < rows; ++r) {
    TreeRow& t = out[r];
    std::memset(&t, 0, sizeof(t));
    std::memset(t.path, TREE_NONE, sizeof(t.path));
    if (r > 0) {
      t = out[behind[r - 1]];
      ++t.depth;
    }
    t.index = uint8_t(r);
    t.path[t.depth] = uint8_t(r);
    t.visit = steps[r].row;
    t.restore = steps[r].restore >= 0 ? uint8_t(steps[r].restore) : uint8_t(TREE_NONE);
    t.save = steps[r].save >= 0 ? uint8_t(steps[r].save) : uint8_t(TREE_NONE);
  }
}

// A list's rows past its last one, [n, rows): each an anchor alone. Kernels stop before them; one that reads a whole
// group of rows finds a valid one.
inline void tree_pad(TreeRow* t, uint32_t n, uint32_t rows) {
  for (; n < rows; ++n) tree_rows({}, 1, t + n);
}

// The description of a list of 16 rows that holds one request's tree (mqb::blocks::Control::tree): rows past the tree see
// the anchor and themselves, at depth 1, outside the visiting order; the committed path cleared.
inline void describe(blocks::TreeDesc& d, std::span<const uint8_t> parent) {
  TreeRow row[kMostRows];
  const uint32_t rows = uint32_t(parent.size());
  tree_rows(parent, rows, row);
  for (uint32_t r = 0; r < kMostRows; ++r) {
    const bool in = r < rows;
    d.parent[r] = in && r > 0 ? parent[r] : 0;
    d.depth[r] = in ? row[r].depth : 1;
    d.anc[r] = uint16_t(1u << r);
    if (r > 0) d.anc[r] |= in ? d.anc[parent[r]] : 1u;
    d.sched[r][0] = in ? row[r].visit : 0;
    d.sched[r][1] = in ? row[r].restore : uint8_t(TREE_NONE);
    d.sched[r][2] = in ? row[r].save : uint8_t(TREE_NONE);
    d.sched[r][3] = 0;
    d.path[r] = 0;
  }
  d.rows = rows;
  d.path_n = 0;
}

}  // namespace mqb::draft_tree
