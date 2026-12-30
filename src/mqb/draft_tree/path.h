#pragma once
// Which of a draft's rows stand once the model has answered, and where the kept ones go. Rows and parents are a run's
// (rows.h): a parent a row, a chain's each the row before.
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace mqb::draft_tree {

// `draw(row)`: the id the model writes behind that row - its best one, or a sampled request's draw at the row's
// position. The row's child with that id stands and is asked next (of two with one id the first); where no child has
// it, that id comes back: the one behind the path. The rows that stand are appended to `path`; it goes on from the row
// `path` ends in, from the anchor where it is empty. The ids are those plain steps write at the same positions,
// whatever was drafted.
template <class Draw>
uint32_t stand(std::span<const uint32_t> ids, std::span<const uint8_t> parent, Draw&& draw, std::vector<uint8_t>& path) {
  for (uint32_t row = path.empty() ? 0 : path.back();; row = path.back()) {
    const uint32_t id = draw(row);
    uint32_t next = row + 1;
    while (next < ids.size() && !(ids[next] == id && parent[next] == row)) ++next;
    if (next >= ids.size()) return id;
    path.push_back(uint8_t(next));
  }
}

// The kept path (path[0] = 0, path[d] the row at depth d) to the places a chain has its rows: f(i, d), the row of index i
// goes to index d. Depth ascends and a row is never before its depth, so in this order no copy lands on a row still to be
// read. A kept chain moves none.
template <class F>
void path_moves(std::span<const uint8_t> path, F&& f) {
  for (uint32_t d = 1; d < path.size(); ++d) {
    if (path[d] < d) throw std::logic_error("path_moves: a row before its depth");
    if (path[d] != d) f(uint32_t(path[d]), d);
  }
}

}  // namespace mqb::draft_tree
