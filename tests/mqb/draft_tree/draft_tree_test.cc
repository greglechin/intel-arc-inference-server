// draft_tree: a draft's nodes best first from a drafter's odds, its trunk, the tables its verify reads, the path that
// stands and the rows its commit moves. On random tables (2000 of them, 7 and 15 nodes, depth 15): every node's parent
// comes first, the odds fall and are the path's product, every one of the asked nodes is at least as likely as every
// node left out, the trunk is each row's likeliest candidate and whole; the first n nodes of a larger tree are the tree
// of n; the ancestor masks are the parents' paths and the visiting order is tree_schedule's; each row's 32 bytes
// (TreeRow) hold its path and that order; the ids that stand follow the target's picks down the tree; the moves put any
// path's rows where a chain's are; a tree asked for node by node is the whole one's beginning. A drafter whose chain dominates gives the chain, whose tables are the chain list's.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <span>
#include <vector>

#include "check.h"
#include "mqb/draft_tree/draft_tree.h"
#include "mqb/draft_tree/path.h"
#include "mqb/draft_tree/rows.h"

namespace {
using namespace mqb::draft_tree;

constexpr uint32_t kDepth = 15, kWidth = 16, kAnchor = 7;

// A drafter's table: the odds of row j's candidate c behind candidate s of the row before (row 0: s = 0).
struct Table {
  std::array<std::array<std::array<double, kWidth>, kWidth>, kDepth> p;
  static uint32_t id(uint32_t j, uint32_t c) { return 1000 * (j + 1) + c; }
  const double* row(uint32_t j, uint32_t sender) const { return p[j][j == 0 ? 0 : sender % 1000].data(); }
  Growing growing(uint32_t nodes, uint32_t depth = kDepth, std::span<const uint32_t> chosen = {}, uint32_t* rows = nullptr) const;
  void grow(TreeNodes& t, uint32_t nodes, uint32_t depth = kDepth) const { t = growing(nodes, depth).whole(); }
};

struct TableScores final : Scores {
  const Table& t;
  uint32_t* rows;   // those scored
  TableScores(const Table& table, uint32_t* n) : t(table), rows(n) {}
  uint32_t id(uint32_t j, uint32_t c) const override { return Table::id(j, c); }
  void odds(uint32_t j, uint32_t sender, double* out) override {
    CHECK_EQ(j == 0 ? sender : sender / 1000, j == 0 ? kAnchor : j);
    std::copy_n(t.row(j, sender), kWidth, out);
    if (rows) ++*rows;
  }
};

Growing Table::growing(uint32_t nodes, uint32_t depth, std::span<const uint32_t> chosen, uint32_t* rows) const {
  return Growing(kAnchor, nodes, depth, kWidth, std::make_unique<TableScores>(*this, rows), chosen);
}

Table random_table(std::mt19937& g, double spread, double chain = 0) {
  Table t;
  std::normal_distribution<double> n(0.0, spread);
  for (auto& senders : t.p)
    for (auto& row : senders) {
      double sum = 0;
      for (uint32_t c = 0; c < kWidth; ++c) sum += row[c] = std::exp(n(g) + (c == 3 ? chain : 0));
      for (double& x : row) x /= sum;
    }
  return t;
}

// The run of a tree's first `nodes` nodes.
std::vector<uint8_t> parents(const DraftTree& t, uint32_t nodes) {
  std::vector<uint8_t> parent{0};
  for (uint32_t n = 0; n < nodes; ++n) parent.push_back(row_of(t.parent[n]));
  return parent;
}

void check_tables(const std::vector<uint8_t>& parent) {
  const uint32_t rows = uint32_t(parent.size());
  const std::vector<TreeStep> steps = tree_schedule({parent.begin() + 1, parent.end()});
  TreeRow row[kMostRows];
  tree_rows(parent, rows, row);
  uint32_t deepest = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<uint8_t> path{uint8_t(r)};
    while (path.back() != 0) path.push_back(parent[path.back()]);
    std::ranges::reverse(path);
    deepest = std::max(deepest, uint32_t(path.size()) - 1);
    CHECK_EQ(uint32_t(row[r].depth), uint32_t(path.size()) - 1);
    CHECK_EQ(uint32_t(row[r].index), r);
    for (uint32_t d = 0; d < 16; ++d) CHECK_EQ(uint32_t(row[r].path[d]), d < path.size() ? path[d] : uint32_t(TREE_NONE));
    CHECK_EQ(uint32_t(row[r].visit), uint32_t(steps[r].row));
    CHECK_EQ(uint32_t(row[r].restore), uint32_t(uint8_t(steps[r].restore)));
    CHECK_EQ(uint32_t(row[r].save), uint32_t(uint8_t(steps[r].save)));
    for (const uint8_t z : row[r].zero) CHECK_EQ(uint32_t(z), 0u);
  }
  CHECK_EQ(depth_of(parent), deepest);
  mqb::blocks::TreeDesc desc{};
  std::memset(&desc, 0xA5, sizeof desc);
  describe(desc, parent);
  CHECK(desc.rows == rows && desc.path_n == 0);
  for (uint32_t r = 0; r < kMostRows; ++r) {   // a row past the tree sees the anchor and itself
    uint32_t want = 1u << r | 1u;
    for (uint32_t a = r; r < rows && a != 0;) want |= 1u << (a = parent[a]);
    CHECK_EQ(uint32_t(desc.anc[r]), want);
    CHECK_EQ(uint32_t(desc.depth[r]), r < rows ? row[r].depth : 1u);
    CHECK_EQ(uint32_t(desc.parent[r]), r < rows ? parent[r] : 0u);
    CHECK_EQ(uint32_t(desc.sched[r][0]), r < rows ? row[r].visit : 0u);
    CHECK_EQ(uint32_t(desc.sched[r][1]), r < rows ? row[r].restore : uint32_t(TREE_NONE));
    CHECK_EQ(uint32_t(desc.sched[r][2]), r < rows ? row[r].save : uint32_t(TREE_NONE));
    CHECK(desc.sched[r][3] == 0 && desc.path[r] == 0);
  }
}

void check_tree(const Table& table, uint32_t nodes, std::mt19937& g) {
  TreeNodes made;
  table.grow(made, nodes);
  const DraftTree t = made.tree();
  CHECK(t.size() >= nodes && t.ids.size() == t.size() && t.parent.size() == t.size());
  // each behind its parent, one row deeper, with the odds of its path; the odds fall
  std::vector<uint32_t> depth(t.size());
  for (uint32_t n = 0; n < t.size(); ++n) {
    const uint8_t p = t.parent[n];
    CHECK(p == kRoot || p < n);
    depth[n] = p == kRoot ? 0 : depth[p] + 1;
    const uint32_t c = t.ids[n] % 1000;
    CHECK_EQ(t.ids[n], Table::id(depth[n], c));
    const double given = table.row(depth[n], p == kRoot ? kAnchor : t.ids[p])[c];
    CHECK_EQ(made.given[n], given);
    CHECK_EQ(t.odds[n], (p == kRoot ? 1.0 : t.odds[p]) * given);
    CHECK(n == 0 || t.odds[n] <= t.odds[n - 1]);
  }
  // best first: no node left out, a child of one of the asked or of the pending id, is likelier than the last of them
  for (uint32_t at = 0; at <= nodes; ++at) {
    const uint8_t p = at == 0 ? kRoot : uint8_t(at - 1);
    const uint32_t d = at == 0 ? 0 : depth[p] + 1;
    if (d == kDepth) continue;
    std::set<uint32_t> kids;
    for (uint32_t n = 0; n < nodes; ++n)
      if (t.parent[n] == p) kids.insert(t.ids[n] % 1000);
    const double* const row = table.row(d, p == kRoot ? kAnchor : t.ids[p]);
    for (uint32_t c = 0; c < kWidth; ++c)
      if (!kids.contains(c)) CHECK((p == kRoot ? 1.0 : t.odds[p]) * row[c] <= t.odds[nodes - 1]);
  }
  // the trunk: each row's likeliest candidate behind the one before, to the last row; behind the asked nodes only it
  std::vector<uint8_t> line;
  trunk(t, line);
  CHECK_EQ(line.size(), size_t(kDepth));
  uint32_t sender = kAnchor;
  for (uint32_t j = 0; j < kDepth; ++j) {
    const double* const row = table.row(j, sender);
    CHECK_EQ(t.ids[line[j]], Table::id(j, uint32_t(std::max_element(row, row + kWidth) - row)));
    sender = t.ids[line[j]];
  }
  for (uint32_t n = nodes; n < t.size(); ++n) CHECK(std::ranges::contains(line, n));
  // a smaller tree is the first nodes of a larger one
  TreeNodes large;
  table.grow(large, 15);
  CHECK(std::equal(t.ids.begin(), t.ids.begin() + nodes, large.ids.begin()));
  CHECK(std::equal(t.parent.begin(), t.parent.begin() + nodes, large.parent.begin()));

  const std::vector<uint8_t> parent = parents(t, nodes);
  check_tables(parent);
  std::vector<uint32_t> ids{kAnchor};
  ids.insert(ids.end(), t.ids.begin(), t.ids.begin() + nodes);
  // the target picks a random row's path, then an id off the tree
  std::vector<uint8_t> want{uint8_t(1 + g() % nodes)};
  while (parent[want.back()] != 0) want.push_back(parent[want.back()]);
  std::ranges::reverse(want);
  std::vector<uint32_t> out(ids.size(), 99);
  uint32_t row = 0;
  for (const uint8_t r : want) out[row] = ids[r], row = r;
  std::vector<uint8_t> path;
  std::vector<uint32_t> asked;
  CHECK_EQ(stand(ids, parent, [&](uint32_t r) { return asked.push_back(r), out[r]; }, path), 99u);
  CHECK(path == want);
  CHECK(asked.size() == want.size() + 1 && asked[0] == 0 && std::equal(want.begin(), want.end(), asked.begin() + 1));
  // a path that is there already goes on from its last row
  std::vector<uint8_t> rest(want.begin(), want.begin() + 1);
  CHECK_EQ(stand(ids, parent, [&](uint32_t r) { return out[r]; }, rest), 99u);
  CHECK(rest == want);

  // the commit: the moves, done one after another on rows across a ring's end, put the path where a chain's rows are
  want.insert(want.begin(), 0);
  std::vector<uint32_t> ring(32);
  const auto place = [](uint32_t i) { return (25 + i) % 32; };
  for (uint32_t r = 0; r < ids.size(); ++r) ring[place(r)] = 100 + r;
  path_moves(want, [&](uint32_t from, uint32_t to) { ring[place(to)] = ring[place(from)]; });
  for (uint32_t i = 0; i < want.size(); ++i) CHECK_EQ(ring[place(i)], 100u + want[i]);
}

void chains() {
  const std::vector<uint32_t> ids{5, 6, 7, 8};
  const std::vector<double> odds{0.9, 0.8, 0.7, 0.6};
  const DraftTree t = chain(ids, odds);
  std::vector<uint8_t> line;
  trunk(t, line);
  CHECK(line == (std::vector<uint8_t>{0, 1, 2, 3}));   // a tree without branches is its own trunk
  CHECK(t.parent[0] == kRoot && t.parent[3] == 2 && is_chain(parents(t, 4)));
  TreeNodes made;
  for (const uint32_t id : ids) made.follow(id, 0.5);
  CHECK(std::ranges::equal(made.parent, t.parent) && made.odds.back() == 0.0625);
  CHECK(chain({}, {}).empty());
  // a chain's rows stand as any tree's
  const std::vector<uint32_t> run{4, 5, 6, 7, 8}, out{5, 6, 7, 1, 9};
  {
    std::vector<uint8_t> path;
    CHECK_EQ(stand(run, parents(t, 4), [&](uint32_t r) { return out[r]; }, path), 1u);
    CHECK(path == (std::vector<uint8_t>{1, 2, 3}));
  }
  // of two children with one id the first stands
  std::vector<uint8_t> path;
  stand(std::array<uint32_t, 3>{1, 2, 2}, std::array<uint8_t, 3>{0, 0, 0}, [](uint32_t r) { return r == 0 ? 2u : 3u; }, path);
  CHECK(path == (std::vector<uint8_t>{1}));
  path_moves(std::vector<uint8_t>{0, 1, 2, 3}, [](uint32_t, uint32_t) { CHECK(false); });   // a chain moves none

  const std::vector<uint8_t> all{0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, side{0, 0, 1, 1};
  CHECK(is_chain(all) && is_chain({}) && !is_chain(side));
  TreeRow row[16], bare[16], pad[2];
  tree_rows(all, 16, row);
  tree_rows({}, 16, bare);
  CHECK(std::memcmp(row, bare, sizeof row) == 0);
  for (uint32_t r = 0; r < 16; ++r) {
    CHECK(row[r].depth == r && row[r].index == r && row[r].visit == r);
    CHECK(row[r].restore == TREE_NONE && row[r].save == TREE_NONE);
  }
  tree_pad(pad, 0, 2);
  CHECK(std::memcmp(&pad[0], &row[0], sizeof(TreeRow)) == 0 && std::memcmp(&pad[1], &row[0], sizeof(TreeRow)) == 0);
}

// A candidate that never stands, or whose odds are no number, is in no tree.
void never() {
  Table t;
  for (auto& senders : t.p)
    for (auto& row : senders) row.fill(0);
  t.p[0][0][2] = 0.5, t.p[0][0][4] = NAN, t.p[1][2][9] = 0.25;
  TreeNodes made;
  t.grow(made, 7);
  CHECK(made.ids == (std::vector<uint32_t>{Table::id(0, 2), Table::id(1, 9)}));
  CHECK_EQ(made.odds[1], 0.125);
}

// Equal odds: the drafter's own chain is the trunk, whatever candidates it chose.
void ties() {
  Table t;
  for (auto& senders : t.p)
    for (auto& row : senders) row.fill(0);
  for (uint32_t j = 0; j < kDepth; ++j)
    for (uint32_t s = 0; s < kWidth; ++s) t.p[j][s][1] = t.p[j][s][3] = 0.5;
  const std::vector<uint32_t> chosen{Table::id(0, 3), Table::id(1, 3), Table::id(2, 1)};
  const TreeNodes made = t.growing(2, 3, chosen).whole();
  std::vector<uint8_t> line;
  trunk(made.tree(), line);
  CHECK_EQ(line.size(), size_t(3));
  for (uint32_t j = 0; j < 3; ++j) CHECK_EQ(made.ids[line[j]], chosen[j]);
}

// A tree that is asked for its nodes one by one is the whole one's beginning, and scores a row only for a node off its
// trunk that others were asked behind.
void grows(const Table& t, std::mt19937& g) {
  uint32_t rows = 0;
  Growing some = t.growing(31, kDepth, {}, &rows);
  CHECK_EQ(rows, kDepth);
  Growing all = t.growing(31);
  std::vector<uint8_t> line;
  const TreeNodes& whole = all.whole();
  trunk(whole.tree(), line);
  CHECK_EQ(some.line().size(), uint32_t(line.size()));
  for (uint32_t j = 0; j < line.size(); ++j) {
    CHECK_EQ(some.line().ids[j], whole.ids[line[j]]);
    CHECK_EQ(some.line().odds[j], whole.odds[line[j]]);
  }
  const uint32_t n = 1 + g() % 31;
  if (n > 5) CHECK_EQ(some.odds(4), whole.odds[4]);   // several at once
  for (uint32_t i = 0; i < n; ++i) CHECK_EQ(some.odds(i), whole.odds[i]);
  CHECK_EQ(some.grown().size(), n);
  CHECK(rows < kDepth + n);
  CHECK(std::equal(some.grown().ids.begin(), some.grown().ids.end(), whole.ids.begin()));
  CHECK(std::equal(some.grown().parent.begin(), some.grown().parent.end(), whole.parent.begin()));
  CHECK_EQ(some.odds(31), -1.0);
  CHECK_EQ(&some.take(false), &some.line());
  CHECK_EQ(&some.take(true), &some.grown());
}

}  // namespace

int main() {
  std::mt19937 g(53);
  for (int i = 0; i < 2000; ++i) check_tree(random_table(g, i % 2 ? 1.0 : 4.0), i % 4 < 2 ? 7 : 15, g);
  for (int i = 0; i < 500; ++i) grows(random_table(g, i % 2 ? 1.0 : 4.0), g);
  // a chain that dominates: the tree is the chain
  TreeNodes made;
  random_table(g, 0.1, 100).grow(made, 15);
  CHECK(made.size() == 15 && is_chain(parents(made.tree(), 15)));
  chains();
  never();
  ties();
  std::println("draft_tree_test: OK (2000 random tables at 7 and 15 nodes, a dominant chain is the chain list)");
}
