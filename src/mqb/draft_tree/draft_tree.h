#pragma once
// A draft: the ids offered behind a request's pending id, each with the chance that it stands. Every source of drafts
// hands over this one form, whatever it computes them with, and everything behind it reads this form alone: the plan of
// a round, the rows a step verifies, the path the model keeps, the odds learned from it.
//
//   DraftTree   the nodes, best first. A chain is a tree without branches.
//   TreeNodes   the memory of one
//   chain()     ids one behind the other as a tree
//   trunk()     the chain in a tree
//   Growing     which branches: the nodes most likely to stand, from a drafter's odds, as many as are asked for
//
// Its rows in a list are rows.h, the order a recurrent layer visits them schedule.h, the path that stands path.h.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mqb::draft_tree {

inline constexpr uint8_t kRoot = 0xFF;          // the parent of a node that follows the pending id
inline constexpr uint32_t kMostNodes = 255;     // a node's row in its run is a byte
inline constexpr uint32_t kDeepest = 15;        // of a grown tree
inline constexpr uint32_t kMostCandidates = 64; // a draft row

// Node n has id ids[n], follows node parent[n] (kRoot: the pending id) and stands with odds[n], the nodes before it on
// its path with it. The odds fall and a node lies behind its parent, so the first n nodes are a tree for every n, the
// best of that size. `ids` is empty where the drafts are only expected: the odds before a pass.
struct DraftTree {
  std::span<const uint32_t> ids{};
  std::span<const uint8_t> parent{};
  std::span<const double> odds{};
  uint32_t size() const { return uint32_t(odds.size()); }
  bool empty() const { return odds.empty(); }
};

namespace detail {
inline constexpr std::array<uint8_t, kMostNodes> kLine = [] {
  std::array<uint8_t, kMostNodes> a{};
  a[0] = kRoot;
  for (uint32_t n = 1; n < kMostNodes; ++n) a[n] = uint8_t(n - 1);
  return a;
}();
}  // namespace detail

// Each id behind the one before it; odds[j]: ids 0..j all stand.
inline DraftTree chain(std::span<const uint32_t> ids, std::span<const double> odds) {
  if (odds.size() > kMostNodes) throw std::invalid_argument("draft_tree: a chain of more than 255 ids");
  return {ids, std::span(detail::kLine).first(odds.size()), odds};
}

// The chain in a tree, by node: from the pending id on each node's likeliest child, which is its first one. A list
// that verifies chains takes this one. A tree without branches is its own trunk.
inline void trunk(const DraftTree& t, std::vector<uint8_t>& out) {
  out.clear();
  uint8_t at = kRoot;
  for (uint32_t n = 0; n < t.size(); ++n)
    if (t.parent[n] == at) out.push_back(at = uint8_t(n));
}

// The nodes of a tree that is being made. `given[n]`: the chance that node n stands where its parent does.
struct TreeNodes {
  std::vector<uint32_t> ids;
  std::vector<uint8_t> parent;
  std::vector<double> odds, given;
  uint32_t size() const { return uint32_t(ids.size()); }
  void clear() {
    ids.clear();
    parent.clear();
    odds.clear();
    given.clear();
  }
  void add(uint32_t id, uint8_t behind, double stands) {
    if (size() == kMostNodes) throw std::length_error("draft_tree: more than 255 nodes");
    ids.push_back(id);
    parent.push_back(behind);
    odds.push_back((behind == kRoot ? 1.0 : odds.at(behind)) * stands);
    given.push_back(stands);
  }
  // The next id of a chain.
  void follow(uint32_t id, double stands) { add(id, ids.empty() ? kRoot : uint8_t(size() - 1), stands); }
  DraftTree tree() const { return {ids, parent, odds}; }
};

// A drafter that can score a draft row's candidates after any id, for one request's last draft.
class Scores {
 public:
  virtual ~Scores() = default;
  virtual uint32_t id(uint32_t j, uint32_t c) const = 0;   // candidate c of row j
  // The chance of each of row j's candidates to stand behind the id `sender`.
  virtual void odds(uint32_t j, uint32_t sender, double* out) = 0;
};

// The tree of such a drafter as it grows: its likeliest nodes, best first, up to `nodes` of them and `depth` deep, each
// made when it is first asked for, because a node costs a row of scores and a round verifies few of those a request could
// have. Its trunk is there from the start. `chosen`: the drafter's own chain, its id a row (empty: none); it outlives the
// tree. Equal odds go to the drafter's choice behind its own choices, then to the row that lies less deep, then to the
// lower candidate, so the tree is a function of the odds and that chain alone, however it is asked, and its trunk is the
// drafter's chain wherever the odds do not part them.
class Growing {
 public:
  Growing(uint32_t anchor, uint32_t nodes, uint32_t depth, uint32_t width, std::unique_ptr<Scores> scores,
          std::span<const uint32_t> chosen = {})
      : nodes_(std::min(nodes, kMostNodes - kDeepest)), depth_(std::min(depth, kDeepest)), width_(width),
        scores_(std::move(scores)), chosen_(chosen) {
    if (width_ == 0 || width_ > kMostCandidates) depth_ = 0;
    bool own = true;
    for (uint32_t j = 0; j < depth_; ++j) {
      double* const p = &on_line_.emplace_back()[0];
      scores_->odds(j, line_.ids.empty() ? anchor : line_.ids.back(), p);
      uint32_t c = width_;
      for (uint32_t k = 0; k < width_; ++k)
        if (p[k] > 0 && (c == width_ || p[k] > p[c] || (p[k] == p[c] && own && chose(j, k) && !chose(j, c)))) c = k;
      if (c == width_) break;
      own = own && chose(j, c);
      line_.follow(scores_->id(j, c), p[c]);
    }
    if (nodes_ != 0 && depth_ != 0) kids(0, anchor, kRoot, true, true, {});
  }

  // The chain from the pending id on, each row's likeliest candidate behind the one before.
  const TreeNodes& line() const { return line_; }
  // The odds of node n; below 0: the tree has no such node.
  double odds(uint32_t n) {
    while (tree_.size() <= n && more()) {}
    return n < tree_.size() ? tree_.odds[n] : -1.0;
  }
  const TreeNodes& grown() const { return tree_; }
  // What a round verifies of it: its first nodes, or the first of its trunk. taken() is the one asked for last.
  const TreeNodes& take(bool tree) {
    takes_tree_ = tree;
    return taken();
  }
  const TreeNodes& taken() const { return takes_tree_ ? tree_ : line_; }
  // All its nodes, and behind them the rest of its trunk, so that a list of chains has its whole depth too.
  const TreeNodes& whole() {
    while (more()) {}
    std::vector<uint8_t> at;
    trunk(tree_.tree(), at);
    for (uint32_t j = uint32_t(at.size()); j < line_.size(); ++j) {
      tree_.add(line_.ids[j], at.empty() ? kRoot : at.back(), line_.given[j]);
      at.push_back(uint8_t(tree_.size() - 1));
    }
    nodes_ = tree_.size();   // no node goes behind them
    return tree_;
  }

 private:
  struct Open {
    double odds = 0, given = 0;
    uint32_t j = 0, c = 0;
    uint8_t parent = kRoot;
    bool own = false;                      // it and every node before it on its path are the drafter's choice
    bool line = false;                     // ... are the trunk's
    std::array<uint8_t, kDeepest> key{};   // its path's candidates, [0, j] of them
    bool before(const Open& b) const {
      if (odds != b.odds) return odds > b.odds;
      if (own != b.own) return own;
      if (j != b.j) return j < b.j;
      if (c != b.c) return c < b.c;
      return std::memcmp(key.data(), b.key.data(), j + 1) < 0;
    }
  };
  static bool behind(const Open& a, const Open& b) { return b.before(a); }

  bool chose(uint32_t j, uint32_t c) const { return j < chosen_.size() && scores_->id(j, c) == chosen_[j]; }
  void kids(uint32_t j, uint32_t sender, uint8_t parent, bool own, bool line,
            const std::array<uint8_t, kDeepest>& key) {
    double row[kMostCandidates];
    const double* p = row;
    if (line) p = on_line_[j].data();   // its scores are there
    else scores_->odds(j, sender, row);
    for (uint32_t c = 0; c < width_; ++c) {
      if (!(p[c] > 0)) continue;   // it never stands
      Open& o = open_.emplace_back(Open{(parent == kRoot ? 1.0 : tree_.odds[parent]) * p[c], p[c], j, c, parent,
                                        own && chose(j, c), line && scores_->id(j, c) == line_.ids[j], key});
      o.key[j] = uint8_t(c);
      std::ranges::push_heap(open_, behind);
    }
  }
  // The likeliest node not yet in it.
  bool more() {
    if (tree_.size() >= nodes_) return false;
    if (std::exchange(folded_, false) && last_.j + 1 < depth_)
      kids(last_.j + 1, tree_.ids.back(), uint8_t(tree_.size() - 1), last_.own, last_.line, last_.key);
    if (open_.empty()) return false;
    std::ranges::pop_heap(open_, behind);
    last_ = open_.back();
    open_.pop_back();
    tree_.add(scores_->id(last_.j, last_.c), last_.parent, last_.given);
    return folded_ = true;
  }

  uint32_t nodes_, depth_, width_;
  std::unique_ptr<Scores> scores_;
  std::span<const uint32_t> chosen_;
  bool takes_tree_ = false;
  TreeNodes line_, tree_;
  std::vector<std::array<double, kMostCandidates>> on_line_;   // the odds of each row behind the trunk
  std::vector<Open> open_;                                     // a heap, the likeliest first
  Open last_;                                                  // the node made last ...
  bool folded_ = false;                                        // ... whose children are not among the open ones yet
};

}  // namespace mqb::draft_tree
