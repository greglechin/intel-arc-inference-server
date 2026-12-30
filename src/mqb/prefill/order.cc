#include "mqb/prefill/order.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "mqb/experts/settings.h"

namespace mqb::prefill {

namespace {

// What a card does in a microsecond: multiply-adds of a bf16 product, bytes of its memory, bytes to another card while
// that one sends too. From the launches of prompts of 4,096 and 32,768 ids on two B70s, PCIe 3.0 x16. A faster link leaves
// more room beside the same units.
constexpr double kMacs = 60e6, kBytes = 500e3, kLink = 8.6e3;

// A unit, and how far every chunk behind has to have left its state before it: past the layer whose buffer it reads.
struct Step : Unit {
  uint32_t behind = 0;
};
using Chunks = std::vector<std::vector<Step>>;
Chunks steps_of(const std::vector<std::vector<Unit>>& chunks, uint32_t lanes) {
  Chunks out;
  for (const std::vector<Unit>& units : chunks) {
    std::vector<uint32_t> through{0};   // by layer read ahead: what the chunk has left behind it
    std::vector<Step>& steps = out.emplace_back();
    for (const Unit& u : units) {
      Step s{u};
      // chunks that take turns in one lane each have the buffers for themselves
      if (lanes > 1 && u.ahead > experts::kAheadBuffers) s.behind = through.at(u.ahead - experts::kAheadBuffers);
      if (u.ahead > 0) through.resize(std::max(through.size(), size_t(u.ahead) + 1)), through[u.ahead] = u.leaves;
      steps.push_back(s);
    }
  }
  return out;
}

// The walk of the chunks in flight as far as it is recorded.
struct Walk {
  struct Lane {
    uint32_t chunk = 0, unit = 0, left = 0, keeps = 0, turns = 0;   // turns: still to pass before its first unit
    double ready = 0;                                               // the rows its next unit waits for are there
  };
  std::span<const std::vector<Step>> chunks;
  uint32_t lanes = 1;
  bool estimate = false;        // the chunks that have not begun are left out
  bool apart = false;           // a unit stands behind one more of the chunk before than its state asks for
  std::vector<Lane> open{};     // the chunks that have begun or may begin, in their order
  uint32_t next = 0;            // the chunk behind them
  size_t turn = 0;              // whose turn it is of `open`; past the last: the first's
  double now = 0, link = 0, idle = 0;
  std::vector<uint32_t> steps{};

  bool ended(const Lane& l) const { return l.unit == chunks[l.chunk].size(); }
  // The chunk behind has its lane, which chunk `next - lanes` had, and the one before it has begun.
  bool may_open() const {
    return next < chunks.size() && (open.empty() || (open.front().chunk + lanes > next && open.back().unit > 0));
  }
  void begin(uint32_t turns) { open.push_back({.chunk = next++, .turns = turns, .ready = now}); }

  // A chunk's next units up to the one that keeps nothing, together: once the first is recorded the others can follow.
  struct Run {
    uint32_t reads = 0, behind = 0, writes = 0, keeps = 0;
  };
  Run run_of(const Lane& l) const {
    Run r;
    for (size_t u = l.unit; u < chunks[l.chunk].size(); ++u) {
      const Step& unit = chunks[l.chunk][u];
      r.reads = std::max(r.reads, unit.reads), r.behind = std::max(r.behind, unit.behind);
      r.writes |= unit.writes, r.keeps |= unit.keeps;
      if (unit.keeps == 0) break;
    }
    return r;
  }
  bool may_record(size_t at) const {
    const Run r = run_of(open[at]);
    if (at > 0 && open[at - 1].left < r.reads) return false;
    // but for a unit inside a cut, or behind one
    if (apart && at > 0 && r.reads > 0 && r.keeps == 0 && open[at].keeps == 0 && open[at - 1].keeps == 0 &&
        open[at - 1].left == r.reads)
      return false;
    if (r.behind > 0 && !estimate && next < chunks.size()) return false;
    for (size_t i = at + 1; i < open.size(); ++i)
      if (open[i].left < r.behind) return false;
    for (size_t i = 0; i < open.size(); ++i) {
      if (i == at || open[i].keeps == 0) continue;
      if (open[i].keeps & r.writes) return false;
      // nor does it begin to keep what that chunk writes before it lets go: each could wait for the next
      if (open[at].keeps == 0 && (run_of(open[i]).writes & r.keeps)) return false;
    }
    return true;
  }
  void record(size_t at) {
    Lane& l = open[at];
    const Unit& u = chunks[l.chunk][l.unit++];
    idle += std::max(0.0, l.ready - now);
    now = std::max(now, l.ready) + work_us(u);
    if (u.sends) link = std::max(link, now) + copy_us(u);
    l.ready = u.sends ? link : now;
    l.left = u.leaves, l.keeps = u.keeps;
    steps.push_back(l.chunk);
  }
  // One turn that is not passed over.
  void take() {
    for (size_t passed = 0; passed < open.size(); ++passed) {
      const size_t at = turn < open.size() ? turn : 0;
      turn = at + 1;
      Lane& l = open[at];
      if (!may_record(at)) continue;
      if (l.unit == 0 && l.turns > 0 && open.size() > 1) {
        --l.turns;
        return;
      }
      record(at);
      if (ended(l)) {   // the chunk behind it reads whatever it wants
        open.erase(open.begin() + std::ptrdiff_t(at));
        turn = at;
      }
      return;
    }
    throw std::logic_error("prompt order: the units of the chunks in flight wait for each other");
  }
  // To the end. `turns(w)`: how many turns later than it could the next chunk begins.
  template <class Turns>
  void run(Turns&& turns) {
    while (next < chunks.size() || !open.empty()) {
      if (may_open()) begin(open.empty() ? 0 : turns(*this));
      else take();
    }
  }
};

bool reads_none(const std::vector<Step>& units) { return units.front().reads == 0; }

Walk plain(std::span<const std::vector<Step>> chunks, uint32_t lanes) {
  Walk w{.chunks = chunks, .lanes = lanes, .apart = reads_none(chunks.front())};
  w.run([](const Walk& now) { return reads_none(now.chunks[now.next]) ? 1u : 0u; });
  return w;
}

Walk searched(std::span<const std::vector<Step>> chunks, uint32_t lanes) {
  Walk w{.chunks = chunks, .lanes = lanes};
  w.run([](const Walk& now) {
    uint32_t best = 0;
    double least = 0;
    for (uint32_t turns = 0; turns < kMostTurns; ++turns) {
      Walk with = now;
      with.estimate = true;
      with.begin(turns);
      while (!with.open.empty()) with.take();
      if (turns == 0 || with.now < least) best = turns, least = with.now;
    }
    return best;
  });
  return w;
}

}  // namespace

double work_us(const Unit& u) { return double(u.macs) / kMacs + double(u.bytes) / kBytes + double(u.holds) / kLink; }
double copy_us(const Unit& u) { return double(u.sends) / kLink; }

std::vector<Unit> units_alike(uint32_t n, const Unit& one) {
  std::vector<Unit> units(n, one);
  for (uint32_t u = 0; u < n; ++u) units[u].reads = units[u].leaves = u + 1;
  return units;
}

Order order(std::span<const std::vector<std::vector<Unit>>, kCuts> forms, uint32_t lanes) {
  lanes = std::max(lanes, 1u);
  if (forms[0].empty()) return {};
  for (const std::vector<std::vector<Unit>>& chunks : forms) {
    if (chunks.size() != forms[0].size()) throw std::logic_error("prompt order: a walk whose forms differ in their chunks");
    for (const std::vector<Unit>& units : chunks) {
      if (units.empty() || units.back().keeps != 0)
        throw std::logic_error("prompt order: a chunk without a unit, or whose last one keeps scratch");
      if (lanes > 1 && chunks.size() > lanes && std::ranges::any_of(units, [](const Unit& u) { return u.ahead != 0; }))
        throw std::logic_error("prompt order: experts read ahead in a walk of more chunks than lanes");
    }
  }
  Cuts cuts = Cuts::None;
  const std::array<Chunks, kCuts> steps{steps_of(forms[0], lanes), steps_of(forms[1], lanes), steps_of(forms[2], lanes)};
  Walk best = plain(steps[0], lanes);
  if (forms[1] != forms[0])
    if (Walk w = plain(steps[1], lanes); w.now < best.now) best = std::move(w), cuts = Cuts::Crossings;
  if (forms[2] != forms[1])
    if (Walk w = searched(steps[2], lanes); w.now < (1 - kSure) * best.now) best = std::move(w), cuts = Cuts::All;
  return {cuts, std::move(best.steps), best.now, best.idle};
}

}  // namespace mqb::prefill
