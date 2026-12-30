#pragma once
// A request's drafter memory as it stood at a snapshot point, for every kind whose memory is a ring of K and V: the ring
// itself, and a log of the rows that were written over behind the point. A save of the point reads the ring where nothing
// came behind it and the log in the other rows' places. The copier has such a save end before a call of the request
// writes its ring again, so only the rows that follow the point in the same walk of chunks are logged, each once however
// many points of the request it follows. A call leaves out the rows no window needs: the rows behind a point may have
// gaps, and one further behind it than the window can be the first in its place.
//
// A point waits until its save has started (saving()) and the next rows of the request come. One whose rows the log no
// longer holds cannot be saved: asking for it throws. Nothing follows most points: they take no room.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation {

// The ring of K, and that of V, each [layers][window] rows of `row` bytes: position p in row p % window of a layer.
// `newest`: bytes beside them that every written row replaces whole.
struct RingShape {
  uint32_t layers = 0, window = 0;
  size_t row = 0, newest = 0;
  size_t bytes() const { return size_t(layers) * window * row; }   // of K, or V
};
struct RingAt {
  void *k = nullptr, *v = nullptr, *newest = nullptr;
};

class RingAside {
 public:
  RingAside(l0::Context& ctx, const RingShape& s, const Load::Aside& a)
      : s_(s), rows_(rows_of(s, a)), points_most_(a.points) {
    if (rows_ != 0) mem_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes_of(s, a));
  }
  static size_t bytes_of(const RingShape& s, const Load::Aside& a) {
    const uint32_t rows = rows_of(s, a);
    return rows == 0 ? 0 : rows * group(s) + a.points * s.newest;
  }
  size_t bytes() const { return mem_ ? mem_->size() : 0; }

  // Rows [pos, pos + n) of the request are about to be written. writes(): the memory before() copies into, appended to
  // `out`; before(): the rows they write over, from the request's ring at `ring`, recorded into `into`.
  void writes(Request r, uint32_t pos, uint32_t n, std::vector<Bytes>& out) {
    plan(r, pos, n);
    for (const Kept& k : planned_.rows) out.push_back({at(k.at), k.rows * group(s_)});
    for (const Point* p : planned_.newest) out.push_back({newest(*p), s_.newest});
  }
  void before(Request r, uint32_t pos, uint32_t n, const RingAt& ring, l0::CmdList& into) {
    plan(r, pos, n);
    for (const Point* p : planned_.newest) into.copy(newest(*p), ring.newest, s_.newest);
    for (const Kept& k : planned_.rows) {
      for (const bool v : {false, true})
        for (uint32_t l = 0; l < s_.layers; ++l)
          for (uint32_t i = 0; i < k.rows;) {
            const uint32_t slot = (k.pos + i) % s_.window, m = std::min(k.rows - i, s_.window - slot);
            into.copy(row(k, v, l, i), static_cast<uint8_t*>(v ? ring.v : ring.k) + (size_t(l) * s_.window + slot) * s_.row,
                      m * s_.row);
            i += m;
          }
      log_.push_back(k);
    }
    planned_ = {};
  }
  // The request's written rows end at snapshot point `pos`.
  void point(Request r, uint32_t pos) {
    std::erase_if(points_, [&](const Point& p) { return p.request == r && p.pos == pos; });
    points_.push_back({.request = r, .pos = pos, .since = turn_});
  }
  // No point that waits will be saved any more: the saves of a walk's, or a joined chunk's, have started.
  void over() { points_.clear(); }
  // The request's memory is another's.
  void forget(Request r) {
    std::erase_if(points_, [&](const Point& p) { return p.request == r; });
  }

  // The save of the request's point `pos` starts: it reads the runs of rows() and newest().
  struct Run {
    uint8_t* dev = nullptr;
    size_t offset = 0;                // of `dev` in its allocation where that is the log
    uint32_t first = 0, rows = 0;     // the rows it holds of [layers][window], one behind the other
    bool live = false;                // they lie in the ring, which the request's next call writes
  };
  struct Saved {
    std::vector<Run> k{}, v{};
    uint8_t* newest = nullptr;
    bool live = false;
  };
  Saved saving(Request r, uint32_t pos, const RingAt& ring) {
    const auto p = std::ranges::find_if(points_, [&](const Point& x) { return x.request == r && x.pos == pos; });
    struct Hole {
      uint32_t slot, rows, from;   // its first row in the logged ones
      const Kept* kept;
    };
    std::vector<Hole> holes;   // the slots written over behind the point, rising
    uint32_t held = 0;
    if (p != points_.end() && p->lost != 0)
      for (const Kept& k : log_)
        if (k.request == r && k.turn > p->since)
          for (uint32_t i = 0; i < k.rows; ++i) {
            const uint32_t slot = (k.pos + i) % s_.window;
            if (p->by[slot] != k.pos + i) continue;   // the point had lost that place before
            if (i > 0 && !holes.empty() && holes.back().kept == &k && holes.back().from + holes.back().rows == i &&
                holes.back().slot + holes.back().rows == slot)
              ++holes.back().rows;
            else
              holes.push_back({slot, 1, i, &k});
            ++held;
          }
    if (p == points_.end() || held != p->lost || (p->lost != 0 && s_.newest != 0 && p->place == kNone))
      throw std::logic_error("speculation: the memory of request " + std::to_string(r) + " at position " +
                             std::to_string(pos) + " is not there any more");
    std::ranges::sort(holes, {}, &Hole::slot);
    p->saved = true;
    Saved out;
    for (const bool v : {false, true}) {
      std::vector<Run>& runs = v ? out.v : out.k;
      uint32_t done = 0;   // the rows that have a run
      const auto live = [&](uint32_t to) {
        if (done < to) runs.push_back({static_cast<uint8_t*>(v ? ring.v : ring.k) + done * s_.row, 0, done, to - done, true});
        done = to;
      };
      for (uint32_t l = 0; l < s_.layers; ++l)
        for (const Hole& h : holes) {
          live(l * s_.window + h.slot);
          uint8_t* const from = row(*h.kept, v, l, h.from);
          runs.push_back({from, size_t(from - mem_->as<uint8_t>()), done, h.rows, false});
          done += h.rows;
        }
      live(s_.layers * s_.window);
    }
    out.live = p->lost == 0;
    out.newest = out.live ? static_cast<uint8_t*>(ring.newest) : newest(*p);
    return out;
  }

 private:
  static constexpr uint32_t kNone = UINT32_MAX;
  struct Point {
    Request request = 0;
    uint32_t pos = 0, lost = 0;   // the rows of its ring that were written over behind it
    std::vector<uint32_t> by{};   // [window] once one was: the position that was first in each one's place; kNone
    uint64_t since = 0;           // the log's turn when it was taken
    uint32_t place = kNone;       // of its newest bytes
    bool saved = false;
  };
  struct Kept {   // what the ring held in the places of positions [pos, pos + rows) before they were written
    Request request = 0;
    uint32_t pos = 0, rows = 0, at = 0;   // `at`: its first row in the log
    uint64_t turn = 0;
  };
  static size_t group(const RingShape& s) { return 2 * size_t(s.layers) * s.row; }   // a position's rows, K and V
  static uint32_t rows_of(const RingShape& s, const Load::Aside& a) {
    return uint32_t(std::min<uint64_t>(a.rows, uint64_t(a.points) * s.window));
  }
  uint8_t* at(uint32_t row) const { return mem_->as<uint8_t>() + row * group(s_); }
  uint8_t* row(const Kept& k, bool v, uint32_t layer, uint32_t i) const {
    return at(k.at) + ((size_t(v) * s_.layers + layer) * k.rows + i) * s_.row;
  }
  uint8_t* newest(const Point& p) const { return at(rows_) + p.place * s_.newest; }

  // What before() keeps for these rows, settled once for writes() and before(): the places in the log, which goes round
  // and gives up its oldest rows.
  void plan(Request r, uint32_t pos, uint32_t n) {
    if (planned_.request == r && planned_.pos == pos && planned_.n == n && n != 0) return;
    planned_ = {.request = r, .pos = pos, .n = n, .rows = {}, .newest = {}};
    if (n == 0) return;
    std::erase_if(points_, [&](const Point& p) { return p.request == r && (p.saved || p.pos > pos); });
    std::vector<bool> had(n, false);   // the rows in whose place some point still had its own
    for (Point& p : points_) {
      if (p.request != r) continue;
      if (p.lost == 0 && s_.newest != 0 && rows_ != 0) {
        for (Point& q : points_)
          if (q.place == newest_turn_) q.place = kNone;
        p.place = std::exchange(newest_turn_, (newest_turn_ + 1) % points_most_);
        planned_.newest.push_back(&p);
      }
      if (p.by.empty()) p.by.assign(s_.window, kNone);
      for (uint32_t i = 0; i < n; ++i)
        if (uint32_t& by = p.by[(pos + i) % s_.window]; by == kNone) by = pos + i, ++p.lost, had[i] = true;
    }
    ++turn_;
    if (std::cmp_greater(std::ranges::count(had, true), rows_)) return;   // more than the log holds
    for (uint32_t i = 0; i < n;) {
      if (!had[i]) {
        ++i;
        continue;
      }
      uint32_t m = 1;
      while (i + m < n && had[i + m] && m < rows_ - next_) ++m;
      std::erase_if(log_, [&](const Kept& k) { return k.at < next_ + m && next_ < k.at + k.rows; });
      planned_.rows.push_back({.request = r, .pos = pos + i, .rows = m, .at = next_, .turn = turn_});
      next_ = (next_ + m) % rows_;
      i += m;
    }
  }
  struct Planned {
    Request request = 0;
    uint32_t pos = 0, n = 0;
    std::vector<Kept> rows{};
    std::vector<const Point*> newest{};
  };

  const RingShape s_;
  const uint32_t rows_, points_most_;   // the log's rows; the points that wait at once
  std::unique_ptr<l0::Mem> mem_;        // [the log's rows][K, V][layers], a stretch at a time, then the newest bytes
  std::vector<Point> points_;           // in the order they were taken
  std::vector<Kept> log_;
  Planned planned_;
  uint32_t next_ = 0, newest_turn_ = 0;
  uint64_t turn_ = 1;
};

}  // namespace mqb::speculation
