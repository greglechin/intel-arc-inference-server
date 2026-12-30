// What a drafter keeps of its rings at a snapshot point (mqb/speculation/kinds/ring_aside.h) against a copy of the
// whole memory taken at the point, on the driver that is not there, whose copies are carried out:
//   - rows written behind points of several requests, at every place of the ring, over its end, in steps of any size up
//     to more than a window, with positions left out between them, more than a window's too: each point's save reads what stood there, in one run for each stretch, in the ring where
//     nothing came behind it
//   - more rows than a point has room for, another chat in the request's place, a save that has started: the point is
//     refused, or its room is free again, never read wrong
//   - no room at all where nothing can follow a point; the bytes are bytes_of()'s
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/ze_null.h"
#include "mqb/speculation/kinds/ring_aside.h"

namespace {
using namespace mqb::speculation;

constexpr RingShape kShape{.layers = 2, .window = 16, .row = 8, .newest = 12};
constexpr uint32_t kRequests = 3;

struct World {
  l0::Context& ctx;
  l0::Mem rings;   // host memory: [request][K, V, newest]
  RingAside aside;
  uint8_t next = 1;
  std::vector<uint32_t> at = std::vector<uint32_t>(kRequests, 0);
  std::map<std::pair<uint32_t, uint32_t>, std::vector<uint8_t>> whole;   // the memory as it stood, by request and point

  static constexpr size_t kOne = 2 * 2 * 16 * 8 + 12;
  World(l0::Context& c, Load::Aside a) : ctx(c), rings(c, l0::MemKind::Host, kRequests * kOne), aside(c, kShape, a) {
    std::memset(rings.ptr(), 0, rings.size());
    CHECK_EQ(aside.bytes(), RingAside::bytes_of(kShape, a));
  }
  uint8_t* of(uint32_t r) const { return rings.as<uint8_t>() + r * kOne; }
  RingAt ring(uint32_t r) const { return {of(r), of(r) + kShape.bytes(), of(r) + 2 * kShape.bytes()}; }

  // `n` rows behind the request's others and `out` positions no window needs, the last window of them written; a snapshot
  // point behind them.
  void write(uint32_t r, uint32_t n, bool snap, uint32_t out = 0) {
    at[r] += out;
    const uint32_t from = n > kShape.window ? n - kShape.window : 0, pos = at[r] + from, m = n - from;
    std::vector<Bytes> over;
    aside.writes(r, pos, m, over);
    l0::CmdList now = l0::CmdList::immediate(ctx);
    aside.before(r, pos, m, ring(r), now);
    for (uint32_t i = 0; i < m; ++i, ++next)
      for (uint32_t l = 0; l < kShape.layers; ++l)
        for (uint8_t v = 0; v < 2; ++v)
          std::memset(of(r) + (size_t(v) * kShape.layers + l) * kShape.window * kShape.row + (pos + i) % 16 * kShape.row,
                      uint8_t(next + 64 * l + 128 * v), kShape.row);
    std::memset(ring(r).newest, next, kShape.newest);
    at[r] += n;
    if (!snap) return;
    aside.point(r, at[r]);
    whole[{r, at[r]}] = {of(r), of(r) + kOne};
  }
  // The point's save reads the memory as it stood; `live`: whether all of it lies in the ring still.
  void saved(uint32_t r, uint32_t pos, bool live) {
    const RingAside::Saved s = aside.saving(r, pos, ring(r));
    std::vector<uint8_t> got(kOne, 0xEE);
    for (const bool v : {false, true}) {
      uint32_t done = 0;
      for (const RingAside::Run& x : v ? s.v : s.k) {
        CHECK_EQ(x.first, done);
        CHECK(x.rows != 0);
        CHECK(!live || x.live);
        uint8_t* const to = got.data() + v * kShape.bytes() + x.first * kShape.row;
        if (x.live) {
          std::memcpy(to, x.dev, x.rows * kShape.row);
        } else {   // rows kept aside lie on the card: a copy reads them
          l0::CmdList now = l0::CmdList::immediate(ctx);
          now.copy(to, x.dev, x.rows * kShape.row);
          now.host_synchronize();
        }
        done += x.rows;
      }
      CHECK_EQ(done, kShape.layers * kShape.window);
      if (live) CHECK_EQ((v ? s.v : s.k).size(), size_t(1));
    }
    CHECK_EQ(s.live, live);
    if (s.live) {
      std::memcpy(got.data() + 2 * kShape.bytes(), s.newest, kShape.newest);
    } else {
      l0::CmdList now = l0::CmdList::immediate(ctx);
      now.copy(got.data() + 2 * kShape.bytes(), s.newest, kShape.newest);
      now.host_synchronize();
    }
    CHECK(got == whole.at({r, pos}));
  }
  bool refused(uint32_t r, uint32_t pos) {
    try {
      (void)aside.saving(r, pos, ring(r));
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  }
};

void any(l0::Context& ctx) {
  std::mt19937 rng(7);
  const auto below = [&](uint32_t n) { return uint32_t(rng() % n); };
  for (const uint32_t room : {1u, 5u, 16u, UINT32_MAX}) {
    World w(ctx, {.points = 4, .rows = room});
    for (uint32_t call = 0; call < 400; ++call) {
      std::vector<std::pair<uint32_t, uint32_t>> points;   // of this call: at most as many as there are places
      uint32_t behind = 0;                                 // the rows behind the requests' first ones, at most the log's
      for (uint32_t part = 0; part < 6; ++part) {
        const uint32_t r = below(kRequests), n = 1 + below(part == 0 ? 40 : 6);
        const bool first = std::ranges::none_of(points, [&](const auto& p) { return p.first == r; });
        if (!first && behind + n > std::min(room, 4 * kShape.window)) continue;
        const bool snap = points.size() < 4 && below(2) == 0;
        w.write(r, n, snap, below(3) == 0 ? below(40) : 0);
        if (!first) behind += n;
        if (snap) points.push_back({r, w.at[r]});
      }
      for (const auto& [r, pos] : points)
        if (below(5) != 0) w.saved(r, pos, w.at[r] == pos);   // some are never saved
      w.aside.over();
    }
  }
}

void refused(l0::Context& ctx) {
  World w(ctx, {.points = 2, .rows = 5});
  w.write(0, 20, true);
  w.write(0, 3, false);
  w.saved(0, 20, false);
  w.write(0, 3, false);   // its save has started: nothing is kept for it any more
  CHECK(w.refused(0, 20));
  w.write(1, 9, true);
  w.write(1, 6, false);   // more than it has room for
  CHECK(w.refused(1, 9));
  w.write(2, 7, true);
  w.saved(2, 7, true);
  w.saved(2, 7, true);    // it stands until rows come behind it
  w.aside.forget(2);
  CHECK(w.refused(2, 7));
  for (const uint32_t r : {0u, 1u, 2u}) w.write(r, 4, true), w.write(r, 2, false);   // six rows behind three points, five in the log
  CHECK(w.refused(0, w.at[0] - 2));
  w.saved(1, w.at[1] - 2, false);
  w.saved(2, w.at[2] - 2, false);

  World none(ctx, {.points = 0, .rows = 0});
  CHECK_EQ(none.aside.bytes(), size_t(0));
  none.write(0, 30, true);
  none.saved(0, 30, true);
  none.write(0, 1, false);
  CHECK(none.refused(0, 30));
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::whole(true);
  l0::Context ctx(0);
  any(ctx);
  refused(ctx);
  std::printf("ring_aside_test OK\n");
  return 0;
}
