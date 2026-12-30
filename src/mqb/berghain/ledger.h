#pragma once
// What each request has waited for: the counts behind the bounds that no request may pass, in one place.
#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>

#include "mqb/berghain/parts.h"

namespace mqb::berghain {

struct Ledger {
  struct Of {
    uint32_t undrafted = 0;         // rounds that drafted since a draft of it was verified
    uint32_t rows = 0, others = 0;  // prompt rows read while it was the oldest prompt beside answers: its own, others'
    double last_ms = -1;            // when it last wrote (below 0: not yet)
    double pause_ms = 0;            // the longest time between two of its ids
    double owed_ms = 0;             // ... beside prompt calls that owed it the pause
    uint64_t ids = 0;               // written
    uint32_t skipped = 0;           // rounds it ran in and wrote nothing
  };
  std::vector<Of> of;
  explicit Ledger(uint32_t requests) : of(requests) {}

  void reset(Request r) { of[r] = {}; }
  void wrote(Request r, uint32_t ids, double now, bool owed) {
    Of& o = of[r];
    if (o.last_ms >= 0) {
      o.pause_ms = std::max(o.pause_ms, now - o.last_ms);
      if (owed) o.owed_ms = std::max(o.owed_ms, now - o.last_ms);
    }
    o.last_ms = now;
    o.ids += ids;
  }

  // The bound a request has passed, by name; empty: none.
  // - "rounds": every round writes at least one id of every answer
  // - "drafts": a draft of it is verified within `window` rounds that draft
  // - "prompt rows": beside answers the oldest prompt gets one row in two, but for the call that runs
  // - "pause": beside a prompt call that owes it the pause, two of its ids lie at most `pause_ms` apart
  std::string_view broken(Request r, uint32_t window, uint32_t call_rows, double pause_ms) const {
    const Of& o = of[r];
    if (o.skipped > 0) return "rounds";
    if (o.undrafted > window) return "drafts";
    if (o.others > o.rows + call_rows) return "prompt rows";
    if (o.owed_ms > pause_ms) return "pause";
    return {};
  }
};

}  // namespace mqb::berghain
