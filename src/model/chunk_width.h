#pragma once
// The width of a prompt chunk that a start plans its scratch for, from the settings' `width` and `wider` (model::Cut) and
// what the start holds at each. No model has a rule of its own.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "model/settings.h"

namespace model {

// What a start holds with the prompt scratch of one width, where a wider scratch takes memory from weights that need not
// lie on the cards. A model whose weights all stay there holds the same at every width.
struct AtWidth {
  bool fits = true;     // the pass is built that wide, every card runs with it, and the host holds what leaves the cards
  bool whole = true;    // every weight lies on the cards
  double step_ms = 0;   // a decode step, projected
  size_t held = 0;      // the bytes of weights the cards keep in a second form between prompts
};

// The widest of `wider` that costs no more than its entry says, or `first`, the settings' `width`. `len`: the positions in the
// pages of the start. `at(rows)`: what the start holds at a width; `room(rows, mb)`: whether every card holds the plan of
// that width with `mb` MB free beside it.
inline uint32_t planned_width(uint32_t first, const common::jsonc::List<CutWidth, 4>& wider, uint32_t len,
                              const std::function<AtWidth(uint32_t rows)>& at,
                              const std::function<bool(uint32_t rows, uint32_t mb)>& room) {
  std::vector<std::pair<uint32_t, AtWidth>> known;
  const auto held = [&](uint32_t rows) {
    for (const auto& [r, w] : known)
      if (r == rows) return w;
    return known.emplace_back(rows, at(rows)).second;
  };
  const std::function<bool(const CutWidth&)> taken = [&](const CutWidth& w) {
    if (w.most_len != 0 && len > w.most_len) return false;
    if (w.next)
      for (size_t i = 0; i < wider.size(); ++i)
        if (wider[i].rows == w.over && !taken(wider[i])) return false;
    const AtWidth wide = held(w.rows);
    if (!wide.fits || (w.whole && !wide.whole)) return false;
    if (w.over != 0) {
      const AtWidth narrow = held(w.over);
      if ((narrow.whole && !wide.whole && !w.leaves) || (w.held && wide.held < narrow.held) ||
          (w.step_pct && wide.step_ms > narrow.step_ms * (1.0 + *w.step_pct / 100)))
        return false;
    }
    return room(w.rows, w.room_mb);   // last: it plans the drafter too
  };
  for (size_t i = wider.size(); i-- > 0;)
    if (taken(wider[i])) return wider[i].rows;
  return first;
}

}  // namespace model
