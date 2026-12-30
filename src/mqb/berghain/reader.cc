#include "mqb/berghain/reader.h"

#include <algorithm>

namespace mqb::berghain {

void Reader::add(Call& call, const Reading& p, uint32_t index, uint32_t pos, uint32_t most, bool needed) const {
  const uint32_t grid = std::max(1u, facts_.grid), end = pos + uint32_t(p.ids.size());
  const uint32_t least = std::max(1u, facts_.least_rows);
  if (needed) most = std::max(most, least);
  if (p.ids.empty() || most == 0) return;
  if (p.reads) {   // whole or not at all
    if (p.ids.size() > most && !needed) return;
    call.runs.push_back({.request = p.request, .ids = p.ids, .last = true, .reach = end, .to_read = end - p.from,
                         .sets = p.sets, .reads = p.reads, .into = p.into});
    call.prompt.push_back(index);
    call.rows += uint32_t(p.ids.size());
    call.deepest = std::max(call.deepest, end);
    return;
  }
  // the points around `pos`, and the last one the rows reach
  const auto after = std::ranges::upper_bound(p.points, pos);
  const uint32_t cut_from = after == p.points.begin() ? p.from : *(after - 1);
  const uint32_t cut_end = after == p.points.end() ? end : std::min(*after, end);
  const bool at_cut = pos == cut_from;
  uint32_t to = 0;
  if (cut_end - pos <= most) {   // whole cuts from a cut on, else the rest of this one
    if (!at_cut) to = cut_end;
    else to = end - pos <= most ? end : *(std::ranges::upper_bound(p.points, pos + most) - 1);
  } else {
    to = (pos + most) / grid * grid;
    // a rest of the cut too short for a call of its own takes some of these rows
    if (cut_end - to < least && to >= pos + 2 * least)
      to = (cut_end - least) / grid * grid;
    if (to < pos + least) {
      if (!needed) return;
      to = std::min((pos + least + grid - 1) / grid * grid, cut_end);
    }
  }
  const bool part = !at_cut || to < cut_end;
  const uint32_t rows = to - pos;
  const auto snaps = std::ranges::upper_bound(p.points, to);
  call.runs.push_back({.request = p.request,
                       .ids = p.ids.first(rows),
                       .last = to == end,
                       .snaps = {after, snaps},
                       .reach = end,
                       .to_read = end - p.from,
                       .cut_from = part ? cut_from : 0,
                       .cut_end = part ? cut_end : 0,
                       .ahead = p.ids.subspan(rows, std::min<size_t>(p.ids.size() - rows, facts_.most_rows))});
  call.prompt.push_back(index);
  call.rows += rows;
  call.deepest = std::max(call.deepest, to);
}

Reader::Call Reader::plan(std::span<const Reading> prompts, std::span<const uint32_t> pos,
                          std::span<const Writing> writing) {
  Call call;
  if (prompts.empty()) return call;
  const uint32_t count = std::min(uint32_t(prompts.size()), facts_.requests);
  if (writing.empty() && prompts[0].burst == 0) {
    std::vector<uint32_t> by{0};
    for (uint32_t i = 1; i < prompts.size() && by.size() < count && !prompts[0].alone; ++i)
      if (!prompts[i].alone) by.push_back(i);
    if (facts_.reads_on) {
      for (const uint32_t i : by) add(call, prompts[i], i, pos[i], UINT32_MAX, true);
      return call;
    }
    // shares of the call: a prompt that ends inside its own leaves the rest to the others
    by.resize(std::min<size_t>(by.size(), std::max(1u, facts_.most_rows / std::max(1u, facts_.least_rows))));
    std::ranges::stable_sort(by, {}, [&](uint32_t i) { return prompts[i].ids.size(); });
    for (uint32_t k = 0; k < by.size(); ++k) {
      const uint32_t left = facts_.most_rows - std::min(call.rows, facts_.most_rows);
      add(call, prompts[by[k]], by[k], pos[by[k]], left / uint32_t(by.size() - k), k == 0);
    }
    return call;
  }
  // in turn, the call filled from the next prompt where one ends
  const auto owed = [&](const Reading& p) {
    return std::ranges::any_of(writing, [&](const Writing& w) { return p.burst == 0 || w.burst != p.burst; });
  };
  uint32_t first = 0;
  call.owed = owed(prompts[0]);
  if (call.owed) {
    first = oldest_last_ && prompts.size() > 1 ? 1 : 0;
    oldest_last_ = first == 0;
  }
  uint32_t most = facts_.most_rows;
  if (call.owed) {
    const uint32_t worth = book_.prompt_rows_at(kLeastRate, pos[first]), left = uint32_t(prompts[first].ids.size());
    most = std::max(book_.prompt_rows(kCallMs, pos[first]), worth);
    if (left > most && left - most < worth) most = std::min(left, facts_.most_rows);
  } else if (writing.empty() && facts_.reads_on && !prompts[first].reads) most = UINT32_MAX;
  add(call, prompts[first], first, pos[first], most, true);
  if (prompts[first].alone) return call;
  for (uint32_t i = 0; i < prompts.size() && call.runs.size() < count && call.rows < most; ++i) {
    if (!call.runs.back().last || most == UINT32_MAX) break;
    if (i == first || prompts[i].alone || (!call.owed && owed(prompts[i]))) continue;
    if (call.owed && pos[i] > pos[first] + call.rows) continue;   // deeper than the call's rows were priced
    add(call, prompts[i], i, pos[i], most - call.rows, false);
  }
  return call;
}

}  // namespace mqb::berghain
