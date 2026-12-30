#include "mqb/engine/sides/prices.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mqb::engine {
namespace {
using berghain::Timed;
static_assert(uint32_t(model::DrafterKind::DFlash2) == speculation::kDFlash2 &&
              uint32_t(model::DrafterKind::DSpine) == speculation::kDSpine &&
              uint32_t(model::DrafterKind::DSpark) == speculation::kDSpark &&
              uint32_t(model::DrafterKind::Mtp) == speculation::kMtp);

// An entry's times: one a depth, or one for all of them.
struct Entry {
  uint32_t rows = 0;
  const model::Times* ms = nullptr;
  double at(size_t depth) const { return (*ms)[ms->size() == 1 ? 0 : depth]; }
};

// The time at `rows` of the entries around it (rising by rows), one a depth into `out`.
void between(std::vector<Entry>& entries, uint32_t rows, bool hold, uint32_t requests, double more,
             const model::Prices& prices, std::vector<Timed>& out) {
  std::ranges::stable_sort(entries, {}, &Entry::rows);
  const auto hi = std::ranges::lower_bound(entries, rows, {}, &Entry::rows);
  const bool past = hi == entries.end();
  if (entries.empty() || (past && !hold) || (hi == entries.begin() && hi->rows != rows)) return;
  const Entry& b = past ? entries.back() : *hi;
  const Entry& a = past || b.rows == rows ? b : *(hi - 1);
  const double share = a.rows == b.rows ? 0.0 : double(rows - a.rows) / double(b.rows - a.rows);
  const size_t depths = std::max<size_t>(a.ms->size(), b.ms->size());
  for (size_t d = 0; d < depths; ++d)
    out.push_back({rows, requests, depths == 1 ? 0 : prices.depths[d], std::lerp(a.at(d), b.at(d), share) + more});
}

template <class List, class F>
std::vector<uint32_t> groups(const List& list, F&& takes) {
  std::vector<uint32_t> n;
  for (const auto& e : list)
    if (takes(e)) n.push_back(e.requests);
  std::ranges::sort(n);
  n.erase(std::ranges::unique(n).begin(), n.end());
  return n;
}
}  // namespace

std::vector<Timed> step_ms(const model::Prices& prices, uint32_t rows, bool trees, model::KvForm kv) {
  std::vector<Timed> out;
  for (const uint32_t n : groups(prices.steps, [](const model::StepPrice&) { return true; })) {
    std::vector<Entry> of;
    for (const model::StepPrice& s : prices.steps)
      if (s.requests == n) of.push_back({s.rows, kv == model::KvForm::Int8 && s.kv8.size() != 0 ? &s.kv8 : &s.ms});
    between(of, rows, false, n, trees ? prices.trees : 0.0, prices, out);
  }
  return out;
}

std::vector<Timed> pass_ms(const model::Prices& prices, uint32_t kind, const speculation::PassTable& table) {
  const auto mine = [&](const model::PassPrice& p) { return uint32_t(p.kind) == kind; };
  std::vector<uint32_t> rows;
  for (const speculation::PassList& l : table.lists) rows.push_back(l.rows);
  std::ranges::sort(rows);
  rows.erase(std::ranges::unique(rows).begin(), rows.end());
  std::vector<Timed> out;
  for (const uint32_t n : groups(prices.passes, mine)) {
    std::vector<Entry> of;
    for (const model::PassPrice& p : prices.passes)
      if (mine(p) && p.requests == n) of.push_back({p.rows, &p.ms});
    for (const uint32_t r : rows) between(of, r, true, n, 0.0, prices, out);
  }
  return out;
}

std::vector<Timed> call_ms(const model::Prices& prices, model::PromptPass pass) {
  std::vector<Timed> out;
  for (const model::CallPrice& c : pass == model::PromptPass::L0Int8 ? prices.calls_l0_int8 : prices.calls_l0)
    out.push_back({c.rows, 1, c.depth, c.ms});
  return out;
}

}  // namespace mqb::engine
