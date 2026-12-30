#include "mqb/engine/sides/batch_prompts.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "mqb/engine/copy.h"

namespace mqb::engine {

BatchPrompts::BatchPrompts(Copy& copy, std::vector<berghain::Timed> call_ms, Stored stored)
    : copy_(copy), stored_(std::move(stored)) {
  const prefill::Facts& f = copy_.prompt().facts();
  facts_.call_ms = std::move(call_ms);
  facts_.most_rows = f.most_rows;
  facts_.least_rows = f.least_rows;
  facts_.grid = f.grid;
  facts_.requests = f.requests;
  facts_.reads_on = f.reads_on;
}

std::span<const uint32_t> BatchPrompts::read(std::span<const berghain::PromptRun> runs,
                                             const std::function<bool()>& stop) {
  runs_.clear();
  // a call names the points before a run's end; the state at the end itself is the request's when the call returns
  const auto before = [&](const berghain::PromptRun& r) {
    const uint32_t end = copy_.conductor().pos(r.request) + uint32_t(r.ids.size());
    return r.snaps.first(size_t(std::ranges::lower_bound(r.snaps, end) - r.snaps.begin()));
  };
  for (const berghain::PromptRun& r : runs)
    runs_.push_back({.request = r.request, .ids = r.ids, .last = r.last, .snaps = before(r), .reach = r.reach,
                     .cut_from = r.cut_from, .cut_end = r.cut_end, .to_read = r.to_read, .ahead = r.ahead,
                     .sets = r.sets, .reads = r.reads ? *r.reads : prefill::Reads{}});
  try {
    prefill::Read read = copy_.read({.runs = runs_, .stored = stored_, .stop = stop});
    if (read.lost) throw std::runtime_error("a prompt call ended inside its walk");
    for (size_t k = 0; k < runs.size(); ++k)
      if (runs[k].into) *runs[k].into = std::move(read.reads.at(k));
    rows_ = std::move(read.rows);
  } catch (const prefill::Refused& e) {
    using By = berghain::Refused::By;
    throw berghain::Refused(e.by == prefill::Refused::By::Pages ? By::Pool : By::Request, e.request, e.what());
  }
  return rows_;
}

}  // namespace mqb::engine
