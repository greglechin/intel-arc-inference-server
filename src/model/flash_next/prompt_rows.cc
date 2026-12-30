#include "model/flash_next/prompt_rows.h"

#include <algorithm>
#include <utility>

namespace model::flash_next {

PromptRows::PromptRows(std::vector<l0::Context*> cards, const Qwen4ExpDesc& d, uint32_t lanes, uint32_t rows,
                       uint32_t parts)
    : cards_(std::move(cards)), desc_(d), names_(std::make_shared<qwen4::Q4PleIds>(d)), rows_(rows),
      parts_(parts), slots_(2 * size_t(lanes)) {}

void PromptRows::begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs, std::span<qwen4::Q4PleStage* const> stages) {
  drop();
  if (!landed_) {
    for (auto& s : slots_)
      s = std::make_unique<l0::Mem>(*cards_[0], l0::MemKind::Host, size_t(rows_) * qwen4::Q4PleStage::row_bytes(desc_));
    landed_ = std::make_unique<l0::SyncEventPool>(*cards_[0], std::vector<const l0::Context*>(cards_.begin(), cards_.end()),
                                                  uint32_t(slots_.size()) * parts_);
  }
  plan_ = &plan;
  runs_ = runs;
  stages_.assign(stages.begin(), stages.end());
  base_.assign(runs.size(), 0);
  for (const mqb::prefill::Part& p : plan.parts)
    if (p.first) base_[p.run] = p.pos;
  reads_.emplace();
  numbers_.clear();
  checked_ = 0;
}

std::shared_ptr<void> PromptRows::expect(qwen4::Q4PleReader& reader, std::span<const uint32_t> prompt, uint32_t from,
                                         uint32_t rows, uint32_t share) const {
  const size_t most = reader.cache_rows() / (size_t(2) * qwen4::Q4PleIds::kHeads * share);
  rows = uint32_t(std::min({size_t(rows), most, prompt.size() - std::min<size_t>(from, prompt.size())}));
  if (rows == 0) return {};
  const uint32_t base = from - std::min(from, qwen4::Q4PleStage::kReach);
  return reader.expect([names = names_, ids = std::vector<uint32_t>(prompt.begin() + base, prompt.begin() + from + rows),
                        base, from, rows] {
    return names->of_range(from, rows, [&](uint32_t q) { return ids[q - base]; });
  });
}

void PromptRows::chunk(uint32_t chunk, uint32_t upto, uint32_t ended) {
  this->ended(ended);
  for (uint32_t c = uint32_t(numbers_.size()); c <= std::min(upto, uint32_t(plan_->chunks.size()) - 1); ++c) {
    const std::span<const mqb::prefill::Part> parts = plan_->chunks[c].parts;
    std::vector<size_t>& n = numbers_.emplace_back();
    for (uint32_t i = 0; i < parts.size(); ++i) {
      const mqb::prefill::Part& p = parts[i];
      n.push_back(reads_->start(*stages_[p.request], base_[p.run], runs_[p.run].ids.data(), p.pos, p.rows,
                                slots_[slot(c)]->as<uint8_t>() + size_t(p.row0) * qwen4::Q4PleStage::row_bytes(desc_),
                                *landed_, slot(c) * parts_ + i));
    }
  }
  for (const size_t n : numbers_[chunk]) reads_->hand(n);
}

qwen4::Q4PleRows PromptRows::at(uint32_t chunk, uint32_t part) const {
  const mqb::prefill::Part& p = plan_->chunks[chunk].parts[part];
  return {slots_[slot(chunk)]->as<uint8_t>() + size_t(p.row0) * qwen4::Q4PleStage::row_bytes(desc_),
          landed_->handle(slot(chunk) * parts_ + part)};
}

void PromptRows::ahead() {
  for (size_t k = 0; k < runs_.size(); ++k)
    if (const mqb::prefill::Run& r = runs_[k]; !r.ahead.empty()) {
      // the ids of both calls in a row: the first rows of the next one are named by the last ids of this
      std::vector<uint32_t> ids(r.ids.begin(), r.ids.end());
      ids.insert(ids.end(), r.ahead.begin(), r.ahead.end());
      stages_[r.request]->warm(base_[k], ids.data(), base_[k] + uint32_t(r.ids.size()), uint32_t(r.ahead.size()));
    }
}

void PromptRows::ended(uint32_t ended) {
  for (; checked_ < std::min<size_t>(ended, numbers_.size()); ++checked_)
    for (const size_t n : numbers_[checked_]) reads_->wait(n);
}

void PromptRows::end(std::span<const uint32_t> rows) {
  for (size_t k = 0; k < runs_.size(); ++k)
    if (rows[k]) stages_[runs_[k].request]->note(base_[k], runs_[k].ids.data(), rows[k]);
  drop();
}

void PromptRows::drop() noexcept {
  reads_.reset();   // waits for what was started
  plan_ = nullptr;
  runs_ = {};
}

}  // namespace model::flash_next
