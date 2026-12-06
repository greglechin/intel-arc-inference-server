#include "server/loop_guard.h"

#include <algorithm>

namespace server {
namespace {

bool ends_with(const std::string& s, const std::string& tail) {
  return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

constexpr const char* kFence = "```";

}  // namespace

GuardTags guard_tags(const ChatFormat& format, const std::string& prompt) {
  GuardTags t;
  switch (format.kind) {
    case ChatFormat::Kind::Inkling:
      // A reply is a list of blocks the model opens itself; the reasoning and a call each run to <|end_message|>.
      t.sections = {{GuardSection::Think, "<|content_thinking|>", "<|end_message|>"},
                    {GuardSection::Call, "<|content_invoke_tool_json|>", "<|end_message|>"}};
      t.close_text = "<|end_message|>";
      return t;
    case ChatFormat::Kind::Qwen4:
      t.starts_thinking = ends_with(prompt, "<think>");
      break;
    case ChatFormat::Kind::Qwen:
      t.starts_thinking = ends_with(prompt, "<think>\n");
      break;
    case ChatFormat::Kind::Kolibri:   // the model opens its own <think>
      break;
  }
  t.sections = {{GuardSection::Think, "<think>", "</think>"}, {GuardSection::Call, "<tool_call>", "</tool_call>"}};
  // What the chat templates write between the reasoning and the answer.
  t.close_text = "\n</think>\n\n";
  return t;
}

LoopGuard::LoopGuard(GuardTags tags, bool detect, int64_t budget)
    : tags_(std::move(tags)), detect_(detect), budget_(budget) {
  keep_ = std::string_view(kFence).size() - 1;
  for (const GuardSection& s : tags_.sections) keep_ = std::max({keep_, s.open.size() - 1, s.close.size() - 1});
  if (tags_.starts_thinking) {
    for (const GuardSection& s : tags_.sections)
      if (s.kind == GuardSection::Think) {
        state_ = State::Think;
        section_ = &s;
        break;
      }
  }
}

void LoopGuard::restart() {
  floor_ = static_cast<uint32_t>(ids_.size());
  run_.fill(0);
}

// The markers in the text, in order. Text looks for a section's open tag and a fence, Think and Call for their own close,
// a fence for its end; a marker may arrive over several ids, so the text after the last one is kept as far as one may
// still be coming.
void LoopGuard::scan(std::string_view text) {
  buf_.append(text);
  for (;;) {
    size_t at = std::string::npos, len = 0;
    const GuardSection* opens = nullptr;
    bool fence = false;
    const auto find = [&](const std::string& marker, const GuardSection* s, bool is_fence) {
      const size_t p = buf_.find(marker);
      if (p != std::string::npos && p < at) {
        at = p;
        len = marker.size();
        opens = s;
        fence = is_fence;
      }
    };
    switch (state_) {
      case State::Text:
        for (const GuardSection& s : tags_.sections) find(s.open, &s, false);
        find(kFence, nullptr, true);
        break;
      case State::Think:
      case State::Call:
        find(section_->close, nullptr, false);
        break;
      case State::Fence:
        find(kFence, nullptr, true);
        break;
    }
    if (at == std::string::npos) break;
    buf_.erase(0, at + len);
    if (state_ == State::Text) {
      if (fence) {
        state_ = State::Fence;
      } else {
        section_ = opens;
        state_ = opens->kind == GuardSection::Think ? State::Think : State::Call;
      }
    } else {
      state_ = State::Text;
      section_ = nullptr;
    }
    restart();
  }
  if (buf_.size() > keep_) buf_.erase(0, buf_.size() - keep_);
}

uint32_t LoopGuard::update_runs() {
  const uint32_t n = static_cast<uint32_t>(ids_.size()), i = n - 1, id = ids_[i];
  uint32_t found = 0;
  for (uint32_t p = kLoopMinPeriod; p <= kLoopMaxPeriod; ++p) {
    uint32_t& run = run_[p - kLoopMinPeriod];
    run = i >= floor_ + p && ids_[i - p] == id ? run + 1 : 0;
    if (found == 0 && run >= (kLoopRepeats - 1) * p) found = p;
  }
  return found;
}

GuardVerdict LoopGuard::push(uint32_t id, std::string_view text) {
  ids_.push_back(id);
  if (state_ == State::Think) ++think_ids_;
  scan(text);
  // A section the scan closed or opened has just moved the floor (and cleared the counters) to this id.
  const uint32_t period = detect_ ? update_runs() : 0;
  GuardVerdict v;
  v.at = static_cast<uint32_t>(ids_.size());
  if (state_ == State::Think) {
    if (budget_ >= 0 && static_cast<int64_t>(think_ids_) >= budget_) {
      v.kind = GuardVerdict::EndThinking;
      v.budget = true;
      return v;
    }
    if (period != 0) {
      v.kind = GuardVerdict::EndThinking;
      v.period = period;
      v.repeats = run_[period - kLoopMinPeriod] / period + 1;
      return v;
    }
  } else if (state_ == State::Text && period != 0) {
    v.kind = GuardVerdict::StopLoop;
    v.period = period;
    v.repeats = run_[period - kLoopMinPeriod] / period + 1;
  }
  return v;
}

void LoopGuard::push_forced(uint32_t id, std::string_view text) {
  ids_.push_back(id);
  scan(text);
}

void LoopGuard::end_forced() {
  if (state_ == State::Think) {
    state_ = State::Text;
    section_ = nullptr;
  }
  restart();
}

}  // namespace server
