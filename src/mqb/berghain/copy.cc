#include "mqb/berghain/copy.h"

#include <algorithm>

namespace mqb::berghain {

void Copy::begin(Request r, std::span<const uint32_t> prompt, Past* past) {
  if (!of_[r]) of_[r] = std::make_unique<Text>();
  Text& t = *of_[r];
  PromptLookup text = std::move(t.text);   // a turn of the same chat keeps the index up to where they part
  const std::vector<uint32_t>& had = text.ids();
  const auto part = std::ranges::mismatch(had, prompt);
  text.truncate(size_t(part.in1 - had.begin()));
  t = Text();
  t.text = std::move(text);
  t.past = past;
  for (const uint32_t id : prompt.subspan(t.text.size())) t.text.append(id);
}

void Copy::wrote(Request r, std::span<const uint32_t> ids) {
  if (!of_[r]) return;
  Text& t = *of_[r];
  if (!t.ids.empty()) {
    const uint32_t most = uint32_t(std::min(t.ids.size(), ids.size()));
    const uint32_t kept = uint32_t(std::ranges::mismatch(t.ids, ids).in1 - t.ids.begin());
    t.kept = t.kept * kFade + kept;
    t.checked = t.checked * kFade + std::min(kept + 1, most);
    t.running = kept > 0;
    t.copied |= kept == most && most >= kRunMatch;
    t.ids.clear();
    t.odds.clear();
  }
  for (const uint32_t id : ids) t.text.append(id);
}

void Copy::instead(Request r, uint32_t id) {
  if (!of_[r]) return;
  PromptLookup& text = of_[r]->text;
  if (text.size() > 0) text.truncate(text.size() - 1);
  text.append(id);
}

draft_tree::DraftTree Copy::offer(Request r, uint32_t most, uint32_t window) {
  if (!of_[r]) return {};
  Text& t = *of_[r];
  const uint32_t size = uint32_t(t.text.size());
  t.ids.clear();
  t.odds.clear();
  if (window == 0 || size > window)
    t.ids = t.text.propose(most, t.running ? kRunMatch : t.copied ? kMatch : kFirstMatch, nullptr,
                           window != 0 ? size - window : PromptLookup::kNone);
  if (t.ids.empty() && t.past) {
    const std::span<const uint32_t> ids = t.past->after(t.text.ids());
    t.ids.assign(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), most));
  }
  double odds = 1;
  for (size_t j = 0; j < t.ids.size(); ++j) t.odds.push_back(odds *= t.kept / t.checked);
  return draft_tree::chain(t.ids, t.odds);
}

}  // namespace mqb::berghain
