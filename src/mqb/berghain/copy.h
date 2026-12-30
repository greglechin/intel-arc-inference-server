#pragma once
// Prompt lookup as a source of drafts: where a request's text repeats something it has already said, the ids that
// followed there. It needs no draft pass. Its odds are the request's own rate of ids that followed a copy, to the
// power of the position; the rate is learned from every id the request writes, whether the copy was verified or not.
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "mqb/berghain/parts.h"
#include "mqb/berghain/prompt_lookup.h"

namespace mqb::berghain {

// Texts beyond the request's own: what followed there where one of them goes on as this text ends.
class Past {
 public:
  virtual ~Past() = default;
  // `text`: every id the request holds, its pending one last. Asked once a round where its own text says nothing; the
  // answer may be late or empty. Valid until the next call.
  virtual std::span<const uint32_t> after(std::span<const uint32_t> text) = 0;
};

class Copy {
 public:
  // The ids that must match before a copy starts: more until the request has copied once, because the fixed text
  // around a tool call repeats and then goes on differently; fewer while a copy runs.
  static constexpr uint32_t kFirstMatch = 12, kMatch = 8, kRunMatch = 3;
  explicit Copy(uint32_t requests) : of_(requests) {}

  // The place has a new request with this prompt; `past` (null: none) lives until the next one begins there.
  void begin(Request r, std::span<const uint32_t> prompt, Past* past = nullptr);
  // The request wrote these ids: its text grows, and the rate learns from what the last offer said of them.
  void wrote(Request r, std::span<const uint32_t> ids);
  // `id` stands in place of the last id of its text.
  void instead(Request r, uint32_t id);
  // At most `most` drafts behind the request's last id, with their odds; a source inside the last `window` positions
  // is left to the drafter, which reads those itself (0: no drafter does). Valid until the request's next call.
  draft_tree::DraftTree offer(Request r, uint32_t most, uint32_t window);

 private:
  static constexpr double kStart = 0.97, kWeight = 6, kFade = 0.9;   // the rate before the request has copied
  struct Text {
    PromptLookup text;
    std::vector<uint32_t> ids;
    std::vector<double> odds;
    double kept = kStart * kWeight, checked = kWeight;
    bool copied = false, running = false;
    Past* past = nullptr;
  };
  std::vector<std::unique_ptr<Text>> of_;   // by request; null: none begun there
};

}  // namespace mqb::berghain
