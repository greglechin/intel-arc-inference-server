#pragma once

// Two guards on one chat request's generated ids, host only (no engine, no tokenizer): a repetition-loop guard and a
// thinking budget. A model that reasons for 100k+ tokens of context can fall into a cycle of the same few sentences and
// write it until max_tokens; both guards end that early.
//
//   loop     the last P ids repeat the P ids before them, so that the cycle has occurred kLoopRepeats times in a row,
//            P in [kLoopMinPeriod, kLoopMaxPeriod]. Inside the reasoning the guard asks for the reasoning to be ended
//            (the server feeds the model's own close text and the model goes on to answer); in the answer it asks for
//            the request to stop. Never inside a tool call or a fenced code block: a call is never altered or cut.
//   budget   a cap on the ids of the reasoning; when it is spent the same close is asked for.
//
// Where the reasoning, a tool call and a fence start and end is read from the detokenised text with the markers of
// the model's format (guard_tags: the same tags the format's output parser reads), so no model is named here.
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "server/chat_format.h"

namespace server {

// A span of the output the guard keeps its hands off (a call) or counts (the reasoning), opened and closed by a marker.
struct GuardSection {
  enum Kind { Think, Call } kind;
  std::string open, close;
};

struct GuardTags {
  std::vector<GuardSection> sections;
  // The output opens inside the reasoning: the prompt ended in the model's think-open tag.
  bool starts_thinking = false;
  // The text that ends the reasoning when the server writes it for the model (tokenised with the model's own tokenizer).
  std::string close_text;
};

// The format's markers; `prompt` is the rendered prompt (its ending says whether the output opens in the reasoning,
// as make_output_parser reads it).
GuardTags guard_tags(const ChatFormat& format, const std::string& prompt);

// The shortest cycle worth a verdict (an id sequence this long repeated verbatim three times is not chance: a table
// row or a list marker is shorter) and the longest one looked for. Each pushed id updates one counter per period:
// kLoopMaxPeriod - kLoopMinPeriod + 1 = 241 compares of ids already in the cache, ~0.1 us against a decode step of
// milliseconds. A 256-id cycle three times is ~770 ids written before the guard speaks.
inline constexpr uint32_t kLoopMinPeriod = 16, kLoopMaxPeriod = 256, kLoopRepeats = 3;

struct GuardVerdict {
  enum Kind { None, EndThinking, StopLoop } kind = None;
  bool budget = false;      // EndThinking: the budget was spent (not a loop)
  uint32_t period = 0;      // a loop: the cycle's length in ids
  uint32_t repeats = 0;     // ... and how many times it has occurred in a row
  uint32_t at = 0;          // the ids of the output so far
};

class LoopGuard {
 public:
  // detect: look for loops; budget: the most ids of reasoning (< 0: no cap, 0: none at all).
  LoopGuard(GuardTags tags, bool detect, int64_t budget);

  // The output opens inside the reasoning and the budget is 0: the close is due before the first id.
  bool close_due_at_start() const { return state_ == State::Think && budget_ == 0 && ids_.empty(); }
  // One generated id and its text (possibly empty: a held-back byte), in order. The verdict says what the server
  // does next; after EndThinking it feeds the close ids through push_forced().
  GuardVerdict push(uint32_t id, std::string_view text);
  // An id the server wrote itself (the close): the markers it holds update the state, no verdict.
  void push_forced(uint32_t id, std::string_view text);
  // After the forced ids: the reasoning is over whatever the text said, and the cycle counters start again.
  void end_forced();
  // The server could not write the close (no room left): the guard stops speaking for this request.
  void give_up() {
    detect_ = false;
    budget_ = -1;
  }
  const GuardTags& tags() const { return tags_; }
  bool thinking() const { return state_ == State::Think; }
  uint32_t ids() const { return static_cast<uint32_t>(ids_.size()); }

 private:
  enum class State { Text, Think, Call, Fence };
  void scan(std::string_view text);
  void restart();                 // a section changed: counters and the floor start again from here
  uint32_t update_runs();         // the smallest period whose cycle has occurred kLoopRepeats times, 0: none

  GuardTags tags_;
  bool detect_;
  int64_t budget_;
  State state_ = State::Text;
  const GuardSection* section_ = nullptr;   // Think / Call: the open one
  std::vector<uint32_t> ids_;
  uint32_t think_ids_ = 0;
  uint32_t floor_ = 0;            // the cycle must lie in ids_[floor_, n): after the last section change
  std::array<uint32_t, kLoopMaxPeriod - kLoopMinPeriod + 1> run_{};   // run_[P - min]: trailing ids equal to the one P back
  std::string buf_;               // the text not yet past a marker
  size_t keep_ = 0;               // the longest marker less one byte
};

}  // namespace server
