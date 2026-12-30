#pragma once
// Where a round's wall time goes (B70_STEP_LOG): one clock that always runs on exactly one part, so the parts add up to
// the round whatever happens in between.
//
// The round (mqb/berghain/round.cc) names its parts; the l0 waits say when the host waits for a card in one of them, and
// the layers below count what they did. All of it goes through `round_parts`, a pointer of the calling thread: null (the
// default) is one test and no clock read.
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>

namespace common {

enum class RoundPart : uint8_t {
  Rest,     // everything else of the step
  Prompt,   // the prompt call beside the round
  Open,     // the draft that waits behind the last step is let go, or given up and made again
  Offer,    // the draft pass is waited for, and what it drafted is read into trees
  Cut,      // which drafts are verified, and their rows
  Ask,      // what the next draft pass drafts; the draft pass itself where none waited behind the last step
  Step,     // the verify: its tables and submission, the wait, its ids
  Accept,   // the drafts kept or rejected, and what the texts take of them
  Keep,     // what each request keeps
  Learn,    // the odds, the times and the ledger
};
inline constexpr size_t kRoundParts = size_t(RoundPart::Learn) + 1;

enum class RoundCount : uint8_t {
  Passes,   // draft passes that ran
  Again,    // of them those made anew because the draft that waited could not be used
  Nodes,    // nodes of draft trees that were scored
  Lists,    // lists recorded
};
inline constexpr size_t kRoundCounts = size_t(RoundCount::Lists) + 1;

class RoundParts {
 public:
  using Clock = std::chrono::steady_clock;

  void begin() {
    host_ = {}, wait_ = {}, count_ = {};
    beside_ = 0;
    part_ = RoundPart::Rest;
    waits_ = false;
    at_ = Clock::now();
  }
  void enter(RoundPart p) {
    turn();
    part_ = p;
    waits_ = false;
  }
  RoundPart part() const { return part_; }
  void count(RoundCount c, uint32_t n) { count_[size_t(c)] += n; }

  // The l0 side: the host waits for a card from here on, has done the work it had put off until then, waits no more.
  void waiting() {
    turn();
    waits_ = true;
  }
  void beside_done() { beside_ += turn(); }
  void waited() {
    turn();
    waits_ = false;
  }

  // The parts up to now, each as its host time, + its wait where it has one.
  std::string line() {
    turn();
    constexpr std::array<const char*, kRoundParts> kNames{"rest", "prompt", "open", "offer", "cut",
                                                          "ask",  "step",   "accept", "keep", "learn"};
    std::string s;
    double host = 0;
    for (size_t p = 0; p < kRoundParts; ++p) {
      host += host_[p];
      if (host_[p] < 0.005 && wait_[p] < 0.005) continue;
      s += std::format(" {} {:.2f}", kNames[p], host_[p]);
      if (wait_[p] >= 0.005) s += std::format("+{:.2f}", wait_[p]);
    }
    return std::format("host {:.2f} ms, beside a wait {:.2f} |{} | {} draft passes ({} made again), {} nodes, {} lists recorded",
                       host, beside_, s, of(RoundCount::Passes), of(RoundCount::Again), of(RoundCount::Nodes),
                       of(RoundCount::Lists));
  }

 private:
  uint32_t of(RoundCount c) const { return count_[size_t(c)]; }
  double turn() {   // what has passed goes to the part under way
    const Clock::time_point now = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - at_).count();
    (waits_ ? wait_ : host_)[size_t(part_)] += ms;
    at_ = now;
    return ms;
  }

  std::array<double, kRoundParts> host_{}, wait_{};
  std::array<uint32_t, kRoundCounts> count_{};
  double beside_ = 0;
  Clock::time_point at_{};
  RoundPart part_ = RoundPart::Rest;
  bool waits_ = false;
};

// The round the calling thread is timed in (null: none).
inline constinit thread_local RoundParts* round_parts = nullptr;

// The calling thread timed in `r` for a scope (null: in none).
class RoundTimed {
 public:
  explicit RoundTimed(RoundParts* r) : was_(round_parts) { round_parts = r; }
  ~RoundTimed() { round_parts = was_; }
  RoundTimed(const RoundTimed&) = delete("restores the thread's round at its scope's end");
  RoundTimed& operator=(const RoundTimed&) = delete("restores the thread's round at its scope's end");

 private:
  RoundParts* was_;
};

inline void round_part(RoundPart p) {
  if (round_parts) round_parts->enter(p);
}
inline void round_count(RoundCount c, uint32_t n = 1) {
  if (round_parts) round_parts->count(c, n);
}

}  // namespace common
