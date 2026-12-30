#pragma once
// What a round drafts and verifies: one decision for all its requests, over the price book. ask() decides before the
// draft pass which source drafts how deep for whom, cut() after it which of the offered drafts are worth their rows
// and in which list. The model checks every draft, so a plan changes how fast ids come and never which.
//
// A plan is the one of the most worth: the ids it promises less what its ms would write at the server's own speed.
// Three rules hold beside it:
// - The floor: every request writes at least a share of what it would in plain rounds with the same requests beside it, as
//   an average over its last kWindow rounds; the share is the settings' (choices.plain_share). What it is ahead of that or
//   behind it is carried from round to round: a plan may spend what a request is ahead, and one that is behind gets no less
//   than a plain round would give it. The ids of a plan are counted as the request's drafts have been kept until now, not as
//   their odds promise them. A list's rows go to the likeliest drafts; only where the floor refuses that, to the requests
//   furthest below it first. Where no drafting plan holds the floor, the round is plain.
// - Never below plain rounds: a round drafts only while drafting rounds write as many ids a ms as plain ones do with
//   this number of requests. Below that the kRetry-th round drafts again, and after each one that is no better twice as
//   many rounds later, up to kWindow. A new request's text may be drafted well where the last one's was not: the next
//   round drafts again.
// - A test draft within kWindow rounds: a request without a verified draft for that long has its first one in the next
//   plan whatever its odds and the floor; those half as far along join where the list has free rows; one that is kept
//   is followed by another in the next round, if the floor allows.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "mqb/berghain/book.h"
#include "mqb/berghain/parts.h"

namespace mqb::berghain {

class Planner {
 public:
  static constexpr uint32_t kWindow = 64;
  static constexpr uint32_t kRetry = 4;
  // A plan's time is counted at this weight: a likely draft left out is still likely in the next round, while a row
  // that gets a request past an unlikely id saves it a round.
  static constexpr double kTimeWeight = 0.75;
  // `share`: of its plain speed, below which no request falls; 0: no floor.
  Planner(Book& book, double share)
      : book_(book), share_(share), of_(book.cards().requests), outcome_(3 * (book.cards().requests + 1)) {}

  // A step whose requests share no list: its lists' requests, each list once, before the first is planned; none: a
  // step of one list. Every request of such a step waits for all of it, so its floor counts the whole step's time
  // against the plain rounds of all its lists, and a list's drafts leave each request of another at most one id behind.
  void parts() { step_ = {}; }
  void part(std::span<const Request> requests, const Book::Shape& shape);

  // Once a round, before its ask: whether it drafts. In a step of several lists: once a list.
  enum class Mode : uint8_t { Plain, Draft, Retry };
  Mode begin(const Book::Shape& shape);

  // A request as the ask sees it. `copy`: the odds of the drafts its own text gives it (empty: none); it is then left
  // out of the pass.
  struct Asker {
    Request request = 0;
    uint32_t pos = 0, anchor = 0, room = 1;
    bool sampled = false;
    float temperature = 0.f;
    uint64_t seed = 0;
    std::span<const double> copy{};
  };
  struct Ask {
    int source = -1;   // < 0: no pass
    std::vector<DraftAsk> asks;
    std::vector<PassRows> passes;
    double ms = 0;     // their price
  };
  // For each source the cut on the odds it expects, with its passes' price: the best source against no pass. A request
  // is asked for the drafts that cut verifies, and for more where they cost nothing: a pass takes its list's whole time
  // whatever rows it uses, so the rows left in it go to the requests without a draft first and then to those with the
  // fewest, and never make a pass wider or one more. Of a source that drafts whole blocks a request is asked for its
  // most. Of one that takes a step a draft it is asked for one more than the cut verifies, but for no more than its place
  // in the cut's list has rows for: a further draft would need a wider list, which gives every request more rows, and
  // costs all of them a step.
  // The askers stand in the order of their requests' numbers.
  Ask ask(std::span<const Asker> askers, const Book::Shape& shape, Drafters& drafters);

  // A request's drafts as offered. Without drafts it verifies its pending id alone. A list of trees takes the first
  // nodes, any other list the first of the trunk. The candidates of a cut stand in the order of their requests'
  // numbers.
  struct Candidate {
    Request request = 0;
    uint32_t room = 1;
    draft_tree::DraftTree drafts{};
    draft_tree::Growing* grows = nullptr;   // its tree, made as far as the cut asks; `drafts` is then its trunk
  };
  struct Plan {
    int list = -1;
    bool trees = false;            // the list's
    std::vector<uint32_t> n;       // of each candidate's drafts how many, the first nodes or the trunk's first
    std::vector<double> each;      // the ids of each, by the odds of its drafts
    double ids = 0, ms = 0;        // promised, and taken with `spent` and the host's rest
    double worth = 0;
  };
  // `spent`: the price of the pass that has run.
  Plan cut(std::span<const Candidate> candidates, const Book::Shape& shape, double spent);

  // The plan runs: which requests have a draft verified.
  void planned(std::span<const Candidate> candidates, const Plan& plan);
  // What it wrote: `kept[i]` drafts of candidate i, in `ms` with the host's rest. `passed`: a draft pass ran for it.
  void wrote(std::span<const Candidate> candidates, const Plan& plan, std::span<const uint32_t> kept,
             const Book::Shape& shape, double ms, bool passed);

  // The place has a new request.
  void reset(Request r) {
    of_[r] = {};
    for (Outcome& o : outcome_) o.wait = kRetry, o.skipped = kRetry - 1;
  }

  // The ms of a plain round of the shape, the host's rest with it, as this server's plain rounds take it.
  double plain_ms(const Book::Shape& shape) const;
  // The drafting rounds since a draft of the request was verified.
  uint32_t waited(Request r) const { return of_[r].waited; }

 private:
  static constexpr uint32_t kEnough = 8;   // rounds before their speed counts
  static constexpr double kFade = 0.98;    // of a speed's sums, a round
  struct Standing {
    uint32_t waited = 0;
    double ahead = 0;       // of the floor, below 0: behind it; a fading sum over kWindow rounds
    double promised = 0, kept = 0;   // of its verified drafts: their odds, and those kept; the same
    bool drafts = false;    // a source drafts for it
    bool testing = false;   // its test draft is being verified
    bool follow = false;    // ... and was kept
  };
  struct Outcome {
    double ids = 0, ms = 0;               // drafting rounds, fading sums
    double plain_ms = 0, plain_price = 0; // plain rounds: taken, and by the book
    uint32_t rounds = 0, plain_rounds = 0;
    uint32_t wait = kRetry, skipped = 0;  // where drafts are worth less than plain rounds: a retry comes after so many
    double speed() const { return rounds < kEnough ? 0.0 : ids / ms; }   // ids a ms, 0: not known yet
  };
  // The price of the passes that drafts n[i] of each candidate need for list `list`; nullopt: no such draft.
  using Spent = std::function<std::optional<double>(int list, std::span<const uint32_t> n)>;
  // `sunk`: time that is spent whatever the plan; the floor does not count it.
  Plan best(std::span<const Candidate> candidates, const Book::Shape& shape, const Spent& spent, double sunk);
  // `drafts` false: each candidate's pending id alone.
  Plan fill(std::span<const Candidate> candidates, const Book::Shape& shape, const Spent& spent, double sunk,
            bool drafts, std::span<const uint32_t> tests, uint32_t due);
  double plain_price(const Book::Shape& shape) const;   // ... by the book
  void fill_up(std::vector<DraftAsk>& asks, std::span<const Asker> askers, uint32_t source, Drafters& drafters);
  // The drafts of a request that are kept, of those their odds promise; kTrust drafts kept as promised stand for the rounds
  // before its first.
  static constexpr double kTrust = 4;
  double rate(Request r) const { return (of_[r].kept + kTrust) / (of_[r].promised + kTrust); }
  // What a plan has to give a request beyond the floor's share of its time, in ids; below 0: what it may take.
  double owed(Request r) const { return std::min(-of_[r].ahead, 1.0 - share_); }
  bool due(Request r) const { return of_[r].waited + 1 >= kWindow; }
  static double worth(double ids, double ms, double speed) {   // without a speed of its own yet: the most ids a ms
    return speed > 0 ? ids - kTimeWeight * speed * ms : ids / ms;
  }

  Book& book_;
  // Of the candidates in hand: the odds of each trunk's drafts (a tree without branches: its own), and whether any
  // tree has branches, so that a list of trees can take what no other does.
  void trunks(std::span<const Candidate> candidates);
  std::vector<std::vector<double>> trunk_;
  std::vector<std::span<const double>> line_;
  bool branches_ = false;

  double share_;
  Mode mode_ = Mode::Draft;
  std::vector<Standing> of_;        // by request
  // By the number of requests; a lone one whose rows lie in order, and the lists of a parted step, apart.
  Outcome& outcome(const Book::Shape& s) {
    return outcome_[s.requests + (s.parted ? 2 : s.one_in_order ? 1 : 0) * (book_.cards().requests + 1)];
  }
  const Outcome& outcome(const Book::Shape& s) const { return const_cast<Planner*>(this)->outcome(s); }
  std::vector<Outcome> outcome_;
  struct Step {
    struct Of {
      Request request = 0;
      double ids = 1;               // written in the step, or by the plain round that may still come
      bool stepped = false;
    };
    std::vector<Of> of;
    double ms = 0, plain = 0, left = 0;   // of the lists that ran; all lists' plain rounds, and those still to come
    bool drafted = false;
  } step_;
};

}  // namespace mqb::berghain
