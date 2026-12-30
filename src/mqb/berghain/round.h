#pragma once
// A round of one copy of the model: one turn of its cards for every request on it. One call of the prompts that wait,
// one draft pass, one verify list over all answers, what each keeps. One request is a round like any other; the lists
// that only one request can use are further lists of the price book.
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/berghain/book.h"
#include "mqb/berghain/copy.h"
#include "mqb/berghain/ledger.h"
#include "mqb/berghain/parts.h"
#include "mqb/berghain/planner.h"
#include "mqb/berghain/reader.h"

namespace mqb::berghain {

// How a request that samples picks an id from a row of logits. It is asked row after row in the order of its text, and
// each answer is the next id of that text.
class Sampler {
 public:
  virtual ~Sampler() = default;
  // From a row's best candidates; nullopt where they do not decide it: then the whole row is asked for.
  virtual std::optional<uint32_t> draw(const Row& best) = 0;
  virtual uint32_t draw_whole(std::span<const float> logits) = 0;
};

// What a request's text says of the ids a step wrote for it, asked between the verify and what the request keeps.
class Text {
 public:
  virtual ~Text() = default;
  // How many of `ids` it takes, at least one: it ends at the last of them, or goes on there otherwise than the model
  // did. That id is then the request's pending one and nothing behind it is kept. `drafted`: the drafts of it the step
  // verified; all of `ids` but the last were among them.
  virtual uint32_t takes(std::span<const uint32_t> ids, uint32_t drafted) = 0;
};

class Round {
 public:
  struct Rules {
    bool copies = true;   // drafts from a request's own text
    double plain_share;   // of its plain speed, below which no request falls (Planner); who makes the rounds names it
  };
  Round(Cards& cards, Drafters& drafters, Prompts& prompts, Clock& clock, Rules rules);

  // A request takes its place, before its first step: its whole prompt, the part a prefix cache gave back too, and
  // the texts beyond it that drafts may be copied from (null: none; it outlives the request).
  void begin(Request r, std::span<const uint32_t> prompt, Past* past = nullptr);
  // Between two steps: `id` is the request's pending id, in place of what it had or because its state ends before it.
  // Its text ends with `id` then: behind what it had, or `instead` of its last id.
  void pend(Request r, uint32_t id, bool instead = false);

  // What a request has from a step. An answer: the ids it wrote, its kept drafts and its next pending id, and how many
  // of Writing::fed it took; while some of them are left it writes none. A prompt: the rows read of it, and where they
  // ended it, its first id. `lost`: a failed call took its state; nothing of it is retried here.
  struct Outcome {
    Request request = 0;
    std::vector<uint32_t> ids;
    uint32_t read = 0, fed = 0;
    double read_ms = 0;   // ... the time of the call it had them from
    bool lost = false;
    // A prompt that no call can read, its state not lost: why, and by whose fault. It writes nothing.
    struct Refusal {
      Refused::By by = Refused::By::Cards;
      std::string why;
    };
    std::optional<Refusal> refused{};
    // The drafts verified for it: whose they were (a drafter's name; empty: its own text's), how many went in, how deep
    // they lay, whether as a tree, and how many it kept. Given ids (Writing::fed) are none.
    struct Drafts {
      std::string_view source{};
      uint32_t verified = 0, depth = 0, kept = 0;
      bool tree = false;
    } drafts{};
  };
  // One round: the answers, then the prompts in the order of their turn; the outcomes in that order, valid until the
  // next call. `stop`: asked during a prompt call that no answer waits for, true ends it early. With nothing to do the
  // step gives up what waits on the cards: it is called once when the last request has left.
  std::span<const Outcome> step(std::span<const Writing> writing, std::span<const Reading> reading,
                                const std::function<bool()>& stop = {});
  // What the last step's failed call said; empty: none failed.
  std::string_view failure() const { return failure_; }

  const Ledger& ledger() const { return ledger_; }
  const Book& book() const { return book_; }
  const Planner& planner() const { return planner_; }

 private:
  // on_: the answers of the step that still run, by their place in `writing`, in the order of their requests' numbers:
  // all of them, or those of `among`.
  void alive(std::span<const Writing> writing);
  void alive(std::span<const Writing> writing, std::span<const uint32_t> among);
  Book::Shape shape(std::span<const Writing> writing) const;
  // The answers of on_ by the lists that verify them: one where a list takes a row of each, else as few as the lists
  // allow, down to each its own. on_ is a part afterwards; parted_ says whether there are several.
  using Part = std::vector<uint32_t>;
  std::vector<Part> parts(std::span<const Writing> writing);
  bool rides(std::span<const Writing> writing) const;   // whether a list takes a row of each of on_
  // Runs a call. False: it failed and took the state of requests of this step, which are marked lost.
  template <class F>
  bool call(F&& f);
  bool take_held(std::span<const Writing> writing, Planner::Mode mode);
  // The prompt call beside the answers, or several where one of its prompts is refused: the others are read without it.
  void read(std::span<const Writing> writing, std::span<const Reading> reading, const std::function<bool()>& stop,
            bool& owed);
  // One verify, of on_. False: a failed draft left answers that share no list, and none of them was verified.
  bool decode(std::span<const Writing> writing, Planner::Mode mode, bool held, bool owed);
  void start_answers(std::span<const Writing> writing, bool drafts);
  // The answers as the planner's ask sees them; `gone`: once each has used up the rows of its run.
  std::span<const Planner::Asker> askers(std::span<const Writing> writing, bool gone);
  uint32_t draw(Sampler* sampler, uint32_t row, uint32_t best);

  Cards& cards_;
  Drafters& drafters_;
  Prompts& prompts_;
  Clock& clock_;
  Rules rules_;
  Book book_;
  Planner planner_;
  Reader reader_;
  Copy copy_;
  Ledger ledger_;
  Planner::Ask held_;       // the draft that waits behind the last verify (source < 0: none)
  uint32_t window_ = 0;     // the positions a drafter reads itself
  uint32_t copy_rows_ = 0;  // the most drafts a list takes
  std::vector<Outcome> out_;
  // What a decoding round works on; members so that no round allocates it anew.
  struct Answer {
    draft_tree::DraftTree copy, offer;   // the drafts its own text gives, and those the plan chose from
    draft_tree::Growing* grows = nullptr;   // the offer's tree: the offer is its trunk until the plan is made
    bool copied = false;             // ... which are the copy's, or the ids given with it (Writing::fed)
    std::vector<uint8_t> nodes;      // of the offer, those verified: node nodes[j] in row j + 1 of its run
    std::vector<uint32_t> ids;       // its run
    std::vector<uint8_t> parent, path;   // ... with a parent a row in a list of trees; the rows that stand
    uint32_t row0 = 0;               // the run's first row in the list
  };
  std::vector<uint32_t> on_;
  bool parted_ = false;              // the step verifies in several lists
  std::vector<Answer> answers_;      // by place in on_, as what follows
  std::vector<uint8_t> trunk_;
  std::vector<Planner::Asker> askers_;
  std::vector<Planner::Candidate> candidates_;
  std::vector<uint32_t> kept_;
  std::vector<double> sure_;         // the odds of given ids
  std::vector<Run> runs_;
  std::vector<Keep> keeps_;
  std::vector<Request> sampled_;
  std::vector<uint32_t> wrote_;      // by row of the list
  std::string failure_;
  std::vector<float> logits_;
};

}  // namespace mqb::berghain
