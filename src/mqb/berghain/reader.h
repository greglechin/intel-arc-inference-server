#pragma once
// Whose prompt a call reads and how many rows of it. The scheduler gives the prompts in the order of their turn, the
// oldest first, the overdue next.
// - Nothing writes: the prompts share the call and end together.
// - Answers write: a call takes the rows that fit kCallMs, and one round of the answers goes between two calls; the
//   oldest prompt has every second call. A call is longer where it would read less than kLeastRate of what a whole
//   call reads a ms: a prompt cut so ends much later, and the answers wait for more calls. A prompt's end that would
//   be such a call goes with the rows before it.
// - A burst (prompts that waited together when the first of them was granted) is read in turn in whole calls: its
//   answers start one after the other and get one round between two calls. An answer that is not of the burst is owed
//   the short calls.
// A prompt is cut at fixed points of its own (Reading::points), however many rows a call takes: a run holds whole cuts
// or lies inside one.
#include <cstdint>
#include <span>
#include <vector>

#include "mqb/berghain/book.h"
#include "mqb/berghain/parts.h"

namespace mqb::berghain {

class Sampler;
class Text;

// An answer that writes. `burst`: the burst its prompt was read in (0: none). `text`: asked before a step's rows are
// kept (null: every id stands). `fed`: ids that stand behind its pending id whatever the model writes there (a
// prompt's last ids, a text that goes on after a pause, ids the server writes): they are rows like drafts and none of
// them is compared; behind the last of them it writes on.
struct Writing {
  Request request = 0;
  Sampler* sampler = nullptr;   // null: greedy
  float temperature = 0.f;      // what a drafter samples at (0: it drafts the likeliest ids)
  uint64_t seed = 0;
  uint32_t burst = 0;
  Text* text = nullptr;
  std::span<const uint32_t> fed{};
};
// A prompt that waits for its rows: the ids left of it and its burst. `points`: its cuts behind the position `from`
// at which its reading started, rising, up to its end; its state is kept at each of them. `head`: where the whole row
// of its first id goes, with the prompt's end (empty: nobody keeps it). `text` is given that id at once, before the
// answers' round.
struct Reading {
  Request request = 0;
  std::span<const uint32_t> ids{};
  uint32_t from = 0;
  std::span<const uint32_t> points{};
  Sampler* sampler = nullptr;   // of its first id; null: greedy
  uint32_t burst = 0;
  std::span<float> head{};
  Text* text = nullptr;
  bool alone = false;   // it shares no call: one it shared failed and took every request's state
  // A prompt that is answered by rows of itself (PromptRun): it is read in one call and writes nothing.
  std::span<const int32_t> sets{};
  const prefill::Reads* reads = nullptr;
  prefill::RunRead* into = nullptr;
};

class Reader {
 public:
  static constexpr double kCallMs = 200;   // a prompt call beside answers
  static constexpr double kLeastRate = 0.6;
  explicit Reader(const Book& book) : book_(book), facts_(book.prompts()) {}

  struct Call {
    std::vector<PromptRun> runs;
    std::vector<uint32_t> prompt;   // of each run: its place among the prompts given
    uint32_t rows = 0, deepest = 0;
    bool owed = false;              // an answer that is owed short calls waits for it
  };
  // The next call. `pos[i]`: where prompt i stands.
  Call plan(std::span<const Reading> prompts, std::span<const uint32_t> pos, std::span<const Writing> writing);

 private:
  // Of prompt `p` from `pos` on at most `most` rows, cut where they may end; 0 rows: too few are left for a cut worth
  // a call. `needed`: the call's first prompt, which reads least_rows whatever `most` says.
  void add(Call& call, const Reading& p, uint32_t index, uint32_t pos, uint32_t most, bool needed) const;
  const Book& book_;
  const PromptFacts& facts_;
  bool oldest_last_ = false;   // the last call beside answers was the oldest prompt's
};

}  // namespace mqb::berghain
