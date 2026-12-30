#pragma once
// The launches of Inkling 2 Mini's decode lists on one card: a step's rows through the 48 visits and the head, the
// rows a step keeps into the visits' histories, and the rows' best ids for a sampler.
//
// 48 visits over 24 layers (a visit names its layer and its pass of the core). 40 attend over a window of 1,023 keys
// in a request's ring, 8 over every position in the pool's pages. Every visit runs four convolutions over the last
// three rows (k, v, the attention's output, the experts' output), whose three-row histories are the request's state:
// a step writes its raw rows beside them and a keep takes the kept ones over.
#include <cstdint>
#include <span>

#include "model/inkling2/share.h"
#include "model/model_family.h"

namespace model::inkling2 {

// One recording of a step.
struct StepForm {
  uint32_t rows = 1;
  // The rows are several requests' (the table of rows says whose); up to `runs` of them. 0: one request's own rows.
  uint32_t runs = 0;
  bool tree = false;         // ... and the rows of each are a draft tree's (Words::tree); a request may take two runs
  bool candidates = false;   // the greedy head: the 2-bit copy's best ids ranked by the int8 head; no logits rows
  bool deep = false;         // the full visits' attention in key spans, for steps far into a chat
  // A request's own rows read by the full visits as a table's rows, so that they are the bits a row step gives them.
  const mqb::blocks::BatchRow* own_rows = nullptr;
};

class Decode {
 public:
  Decode(Share& share, std::span<const CardSeat::Landing> landings)
      : s_(share), landings_(landings.begin(), landings.end()) {}

  // The step's rows of `view`'s request; of several requests, `view` is request 0's with the row step's words.
  void step(const Into& into, const StepForm& form, const View& view);
  // `kept` of the `had` rows of a request's own step into its histories.
  void keep(const Into& into, const View& view, uint32_t had, uint32_t kept);
  // Every run's kept rows of a row step, by the keep's words.
  void keep_rows(const Into& into, bool tree);   // `tree`: of a step of draft trees
  // The best ids of rows [0, rows) of the last step's logits, with their logits: at best(rows) once it has ended.
  void best(const Into& into, uint32_t rows);
  struct Best {
    uint32_t* ids;   // [rows][kBest], then the logits the same way
    size_t bytes;
  };
  Best best_words(uint32_t rows) const;

  // The landing the crossings of a list of `rows` rows go through: the narrowest that holds them.
  const CardSeat::Landing* landing(uint32_t rows) const;

 private:
  struct Step;   // one recording's constants
  void visit(const Step& t, const Inkling2Visit& v, uint32_t index, void* current, void* next, uint32_t& finished);
  void mix_norm(const Step& t, const void* last, const void* query, uint32_t queries, uint32_t finished, const void* q,
                const void* k, const void* v);
  void control(const Step& t, const void* last, const void* query, const void* messages, const std::string& layer,
               std::span<const char* const> names, std::array<const void*, 3> norms, bool shared_mix, uint32_t finished);
  void attention(const Step& t, const Inkling2Visit& v, uint32_t index, const std::string& prefix, const void* ak,
                 const void* av);
  void experts(const Step& t, const Inkling2Visit& v, uint32_t index, const std::string& layer, void* next);
  // Every card's part of a sublayer's rows added in rank order into `sum`, then the output convolution over the sums
  // into `out`: one launch where the build holds that kernel for the rows, else two; the same bits.
  void sum_conv(const Step& t, const void* part, void* sum, const void* history, const void* taps, const void* residual,
                void* out, void* tap);

  Share& s_;
  std::vector<CardSeat::Landing> landings_;
};

}  // namespace model::inkling2
