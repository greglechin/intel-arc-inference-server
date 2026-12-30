#pragma once
// Inkling 2 Mini's decode lists as data: which lists a card records (the table, model::ListRow) and how each is recorded.
#include <cstdint>
#include <vector>

#include "model/model_family.h"

namespace model::inkling2 {

// The lists of a copy on `cards` cards: the table, and how each row of it is recorded.
struct Lists {
  struct Recipe {
    bool deep = false;
    uint32_t runs = 0;   // StepForm::runs
    bool tree = false;   // of a step of draft trees
  };
  std::vector<ListRow> rows;
  std::vector<Recipe> recipes;
  // `deep`: the build holds the deep steps' attention; `trees`: the lists that verify draft trees are among them.
  Lists(const CopyAsk& ask, uint32_t cards, bool deep, bool trees);
  uint32_t keep_of(uint32_t had, uint32_t kept) const;   // a request's own keep
  uint32_t keep_rows = UINT32_MAX, keep_tree = UINT32_MAX;   // a row step's, and a step's of draft trees
};
// ... for the kernels this build holds.
Lists lists_of(const CopyAsk& ask, uint32_t cards);

}  // namespace model::inkling2
