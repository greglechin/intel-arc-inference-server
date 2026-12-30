#include "model/inkling2/taps.h"

namespace model::inkling2 {

const void* TapsOf::step_taps(const ListKey& list) const {
  const ListRole role = lists_[list.list].role;   // (a tree's kept rows are put in order by its Keep list)
  return role == ListRole::Step || role == ListRole::Tree ? s_.step_taps.at() : nullptr;
}

mqb::speculation::Embedding TapsOf::embedding() const {
  mqb::speculation::Embedding e;
  e.table = {.data = s_.weight(kRoot + "embed.weight"), .K = D::hidden, .N = D::vocab, .bits = 16};
  e.norm = s_.weight(kRoot + "embed_norm.weight");
  e.eps = s_.desc.eps;
  return e;
}

mqb::speculation::Head TapsOf::head() const {
  // Whole on every card; who ranks it with other cards takes its own rows of it (dspark.cc, kinds/dflash).
  const std::string name = kRoot + "unembed.weight";
  mqb::speculation::Head h;
  h.exact = {.data = s_.weight(name), .scales = s_.scales(name), .K = D::hidden, .N = D::head_rows, .bits = 8, .layout = 2};
  h.coarse = {.data = s_.candidate_head().coarse, .K = D::hidden, .N = D::head_rows, .bits = 2, .layout = 3};
  h.rows = D::head_rows;
  h.vocab = D::head_rows;
  h.vocab_used = D::vocab_used;
  return h;
}

}  // namespace model::inkling2
