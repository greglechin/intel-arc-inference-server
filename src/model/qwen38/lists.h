#pragma once
// Qwen3.8-27B's decode lists as data: which lists a card records (the table, model::ListRow) and, beside each row, the
// form its launches take. Host arithmetic; a list exists where its kernels are built at the card's shapes.
//
// A request that steps alone has lists of its own, bound to its state; several requests' rows share lists that read a
// table of rows. A verified row leaves the delta-net state alone: its rows wait beside the state until the request's
// next list replays the kept ones (or the Settle list, before the state is read), so nothing is copied to keep them.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "model/qwen38/desc.h"
#include "model/model_family.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"

namespace model::q38 {

enum class Form : uint8_t {
  Own,        // a chain of one request's rows
  OwnTree,    // one request's draft tree in 16 rows
  Rows,       // chains of several requests
  RowsTree,   // draft trees and chains of any requests
  Settle,     // the kept delta-net rows into the request's state
  Moved,      // kept rows to where the next list reads them: the drafting head's hidden row, a tree's path
  Hidden,     // ... that hidden row alone, copied: where no row mover is built. Its key's variant: the row it lies in
  OwnPath,    // the path kept of an OwnTree
  Ring,       // the kept rows past the 16th of a long chain into the conv ring
  Best,       // each row's best ids of the step before it
};
struct ListForm {
  Form form = Form::Own;
  bool deep = false;       // Own: the attention that is faster over a long context
  bool coarse = false;     // Own: the head's 2-bit copy picks the candidates its int8 rows rank; no whole row of logits
};

struct ListsAsk {
  const ModelDesc* card = nullptr;   // this card's part of the model
  uint32_t cards = 1, requests = 1;
  Pages pages = Pages::InOrder;      // where its requests' K/V rows lie
  mqb::mnemosyne::KvCache kv = mqb::mnemosyne::KvCache::Bf16;
  bool step_head = false;            // the model's own drafting head
  bool taps = false;                 // a block drafter reads rows
  uint32_t draft_most = 0;           // the drafts a step verifies at most
  bool trees = false;                // ... which may branch
  bool one_form = false;             // every list rounds a row alike
  bool coarse = false;               // the head's 2-bit copy is held
  bool mover = true;                 // a row mover's kernel is built (mqb::blocks::RowMover)
  // Whether a binary is built, by its name; and whether the best ids of `rows` rows can be read (null: no).
  std::function<bool(const std::string&)> built{};
  std::function<bool(uint32_t rows)> best{};
};

struct Lists {
  std::vector<ListRow> rows;
  std::vector<ListForm> forms;       // [rows.size()]
  uint32_t scratch_rows = 0;         // the rows the decode scratch holds
  uint32_t step_rows = 1;            // the most rows of a step
  uint32_t moved = UINT32_MAX, hidden = UINT32_MAX, path = UINT32_MAX, ring = UINT32_MAX;   // the Keep lists' rows of the table
  const ListForm& form(const ListKey& key) const { return forms.at(key.list); }
  bool has(Form f) const;
  uint32_t shared_rows() const;      // the most rows of a list of several requests' chains; 0: there is none
};
Lists lists_of(const ListsAsk& ask);

// Whether a request's verified rows wait beside its state: wherever something drafts.
constexpr bool pending(bool step_head, bool taps) { return step_head || taps; }

}  // namespace model::q38
