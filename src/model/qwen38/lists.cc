#include "model/qwen38/lists.h"

#include <algorithm>
#include <array>
#include <ranges>

#include "model/deals.h"
#include "model/qwen38/tp_names.h"
#include "model/qwen38/verify_attn.h"

namespace model::q38 {

using model::q38::DecodeScratchDims;
using mqb::mnemosyne::KvCache;

namespace {
constexpr uint32_t kM = DecodeScratchDims::kM;
constexpr uint32_t kWide = DecodeScratchDims::kWideM, kWideRows = DecodeScratchDims::kWideRowsM;
}  // namespace

bool Lists::has(Form f) const { return std::ranges::contains(forms, f, &ListForm::form); }

uint32_t Lists::shared_rows() const {
  uint32_t most = 0;
  for (size_t i = 0; i < rows.size(); ++i)
    if (forms[i].form == Form::Rows) most = std::max(most, rows[i].rows);
  return most;
}

Lists lists_of(const ListsAsk& a) {
  const ModelDesc& d = *a.card;
  const uint32_t S = a.requests;
  // the long chains, a tree of 16 rows and the attention for a long context are built for K/V rows that lie side by side
  const bool in_order = a.pages == Pages::InOrder, pend = pending(a.step_head, a.taps), kv8 = a.kv == KvCache::Int8;
  const bool most16 = a.draft_most >= kWide - 1;
  // between cards the lists of up to 8 rows and the wider ones round alike only in the one form
  const auto exact = [&](uint32_t rows) { return a.cards == 1 || a.one_form || rows <= kM; };
  Lists t;
  const auto add = [&](const ListRow& row, const ListForm& form) {
    t.rows.push_back(row);
    t.forms.push_back(form);
    if (row.role == ListRole::Step || row.role == ListRole::Tree) t.step_rows = std::max(t.step_rows, row.rows);
    return uint32_t(t.rows.size() - 1);
  };
  const auto own = [&](uint32_t rows) {
    return ListRow{.role = ListRole::Step, .rows = rows, .kept = rows == 1,
                   // its whole share of rows, padded where the step brings fewer
                   .deal = rows > 1 ? one_place(rows) : std::span<const uint8_t>(),
                   .exact = exact(rows), .grouped = rows > 1 || !pend, .paged = !in_order};
  };

  // --- one request ---
  const uint32_t chain = a.step_head ? std::min<uint32_t>(a.draft_most + 1, model::q38::MtpDims::kVerifyRows)
                         : a.taps    ? std::min(a.draft_most + 1, kM)
                                     : 1;
  for (uint32_t M = 1; M <= chain; ++M) {
    ListRow row = own(M);
    // that attention on several cards changes with the depth
    const uint32_t keys = in_order && !a.one_form && !one_form_attn(M, kv8, d.fa_q_heads, d.fa_kv_heads)
                              ? verify_attn_deep_from(M, kv8, d.fa_q_heads, d.fa_kv_heads)
                              : kDpasNever;
    if (keys != kDpasNever) row.upto = keys - 1;
    add(row, {.form = Form::Own});
    if (a.coarse && M > 1) {
      ListRow ids = row;
      ids.logits = false;
      add(ids, {.form = Form::Own, .coarse = true});
    }
    if (keys == kDpasNever) continue;
    row.from = keys - 1, row.upto = 0, row.exact = false;
    add(row, {.form = Form::Own, .deep = true});
  }
  if (in_order && !kv8 && most16) {
    if (a.step_head && a.cards == 1) {   // long chains out of the prompt's own text
      for (const uint32_t M : {16u, 32u, 64u}) {
        if (a.draft_most + 1 < M) break;
        ListRow row = own(M);
        row.at_start = false;
        if (M == 64) row.upto = kDeep64MaxKeys;
        add(row, {.form = Form::Own});
      }
    }
    if (a.taps) add(own(kWide), {.form = Form::Own});
    if (a.taps && a.trees && a.cards == 1) {
      ListRow row = own(kWide);
      row.role = ListRole::Tree;
      add(row, {.form = Form::OwnTree});
    }
  }

  // --- several requests: 2 to 8 rows, and with rows that wait beside their states 16 and 32 ---
  const auto rows = [&](uint32_t M, uint32_t least, uint32_t most) {
    const ListRow row{.role = ListRole::Step, .rows = M, .least = least, .most = std::min({M, most, S}), .exact = exact(M), .grouped = true,
                      // The delta-net kernels take 8 rows of a request. Without rows that wait beside the states a list
                      // leaves each state behind the run's last row, so a run is the pending id alone.
                      .run = pend ? std::min(M, kM) : 1};
    if (row.held_by(S)) add(row, {.form = Form::Rows});
  };
  for (uint32_t M = 2; M <= (pend ? kM : std::min(S, kM)); ++M) rows(M, 2, kMostRequests);
  if (pend)
    for (const uint32_t M : {kWide, kWideRows}) {
      rows(M, 2, kM);
      rows(M, kM + 1, kMostRequests);
    }
  // draft trees of a drafter whose block is 8 rows
  if (a.taps && a.trees && a.mover && !most16 && a.built && std::ranges::all_of(rows_tree_names(d, kv8), a.built))
    for (const uint32_t M : {kM, kWide, kWideRows}) {
      const uint32_t run = std::min(M, kWide);
      if (M > S * run) break;   // the copy's requests do not fill it
      const auto trees = [&](uint32_t least, uint32_t most) {   // as the chains': a step of more requests has lists of its own
        const ListRow row{.role = ListRole::Tree, .rows = M, .least = least, .most = std::min({M, most, S}), .exact = exact(M),
                          .grouped = true, .run = run};
        if (row.held_by(S) && row.least <= row.most) add(row, {.form = Form::RowsTree});
      };
      trees(1, kM);
      trees(kM + 1, kMostRequests);
    }

  // --- what keeping rows needs ---
  if (pend) add({.role = ListRole::Settle, .rows = 0}, {.form = Form::Settle});
  // the drafting head's kept hidden rows move with the trees' rows; without a mover they are copied
  if ((a.step_head && a.mover) || t.has(Form::RowsTree))
    t.moved = add({.role = ListRole::Keep, .rows = t.step_rows, .kept = ListRow::kAny, .least = 1, .most = S, .grouped = true},
                  {.form = Form::Moved});
  else if (a.step_head)
    t.hidden = add({.role = ListRole::Keep, .rows = t.step_rows, .kept = ListRow::kAny, .at_start = false},
                   {.form = Form::Hidden});
  if (t.has(Form::OwnTree))
    t.path = add({.role = ListRole::Keep, .rows = kWide, .kept = ListRow::kAny}, {.form = Form::OwnPath});
  const bool long_chain = std::ranges::any_of(std::views::zip(t.rows, t.forms), [](const auto& l) {
    return std::get<1>(l).form == Form::Own && std::get<0>(l).rows > kWide;
  });
  if (long_chain)
    t.ring = add({.role = ListRole::Keep, .rows = t.step_rows, .kept = ListRow::kAny}, {.form = Form::Ring});

  // --- the rows' best ids, for every number of rows a step has ---
  std::array<bool, 65> steps{};
  for (const ListRow& r : t.rows)
    if (r.role == ListRole::Step || r.role == ListRole::Tree) steps[r.rows] = true;
  for (uint32_t M = 1; M < steps.size(); ++M)
    if (steps[M] && a.best && a.best(M))
      add({.role = ListRole::Best, .rows = M, .least = 1, .most = S, .at_start = false}, {.form = Form::Best});

  // between cards the drafting head's rows take twice the attention scratch: its heads are both cards' shares
  t.scratch_rows = t.step_rows > kWideRows || (a.cards > 1 && t.step_rows > kWide) ? DecodeScratchDims::kDeepM
                   : t.step_rows > kWide                                          ? kWideRows
                                                                                  : kWide;
  return t;
}

}  // namespace model::q38
