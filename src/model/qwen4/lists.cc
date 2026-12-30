#include "model/qwen4/lists.h"

#include <algorithm>
#include <array>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/kernels.h"
#include "kernels/lists.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"
#include "model/deals.h"
#include "model/qwen4/sizes.h"

namespace model::qwen4 {
namespace {

// The deals with 8 rows among them (the others: model/deals.h).
constexpr std::array<uint8_t, 2> kEights{8, 8};
constexpr std::array<std::array<uint8_t, 3>, 3> kOneEight{{{8, 4, 4}, {4, 8, 4}, {4, 4, 8}}};
}  // namespace

uint32_t Lists::first(const ListKey& key, uint32_t place) const {
  uint32_t r = 0;
  for (uint32_t p = 0; p < place; ++p) r += width(key, p);
  return r;
}

bool Lists::rings(const ListKey& key, uint32_t place) const {
  const ListForm& f = form(key);
  return f.form == Form::Wide || (f.form == Form::Shared && width(key, place) > kVerifyRows);
}

uint32_t Lists::tree_rows() const {
  uint32_t n = 0;
  for (const ListForm& f : forms)
    if (f.tree) n = std::max(n, f.rows);
  return n;
}

namespace {
// Whether the builds for draft trees are there that a list of `M` rows binds, its requests' rows dealt by `deal` (one
// request: its own list). A request's 5 rows and more run its own indexer and n-gram launches.
bool tree_built(const Qwen4ExpDesc& d, const ListsAsk& ask, uint32_t M, std::span<const uint8_t> deal) {
  const kernels::ShapeSet& sh = kernels::shapes(d);
  const bool two = ask.cards > 1, paged = pages_of(ask.requests) == Pages::Table, own = deal.size() < 2;
  const uint32_t runs = uint32_t(deal.size()), widest = own ? M : *std::ranges::max_element(deal);
  const auto built = [&](std::string v, bool keys) { return ask.built((keys && paged ? kernels::kv_paged(v) : v) + kTree); };
  const auto kv = [&](const std::string& v) { return d.kv8 ? kernels::kv8_variant(v) : v; };
  const std::string prep = kv(two ? kernels::attention::tp_attn_prep_variant(M,
      sh) : kernels::attention::attn_prep_shape_variant(M, 2, sh));
  if (!built(own ? prep : kernels::runs_variant(prep, runs), true)) return false;
  const std::string delta = own ? two ? kernels::delta::tp_gdn_defer_variant(M, sh) : kernels::delta::gdn_defer_variant(M, sh)
                            : two ? kernels::delta::tp_gdn_defer_runs_variant(std::max(widest, kVerifyRows), runs, sh)
                                  : kernels::delta::gdn_defer_runs_variant(std::max(widest, kVerifyRows), runs, sh);
  if (!built(delta, false)) return false;
  if (!own && widest <= kVerifyRows) {
    if (!built(kernels::runs_variant(kernels::sparse_attention::qsa_variant(M, false, sh), runs), true)) return false;
  } else if (own) {
    if (!built(kernels::sparse_attention::wide_qsa_variant(M, sh), true)) return false;
  } else {
    for (const uint8_t n : deal)
      if (!built(n > kVerifyRows ? kernels::sparse_attention::wide_qsa_variant(n,
          sh) : kernels::sparse_attention::qsa_variant(n, false, sh), true)) return false;
  }
  if (!d.has_ple()) return true;
  if (own) return built(kernels::embedding::wide_ple_variant(M, sh), false);
  return std::ranges::all_of(deal, [&](uint8_t n) {
    return built(n > kVerifyRows ? kernels::embedding::wide_ple_variant(n,
        sh) : kernels::embedding::pf_ple_verify_variant(sh), false);
  });
}
}  // namespace

Lists lists_of(const Qwen4ExpDesc& d, const ListsAsk& ask) {
  const kernels::ShapeSet& sh = kernels::shapes(d);
  const bool two = ask.cards > 1;
  Lists t;
  const auto add = [&](ListRow row, ListForm form) {
    t.rows.push_back(row);
    t.forms.push_back(form);
    if (form.stage && std::ranges::find(t.stages, form.stage) == t.stages.end()) t.stages.push_back(form.stage);
    return uint32_t(t.rows.size() - 1);
  };
  const uint32_t variants = ask.host_experts ? 2 : 1;
  const bool paged = pages_of(ask.requests) == Pages::Table;

  // One request's own lists: one place, all its rows, so that the pages reach the rows that repeat its last draft.
  if (ask.head)
    add({.rows = 1, .deal = one_place(1), .upto = 1, .variants = variants, .grouped = true, .paged = paged}, {Form::First, 1});
  const uint32_t from = ask.head ? 1 : 0;
  for (uint32_t M = 1; M <= std::min(ask.draft_most, kMaxDraft) + 1; ++M) {
    add({.rows = M, .deal = one_place(M), .from = from, .variants = variants, .grouped = true, .paged = paged}, {Form::Rows, M});
    t.deepest = M;
  }
  bool wide = false;
  const auto wide_list = [&](uint32_t M) {
    add({.rows = M, .deal = one_place(M), .from = from, .exact = false, .variants = variants, .grouped = true, .paged = paged},
        {Form::Wide, M});
    t.deepest = M;
    wide = true;
  };
  const bool rows8 =
      !ask.deterministic && !d.dense() &&
      ask.built(two ? kernels::cards::tp_wide_moe_cross_variant(0, kDfRows, sh)
                    : kernels::residual::hc_combine_norm_variant(kDfRows, kernels::residual::HcSrc::Embed, 0, true, sh));
  const bool eight = rows8 && ask.draft_most > kMaxDraft;   // a request drafts for 8 rows
  for (uint32_t M = kVerifyRows + 1; eight && M <= std::min(ask.draft_most + 1, kDfRows); ++M) wide_list(M);
  // A looked-up run beside the head. Not at Qwen4-35B-A3B's widths on two cards: its experts' kernel spills more than any
  // of the prompt pass, and a long prompt behind it is not run on cards with the driver's spill buffer reserved at load.
  if (ask.head && !ask.deterministic && !d.dense() && !(two && kernels::is_set(sh, kernels::kQwen4Moe)) &&
      ask.built(two ? kernels::cards::tp_wide_moe_cross_variant(0, kWideRows,
          sh) : kernels::sparse_attention::wide_qsa_variant(kWideRows, sh)))
    wide_list(kWideRows);

  // Several requests. The hosts' experts are computed for one request's lists only.
  const auto shared = [&](std::span<const uint8_t> deal, uint32_t least, uint32_t M, uint32_t stage, bool at_start) {
    const uint32_t places = uint32_t(deal.size());
    const ListRow row{.rows = M, .least = least, .most = places, .deal = deal, .from = 1, .exact = false, .at_start = at_start,
                      .bound = true, .kept_sets = kKeptSets, .grouped = true};
    if (!row.held_by(ask.requests)) return;
    add(row, {Form::Shared, M, stage});
    wide = wide || std::ranges::any_of(deal, [](uint8_t r) { return r > kVerifyRows; });
  };
  const uint32_t n = ask.requests;
  const bool rows16 =
      !ask.deterministic && !d.dense() && !ask.host_experts &&
      (two ? ask.built(kernels::cards::tp_wide_moe_cross_variant(0, kWideRows, sh)) &&
                 ask.built(kernels::delta::tp_gdn_defer_runs_variant(kVerifyRows, kWideRows / kVerifyRows, sh))
           : ask.built(kernels::experts::rows_moe_variant(kWideRows, false, sh)));
  if (rows16) {
    // up to 4 requests, whichever step: recorded at the first step of each set
    for (uint32_t r = 2; r <= std::min(n, kWideRows / kVerifyRows); ++r) {
      shared(even_places(r, kVerifyRows), r, r == 2 && rows8 ? kDfRows : kWideRows, kWideRows, false);
    }
    if (eight) {
      shared(kEights, 2, kWideRows, kWideRows, false);
      for (const auto& deal : kOneEight) shared(deal, 3, kWideRows, kWideRows, false);
    }
  }
  if (rows16 && n > kWideRows / kVerifyRows) {
    // More: every request has its place, the ones that do not step idle in it. One list for up to 8 requests, and past
    // 8 a wider one beside it.
    const uint32_t low = kTpRows / kVerifyRows;
    const auto spread = [&](uint32_t places, uint32_t M) {
      return two ? ask.built(kernels::delta::tp_gdn_defer_runs_variant(kVerifyRows, places, sh)) &&
                       ask.built(kernels::experts::tp_rows_moe_variant(M, false, sh))
                 : ask.built(kernels::experts::rows_moe_variant(M, false, sh)) &&
                       ask.built(kernels::delta::gdn_defer_runs_variant(kVerifyRows, places, sh));
    };
    const uint32_t few = kWideRows / kVerifyRows + 1;
    const uint32_t p32 = std::min(n, low);
    const bool deep32 = spread(p32, kTpRows), deep64 = two && n > low && spread(n, kTpRows64);
    if (deep32) shared(even_places(p32, kVerifyRows), few, kTpRows, kTpRows, n <= low);
    if (deep64) shared(even_places(n, kVerifyRows), low + 1, kTpRows64, kTpRows64, true);
    // one or two rows a request, for a step whose deepest request drafts none or one: those cost a quarter or a half
    // of the rows in every product
    const auto narrow = [&](uint32_t places, uint32_t least, uint32_t stride) {
      const uint32_t rows = places * stride, M = rows <= kDfRows ? kDfRows : rows <= kWideRows ? kWideRows : kTpRows;
      const std::string v = two ? kernels::attention::tp_attn_prep_variant(M,
          sh) : kernels::sparse_attention::qsa_variant(M, false, sh);
      if (!ask.built(kernels::kv_paged(kernels::runs_variant(v, places)))) return;
      const uint32_t stage = M <= kWideRows ? kWideRows : kTpRows;
      if (stage == kTpRows && !deep32) return;
      shared(even_places(places, stride), least, M, stage, places == n);
    };
    for (const uint32_t stride : {1u, 2u}) {
      if (deep32) narrow(p32, 2, stride);
      if (deep64) narrow(n, low + 1, stride);
    }
  }
  // Draft trees, beside a block drafter: a request's own 8 rows and 16, and the lists of several requests of 4 rows and
  // more, each beside the one that takes chains. A tree of fewer rows leaves the last ones out.
  if (ask.trees && !ask.head && !ask.deterministic && !d.dense()) {
    const size_t chains = t.rows.size();
    for (const uint32_t M : {kDfRows, kWideRows}) {
      if (M == kWideRows && ((two && kernels::is_set(sh, kernels::kQwen4Moe)) ||   // as the looked-up run beside the head
                             !ask.built(two ? kernels::cards::tp_wide_moe_cross_variant(0, M,
                                 sh) : kernels::sparse_attention::wide_qsa_variant(M, sh))))
        continue;
      if (!tree_built(d, ask, M, one_place(M))) continue;
      add({.role = ListRole::Tree, .rows = M, .deal = one_place(M), .from = from, .exact = false, .variants = variants,
           .grouped = true, .paged = paged},
          {.form = Form::Wide, .rows = M, .tree = true});
      wide = true;
    }
    for (size_t i = 0; i < chains; ++i) {
      if (t.forms[i].form != Form::Shared || std::ranges::min(t.rows[i].deal) < kVerifyRows ||
          !tree_built(d, ask, t.rows[i].rows, t.rows[i].deal))
        continue;
      ListRow row = t.rows[i];
      ListForm form = t.forms[i];
      row.role = ListRole::Tree;
      form.tree = true;
      add(row, form);
    }
  }
  std::ranges::sort(t.stages);
  if (ask.best) {
    std::vector<uint32_t> rows;
    for (const ListRow& r : t.rows) rows.push_back(r.rows);
    std::ranges::sort(rows);
    for (const uint32_t M : std::vector<uint32_t>(rows.begin(), std::ranges::unique(rows).begin()))
      if (ask.best(M)) add({.role = ListRole::Best, .rows = M, .at_start = false}, {Form::Best, M});
  }

  // Before a state is read, and behind a step.
  t.settle_list = add({.role = ListRole::Settle}, {Form::Settle, 1});
  if (ask.head)
    for (uint32_t kept = 1; kept <= t.deepest; ++kept) {
      const uint32_t i = add({.role = ListRole::Keep, .rows = t.deepest, .kept = kept}, {Form::HeadRow, 1});
      if (kept == 1) t.head_row_list = i;
    }
  if (t.tree_rows() != 0)
    t.path_list = add({.role = ListRole::Keep, .rows = kWideRows, .kept = ListRow::kAny, .grouped = true}, {Form::Path, 1});
  if (wide)
    t.rings_list = add({.role = ListRole::Keep, .rows = std::max(t.deepest, t.tree_rows() ? kWideRows : kDfRows),
                        .kept = ListRow::kAny, .grouped = true},
                       {Form::Rings, ask.head || t.tree_rows() ? kWideRows : kDfRows});
  return t;
}

}  // namespace model::qwen4
