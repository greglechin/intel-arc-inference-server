// Every model's table of decode lists (model/model_family.h, ListRow) for what a start can ask of it: each number of cards
// and requests, both K/V forms, chains and draft trees, each kind of drafter, with every kernel built and with none of the
// optional ones.
//   list_tables_test [--print]
// Holds, for every table: the first list is the plain step; none is for more requests than the copy holds; a step of one
// request finds a list, and of every number up to the copy's where a drafter or the kernels do not forbid it; and every list
// has a form it is recorded in. Where a drafter's drafts may branch, a step of any number of the copy's requests finds a list
// of trees at least as wide as its widest list of chains, of the rows written down here for each model (trees_are).
// --print: each different table once, a list a line, and for every copy the number of its table. Two builds that record the
// same lists in the same forms print the same text: the steps stand in the table's order, by which a round takes the first of
// two that cost the same, the others sorted; and what a list says beyond what a step can bring it is left out (told()).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "model/model_family.h"
#include "model/inkling2/lists.h"
#include "model/muse15/lists.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/lists.h"
#include "model/qwen4/lists.h"
#include "model/qwen4/qwen4exp.h"
#include "mqb/blocks/row_lists.h"

namespace {
using namespace model;

bool printing = false;
std::map<std::string, size_t> tables;   // a table's text, its number
size_t copies = 0;

std::string line_of(const ListRow& r) {
  constexpr const char* kRoles[] = {"step", "tree", "best", "settle", "keep"};
  std::string s = std::string(kRoles[size_t(r.role)]) + " rows " + (r.rows == ListRow::kAny ? "any" : std::to_string(r.rows));
  const auto say = [&](const char* name, uint32_t v) {
    if (v != 0) s += std::string(" ") + name + " " + (v == ListRow::kAny ? "any" : std::to_string(v));
  };
  say("kept", r.kept), say("least", r.least), say("most", r.most), say("run", r.run);
  say("from", r.from), say("upto", r.upto), say("sets", r.kept_sets);
  if (r.variants != 1) say("variants", r.variants);
  if (!r.deal.empty()) s += " deal";
  for (const uint8_t d : r.deal) s += " " + std::to_string(d);
  const auto flag = [&](const char* name, bool on) { s += on ? std::string(" ") + name : ""; };
  flag("exact", r.exact), flag("at-start", r.at_start), flag("logits", r.logits), flag("bound", r.bound);
  flag("grouped", r.grouped), flag("paged", r.paged), flag("whole", r.whole);
  return s;
}

// The table as a step meets it: a list of any requests' rows takes no more of them than it has rows, and no fewer than fill
// it past the next smaller one; one the copy's requests cannot fill so far is dropped (rows 0). A keep of any number of rows
// says nothing of the step's.
std::vector<ListRow> told(uint32_t requests, std::span<const ListRow> rows) {
  std::vector<ListRow> out(rows.begin(), rows.end());
  const auto any = [](const ListRow& r) {
    return (r.role == ListRole::Step || r.role == ListRole::Tree) && r.most != 0 && !r.bound;
  };
  for (size_t i = 0; i < out.size(); ++i) {
    ListRow& r = out[i];
    if (r.deal.size() == 1 && r.deal[0] == 1) r.deal = {};   // one row fills its share
    if (any(r)) {
      uint32_t before = 0;
      for (const ListRow& o : rows)
        if (any(o) && o.role == r.role && o.rows < r.rows) before = std::max(before, o.rows);
      r.run = r.run == 0 ? r.rows : std::min(r.run, r.rows);
      r.least = std::max(r.least, before / r.run + 1);
      r.most = std::min(r.most, r.rows);
      if (before >= requests * r.run) r.rows = 0;
    } else if (r.role == ListRole::Best || r.role == ListRole::Keep || r.role == ListRole::Settle) {
      r.paged = false;
      if (r.role == ListRole::Best) r.most = std::min(r.most, r.rows);
      if (r.kept == ListRow::kAny) r.most = std::min(r.most, 1u), r.rows = ListRow::kAny;
    }
  }
  return out;
}

// `form(i)`: how list i is recorded, as the model says it; `several`: a step of any number of the copy's requests has
// a list (else the engine steps them in turn).
template <class Form>
void hold(const std::string& copy, uint32_t requests, std::span<const ListRow> rows, size_t forms, bool several, Form&& form) {
  ++copies;
  const auto held = [&](bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "%s: %s\n", copy.c_str(), what);
    CHECK(ok);
  };
  held(!rows.empty() && rows[0].role == ListRole::Step && rows[0].rows == 1, "the first list is not the plain step");
  held(rows.size() == forms, "a list without a form");
  held(std::ranges::all_of(rows, [&](const ListRow& r) { return r.held_by(requests); }), "a list for more requests than the copy's");
  for (uint32_t n = 1; n <= (several ? requests : 1); ++n)
    held(std::ranges::any_of(rows, [n](const ListRow& r) {
           return r.role == ListRole::Step && r.rows >= n && (n == 1 && r.most == 0 ? true : r.least <= n && n <= r.most);
         }), "a number of requests without a list");
  std::vector<std::string> steps, others;
  const std::vector<ListRow> as = told(requests, rows);
  for (size_t i = 0; i < rows.size(); ++i) {
    if (as[i].rows == 0 && as[i].role != ListRole::Settle) continue;
    const bool step = (as[i].role == ListRole::Step || as[i].role == ListRole::Tree) && as[i].logits;
    (step ? steps : others).push_back("  " + line_of(as[i]) + form(i) + "\n");
  }
  std::ranges::sort(others);
  std::string all;
  for (const auto& lines : {steps, others})
    for (const std::string& l : lines) all += l;
  const auto [at, first] = tables.try_emplace(all, tables.size());
  if (!printing) return;
  if (first) std::printf("table %zu\n%s", at->second, all.c_str());
  std::printf("%s: table %zu\n", copy.c_str(), at->second);
}

// The rows of the widest list of `role` that a step of `n` requests may take; 0: there is none.
uint32_t widest(std::span<const ListRow> rows, ListRole role, uint32_t n) {
  uint32_t most = 0;
  for (const ListRow& r : rows)
    if (r.role == role && (r.most == 0 ? n == 1 : r.least <= n && n <= r.most)) most = std::max(most, r.rows);
  return most;
}
// `of(n)`: the rows of the widest list of trees a step of n requests has.
template <class Of>
void trees_are(const std::string& copy, uint32_t requests, std::span<const ListRow> rows, Of&& of) {
  for (uint32_t n = 1; n <= requests; ++n) {
    const uint32_t trees = widest(rows, ListRole::Tree, n), chains = widest(rows, ListRole::Step, n);
    if (trees != of(n) || trees < chains)
      std::fprintf(stderr, "%s: a step of %u requests: trees of %u rows, not %u, beside chains of %u\n", copy.c_str(), n, trees, of(n), chains);
    CHECK(trees == of(n) && trees >= chains);
  }
  for (const ListRow& r : rows)   // a request's tree has at most 16 rows
    if (r.role == ListRole::Tree && r.most > 1 && r.deal.empty() && !r.whole) CHECK(r.rows <= 16 || (r.run != 0 && r.run <= 16));
}

std::string also(bool yes, const char* what) { return yes ? std::string(", ") + what : ""; }
std::string copy_name(const std::string& model, uint32_t cards, uint32_t requests) {
  return model + ", " + std::to_string(cards) + (cards == 1 ? " card, " : " cards, ") + std::to_string(requests) + " requests";
}
constexpr uint32_t kACard = 8;   // requests

void of_qwen4() {
  using namespace model::qwen4;
  for (const Qwen4ExpDesc* d : {&qwen4_moe(), &qwen4exp()})
    for (const uint32_t cards : {1u, 2u})
      for (uint32_t n = 1; n <= kACard * cards; ++n)
        for (const uint32_t drafts : {0u, 3u, 7u, 15u})
          for (uint32_t bits = 0; bits < 64; ++bits) {
            const auto bit = [&](uint32_t i) { return (bits >> i & 1) != 0; };
            const bool own = bit(0), trees = bit(1), host = bit(2), deterministic = bit(3), built = bit(4), best = bit(5);
            if (drafts == 0 && (own || trees)) continue;
            if (own && trees) continue;   // the head drafts chains
            ListsAsk ask{.cards = cards, .requests = n, .head = own, .draft_most = drafts, .trees = trees, .host_experts = host,
                         .deterministic = deterministic, .built = [built](const std::string&) { return built; }};
            if (best) ask.best = [](uint32_t) { return true; };
            const Lists t = lists_of(*d, ask);
            hold(copy_name(d->name, cards, n) + ", " + std::to_string(drafts) + " drafts" + also(own, "own head") + also(trees, "trees") +
                      also(host, "host experts") + also(deterministic, "deterministic") + also(!built, "nothing optional built") +
                      also(best, "best ids"),
                  n, t.rows, t.forms.size(), built && !host && !deterministic, [&](size_t i) {
                    const ListForm& f = t.forms[i];
                    return " | form " + std::to_string(int(f.form)) + " rows " + std::to_string(f.rows) + " stage " +
                           std::to_string(f.stage) + (f.tree ? " tree" : "");
                  });
            if (trees && built && drafts == 7 && !host && !deterministic)
              trees_are(copy_name(d->name, cards, n), n, t.rows, [&](uint32_t k) {
                return k == 1 ? (cards == 2 && d == &qwen4_moe() ? 8u : 16u) : k <= 4 ? 16u : k <= 8 ? 32u : 64u;
              });
          }
}

void of_qwen38() {
  using namespace model::q38;
  const ModelDesc one = model::qwen38(), half = tp_card_desc(one);
  for (const uint32_t cards : {1u, 2u})
    for (uint32_t n = 1; n <= kACard * cards; ++n)
      for (const uint32_t drafts : {0u, 3u, 7u, 15u, 63u})
        for (uint32_t bits = 0; bits < 256; ++bits) {
          const auto bit = [&](uint32_t i) { return (bits >> i & 1) != 0; };
          const bool own = bit(0), taps = bit(1), trees = bit(2), kv8 = bit(3), one_form = bit(4), coarse = bit(5), built = bit(6),
                     best = bit(7);
          if ((own && taps) || (drafts != 0) != (own || taps) || (trees && !taps) || (coarse && cards > 1) || (cards > 1 && !one_form)) continue;
          ListsAsk ask;
          ask.card = cards == 1 ? &one : &half;
          ask.cards = cards, ask.requests = n, ask.pages = pages_of(n);
          ask.kv = kv8 ? mqb::mnemosyne::KvCache::Int8 : mqb::mnemosyne::KvCache::Bf16;
          ask.step_head = own, ask.taps = taps, ask.draft_most = drafts, ask.trees = trees, ask.one_form = one_form;
          ask.coarse = coarse, ask.mover = built;
          ask.built = [built](const std::string&) { return built; };
          if (best) ask.best = [](uint32_t) { return true; };
          const Lists t = lists_of(ask);
          hold(copy_name(one.name, cards, n) + ", " + std::to_string(drafts) + " drafts" + also(own, "own head") + also(taps, "block drafter") +
                    also(trees, "trees") + also(kv8, "int8 K/V") + also(one_form, "one form") + also(coarse, "coarse head") +
                    also(!built, "nothing optional built") + also(best, "best ids"),
                n, t.rows, t.forms.size(), own || taps || n <= 8, [&](size_t i) {
                  const ListForm& f = t.forms[i];
                  return " | form " + std::to_string(int(f.form)) + (f.deep ? " deep" : "") + (f.coarse ? " coarse" : "") +
                         (i == 0 ? " | scratch " + std::to_string(t.scratch_rows) : "");
                });
          if (trees && built && drafts == 7)
            trees_are(copy_name(one.name, cards, n), n, t.rows, [&](uint32_t) { return n == 1 ? 16u : 32u; });
        }
}

void of_inkling() {
  using namespace model::inkling2;
  for (const uint32_t cards : {1u, 2u})
    for (uint32_t n = 1; n <= kACard * cards; ++n)
      for (uint32_t bits = 0; bits < 8; ++bits) {
        const bool deep = bits & 1, trees = bits & 2, deterministic = bits & 4;
        CopyAsk ask;
        ask.requests = n, ask.deterministic = deterministic, ask.draft_trees = trees;
        const Lists t(ask, cards, deep, trees);
        hold(copy_name("Inkling 2 Mini", cards, n) + also(trees, "trees") + also(deterministic, "deterministic") + also(!deep, "no deep attention"),
              n, t.rows, t.recipes.size(), true, [&](size_t i) {
                const Lists::Recipe& r = t.recipes[i];
                return " | runs " + std::to_string(std::min(r.runs, t.rows[i].rows)) + (r.deep ? " deep" : "") + (r.tree ? " tree" : "");
              });
        if (trees) trees_are(copy_name("Inkling 2 Mini", cards, n), n, t.rows, [](uint32_t) { return 16u; });
      }
}

void of_muse_and_mistral() {
  const auto none = [](size_t) { return std::string(); };
  for (uint32_t n = 1; n <= 2 * kACard; ++n) {
    for (uint32_t bits = 0; bits < 8; ++bits) {
      const muse::Built built{.rows32 = (bits & 1) != 0, .tree8 = (bits & 2) != 0, .tree16 = (bits & 4) != 0};
      const std::vector<ListRow> t = muse::lists(n, built);
      hold("Muse Glimmer 1.5, " + std::to_string(n) + " requests" + also(!built.rows32, "no 32 rows") + also(built.tree8, "trees of 8") +
                also(built.tree16, "trees of 16"),
            n, t, t.size(), true, none);
      if (built.tree8 && built.tree16)
        trees_are("Muse Glimmer 1.5", n, t, [&](uint32_t k) { return k == 1 || !built.rows32 ? 16u : 32u; });
    }
    for (const bool trees : {false, true}) {
      const std::vector<ListRow> t = mqb::blocks::row_lists(n, trees);
      hold("Mistral 5, " + std::to_string(n) + " requests" + also(trees, "trees"), n, t, t.size(), true, none);
      if (trees) trees_are("Mistral 5", n, t, [n](uint32_t) { return std::min(64u, 16 * n); });
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  printing = argc == 2 && std::strcmp(argv[1], "--print") == 0;
  CHECK(argc == 1 || printing);
  of_qwen4();
  of_qwen38();
  of_inkling();
  of_muse_and_mistral();
  std::fprintf(stderr, "list_tables_test: %zu copies, %zu different tables\n", copies, tables.size());
  return 0;
}
