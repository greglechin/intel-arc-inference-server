// The lists of Qwen4-35B-A3B and Qwen3.8-Flash-Next as data (model/qwen4/lists.h), held to what the card engine takes
// from the table: at one card and two, 1 to 16 requests, with the MTP head, a block drafter and none, with every
// kernel built and with none of the optional ones.
#include <algorithm>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "model/qwen4/lists.h"
#include "model/qwen4/sizes.h"
#include "mqb/draft_tree/rows.h"

using model::ListKey;
using model::ListRole;
using model::ListRow;
using namespace model::qwen4;

namespace {
int failures = 0;
std::string at;
#define CHECK(x)                                                                        \
  do {                                                                                  \
    if (!(x)) {                                                                         \
      std::printf("%s:%d: %s: %s\n", __FILE__, __LINE__, at.c_str(), #x);               \
      ++failures;                                                                       \
    }                                                                                   \
  } while (0)

// Every row a list of trees reads or writes lies inside what the model has for it, whatever the trees: the saved states of
// a run (from slot row0 / 3 on, a third of its rows), its keys' slots, the rows a half of the pending ones and a ring hold.
void reach(const Lists& t, const ListKey& k) {
  static std::mt19937 random(7);
  const uint32_t rows = t.form(k).rows, states = t.tree_rows() / 3;
  CHECK(rows <= kTreeKeys && rows <= t.tree_rows());
  std::vector<int> owner(states, -1);
  for (uint32_t p = 0; p < t.places(k); ++p) {
    const uint32_t r0 = t.first(k, p), width = t.width(k, p);
    CHECK(width <= mqb::draft_tree::kMostRows && width <= kConvRing && r0 + width <= rows);
    for (int turn = 0; turn < 40; ++turn) {
      const uint32_t n = 1 + random() % width;
      std::vector<uint8_t> parent(n);
      for (uint32_t r = 1; r < n; ++r) parent[r] = uint8_t(random() % r);
      std::vector<mqb::draft_tree::TreeRow> table(n);
      mqb::draft_tree::tree_rows(parent, n, table.data());
      for (const mqb::draft_tree::TreeRow& x : table) {
        CHECK(x.index < width && x.depth <= x.index);
        for (const uint8_t slot : {x.save, x.restore}) {
          if (slot == TREE_NONE) continue;
          const uint32_t s = r0 / 3 + slot;
          CHECK(s < states && slot < std::max(width / 3, 1u));
          if (s < states) {
            CHECK(owner[s] < 0 || owner[s] == int(p));   // two runs of a list keep no state in one place
            owner[s] = int(p);
          }
        }
      }
    }
  }
}

// The steps over several requests: their rows, the fewest requests, each place's rows, the stage.
std::vector<std::tuple<uint32_t, uint32_t, std::vector<uint8_t>, uint32_t>> several(const Lists& t) {
  std::vector<std::tuple<uint32_t, uint32_t, std::vector<uint8_t>, uint32_t>> v;
  for (uint32_t i = 0; i < t.rows.size(); ++i) {
    const ListRow& r = t.rows[i];
    if (r.role == ListRole::Step && r.most) v.emplace_back(r.rows, r.least, std::vector<uint8_t>(r.deal.begin(), r.deal.end()), t.forms[i].stage);
  }
  return v;
}

ListKey key(uint32_t list, uint32_t n) {
  ListKey k{.list = list, .n = uint8_t(n)};
  std::iota(k.requests.begin(), k.requests.begin() + n, uint8_t(0));
  return k;
}

void hold(const Lists& t, const ListsAsk& ask) {
  CHECK(t.rows.size() == t.forms.size());
  bool wide = false, first = false;
  std::set<uint32_t> own, steps;
  std::map<uint32_t, uint32_t> best;
  for (uint32_t i = 0; i < t.rows.size(); ++i) {
    const ListRow& r = t.rows[i];
    const ListForm& f = t.forms[i];
    const ListKey k = key(i, r.most ? uint32_t(r.deal.size()) : 1);
    CHECK(f.tree == (r.role == ListRole::Tree));
    if (r.role == ListRole::Tree) {
      CHECK(ask.trees && !ask.head && !ask.deterministic && !r.exact);
      CHECK(f.rows == r.rows && std::accumulate(r.deal.begin(), r.deal.end(), 0u) <= r.rows);
      steps.insert(r.rows);
      // the list of chains beside it takes the same requests
      if (r.most)
        CHECK(std::ranges::any_of(t.rows, [&](const ListRow& x) {
          return x.role == ListRole::Step && x.rows == r.rows && x.most == r.most && std::ranges::equal(x.deal, r.deal);
        }));
      for (uint32_t p = 0; p < t.places(k); ++p) wide = wide || t.rings(k, p);
      reach(t, k);
    } else if (r.role == ListRole::Step) {
      steps.insert(r.rows);
      CHECK(r.exact || !ask.deterministic);
      // a run's rows lie at its place, so every step names its places, and they fit the list
      CHECK(!r.deal.empty());
      CHECK(std::accumulate(r.deal.begin(), r.deal.end(), 0u) <= r.rows);
      CHECK(f.rows == r.rows);
      CHECK(r.paged == (r.most == 0 && ask.requests > 1));   // one pool: a request's pages lie in any order
      if (r.most == 0) {
        CHECK(r.deal.size() == 1 && r.deal[0] == r.rows);
        CHECK(r.rows <= t.deepest);
        CHECK(f.form == (r.upto ? Form::First : r.rows <= kVerifyRows ? Form::Rows : Form::Wide));
        first = first || r.upto == 1;
        // one list at every position: with the head, position 0 has its own
        if (!r.upto) CHECK(own.insert(r.rows).second && r.from == (ask.head ? 1u : 0u));
      } else {
        CHECK(f.form == Form::Shared && r.bound && r.kept_sets == kKeptSets);
        CHECK(r.most == r.deal.size() && r.most <= ask.requests && r.least >= 2 && r.least <= r.most);
        CHECK(f.stage == stage_rows(r.rows) && f.rows <= f.stage);
        CHECK(std::ranges::binary_search(t.stages, f.stage));
        // a list all of the copy's requests have a place in is one recording: it can be made at the start
        CHECK(!r.at_start || r.most == ask.requests);
        CHECK(!ask.host_experts);
        uint32_t next = 0;
        for (uint32_t p = 0; p < t.places(k); ++p) {
          CHECK(t.first(k, p) == next);
          next += t.width(k, p);
          CHECK(t.rings(k, p) == (t.width(k, p) > kVerifyRows));
          // a run shorter than its place leaves the rest of it idle: a place is a verify's rows, or the run's
          CHECK(t.width(k, p) <= std::max(t.deepest, kVerifyRows));
        }
      }
      for (uint32_t p = 0; p < t.places(k); ++p) wide = wide || t.rings(k, p);
    } else if (r.role == ListRole::Best) {
      CHECK(f.form == Form::Best && ++best[r.rows] == 1);
    }
  }
  CHECK(first == ask.head);
  // every count of rows up to the deepest the drafts ask for within the four of a plain verify
  for (uint32_t M = 1; M <= std::min(ask.draft_most, kMaxDraft) + 1; ++M) CHECK(own.contains(M));
  // the candidates of every step's rows, or of none
  for (const uint32_t M : steps) CHECK(best.contains(M) == bool(ask.best));
  CHECK(std::ranges::is_sorted(t.stages));

  CHECK(t.rows.at(t.settle_list).role == ListRole::Settle);
  CHECK((t.rings_list != UINT32_MAX) == wide);
  CHECK((t.path_list != UINT32_MAX) == (t.tree_rows() != 0));
  if (t.tree_rows() != 0) CHECK(t.rows[t.path_list].role == ListRole::Keep && t.forms[t.path_list].form == Form::Path);
  if (wide) CHECK(t.rows[t.rings_list].role == ListRole::Keep && t.rows[t.rings_list].kept == ListRow::kAny);
  CHECK((t.head_row_list != UINT32_MAX) == ask.head);
  for (uint32_t kept = 1; ask.head && kept <= t.deepest; ++kept) {
    const ListRow& r = t.rows.at(t.head_row(kept));
    CHECK(r.role == ListRole::Keep && r.kept == kept && t.forms[t.head_row(kept)].form == Form::HeadRow);
  }
}
}  // namespace

int main() {
  size_t tables = 0, shared = 0, branched = 0;
  for (const model::Qwen4ExpDesc* d : {&model::qwen4_moe(), &model::qwen4exp()})
    for (const uint32_t cards : {1u, 2u})
      for (uint32_t n = 1; n <= 8 * cards; ++n)
        for (const uint32_t drafts : {0u, 3u, 7u})
          for (const bool head : {false, true})
            for (const bool host : {false, true})
              for (const bool deterministic : {false, true})
                for (const bool built : {false, true})
                for (const bool trees : {false, true}) {
                  if (head && drafts == 0) continue;
                  at = d->name + ", " + std::to_string(cards) + " cards, " + std::to_string(n) + " requests, " +
                       std::to_string(drafts) + " drafts" + (head ? ", head" : "") + (host ? ", host experts" : "") +
                       (deterministic ? ", deterministic" : "") + (built ? "" : ", nothing optional built") +
                       (trees ? ", trees" : "");
                  ListsAsk ask{.cards = cards, .requests = n, .head = head, .draft_most = drafts, .trees = trees,
                               .host_experts = host,
                               .deterministic = deterministic, .built = [built](const std::string&) { return built; }};
                  hold(lists_of(*d, ask), ask);
                  ask.best = [](uint32_t) { return true; };
                  const Lists t = lists_of(*d, ask);
                  hold(t, ask);
                  ++tables;
                  // one request alone, and the most at once, branch where the kernels are there
                  if (trees && built && !head && !deterministic) {
                    ++branched;
                    CHECK(std::ranges::any_of(t.rows, [](const ListRow& r) { return r.role == ListRole::Tree && !r.most; }));
                    if (n > 1 && !host)
                      CHECK(std::ranges::any_of(t.rows, [n](const ListRow& r) {
                        return r.role == ListRole::Tree && r.least <= n && n <= r.most;
                      }));
                  }
                  // several requests share a step at every count, where the kernels are there and the experts on the cards
                  if (!host && !deterministic && built)
                    for (uint32_t k = 2; k <= n; ++k) {
                      CHECK(std::ranges::any_of(t.rows, [k](const ListRow& r) {
                        return r.role == ListRole::Step && r.most && r.least <= k && k <= r.most;
                      }));
                      ++shared;
                    }
                  if (head) {   // in the lists of the same drafts without the head, none of its own
                    ListsAsk plain = ask;
                    plain.head = false;
                    CHECK(several(t) == several(lists_of(*d, plain)));
                  }
                }
  std::printf("qwen4_lists_test: %zu tables, %zu shared steps, %zu with trees, %d failures\n", tables, shared, branched,
              failures);
  return failures ? 1 : 0;
}
