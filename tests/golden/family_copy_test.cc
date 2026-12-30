// One copy of a model of the registry on the cards, whatever the model: several requests on it say what each says
// alone. One load. Every list keeps a row's bits (CopyAsk::deterministic), so ids and rows are compared for equality.
// With --free it is the copy b70-serve makes unless told otherwise, whose lists may round a row each their own way: the
// cases B (every place), E and F, where an id may differ from the text's only within kNear of it.
//   family_copy_test <snapshot> <ids of a prompt> <ids of another> [--expect F] [--by-chunk] [--kept] and family_run.h's options
// --kept: the cases A and K alone, for the lists of one request that a copy has beside a drafter.
// --lists: the cases A, E, F and G alone, for the lists that a copy has beside a drafter, those of draft trees with --trees.
// --tied-drafts: with G, a drafter whose lists over several requests round otherwise than a request's own (Muse Glimmer 1.5's
// on two cards: its widest linear in 4 slices there, in 3 alone). A draft among others may then be another id than alone,
// where the drafter's own odds hold the two for equal within kTied.
// --wide: the case W alone, for a copy whose chunks hold more rows than one of the narrowest (--chunk).
// --points N: the case S alone, a prompt of at most N positions and a call's rows.
// --sums N,N,...: no case, but a line for each number of ids: the sums over the state, the K/V and the logits behind a prompt
// of so many ids read in one call. Two builds whose prompt passes are the same bits print the same lines.
// --by-chunk: a free copy whose prompt pass rounds a row by the rows its chunk holds (docs/19-reproducibility.md names the
// models). B then only says where a prompt beside others goes on otherwise than alone.
//   A  each prompt read alone, then N greedy ids one row at a time: the texts the other cases are held against (and
//      --expect's, a file of ids behind the first prompt). Read twice, the second time over two calls; and by another
//      request, whose state and K/V are the same bytes
//   B  a prompt for every place of the copy, as many in one call as a call takes, most of them short: each request's
//      rows, behind its prompt and behind the next ids, put the id it says alone at the top, or within kNear of it (a
//      call's other rows may round a row otherwise). The call's last prompt has a snapshot point, so the others end in a
//      chunk that another follows. The same over longer prompts with a point in each. From each point's state and K/V
//      another request reads the rest and says the same. Then both prompts in one call: the same first ids
//   H  (behind B) eight prompts in one call that fill its first chunk but for a few rows, a short one last in it: each
//      says what it says alone, and alone after the call the same logits as before it, bit for bit
//   C  both step in one list, each with rows that are right and one that is wrong, kept as far as they are right
//   D  behind such a step, its kept rows still on their way, a request reads the next rows of its text over a snapshot
//      point; it goes on with its text (as far as the prompt pass and the steps round alike: said, the first id held),
//      and the other request, which takes the point's state and K/V and reads the rest, says exactly the same
//   E  the rounds have a list, with its time, for a row of each of 2 requests to all, wherever they stand (held with
//      --free, else said), and each number of requests steps in it. Every verify list the copy has, with the fewest and
//      the most requests it takes, at different depths: each row's logits are the one-row step's bit for bit, its ids too
//      where no row is read, and the rows kept go on right. A row's best ids as a sampler reads them are the whole row's,
//      best first, with its logits
//   K  behind each list of one request's own rows that kept any number of them, the next rows have the same logits whatever
//      ids the others held
//   F  the card memory the copy took is what its plan names
//   G  with a drafter (--draft): the texts of A again in rounds of a draft, its verify and what stands of it: one request
//      at every depth, the two prompts together, all requests at once. A chat restored from host memory drafts what the
//      first one drafted, a request among others what it drafts alone at the same place and depth, and enough of the
//      drafts are kept
//   W  a prompt of two of the copy's widest chunks, read in one call and in calls of kNarrow ids: the same state, K/V and
//      logits, bit for bit
//   S  a prompt read in one call with snapshot points at a grid point in its first half, at its last block's end and right
//      before its end: from the state kept at each on the way, a drafter's with it, the next rows' logits and the
//      drafts behind them are bit for bit those from the state of a call that ends at the point; its K/V are the same
//      bytes, and the prompt's logits those of the call without points
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "golden/family_run.h"

namespace {
using namespace family;

// The first `n` nodes of an offer.
std::vector<uint8_t> first(uint32_t n) {
  std::vector<uint8_t> nodes(n);
  for (uint32_t i = 0; i < n; ++i) nodes[i] = uint8_t(i);
  return nodes;
}
constexpr uint32_t kText = 128;
constexpr float kNear = 0.5f;   // logits
constexpr double kTied = 0.05;   // of the larger odds: about 0.05 logits apart
constexpr uint32_t kNarrow = 2048;   // the rows of a narrow chunk

// Whether `best` holds the best ids of the whole row `row`, best first, and their logits where the cards hand them over.
// Equal logits may stand in any order: a model's cap on them can make two equal that the card told apart.
bool best_of(const mqb::berghain::Row& best, const std::vector<float>& row) {
  if (best.ids.empty() || (!best.logits.empty() && best.logits.size() != best.ids.size())) return false;
  std::vector<bool> among(row.size());
  float last = INFINITY;
  for (size_t i = 0; i < best.ids.size(); ++i) {
    const uint32_t id = best.ids[i];
    if (id >= row.size() || among[id] || !(row[id] <= last)) return false;
    if (!best.logits.empty() && std::memcmp(&best.logits[i], &row[id], sizeof(float)) != 0) return false;
    among[id] = true, last = row[id];
  }
  for (size_t id = 0; id < row.size(); ++id)
    if (!among[id] && row[id] > last) return false;
  return true;
}

// E: a row of each of 2 requests to all, in the list the rounds take. The faults found: a number of requests without a
// list, a wrong row.
uint32_t plain(Run& t, const Ids& text, const Run::Chat& chat, bool free) {
  const uint32_t R = t.requests(), len = t.ask().max_len;
  std::vector<uint32_t> stands{1, len - 1};   // where the lists change; a step is behind a prompt
  for (const mqb::berghain::ListFacts& l : t.cards().facts().lists)
    for (const uint32_t pos : {l.from, l.until})
      if (pos != 0 && pos < len) stands.push_back(pos);
  std::vector<uint32_t> at(R, 0);
  std::vector<float> row(t.cards().facts().vocab);
  for (uint32_t q = 0; q < R; ++q) t.load(q, chat);
  uint32_t none = 0, wrong = 0, other = 0, seen = 0;
  for (uint32_t n = 2; n <= R; ++n) {
    const auto lacks = std::ranges::find_if(stands, [&](uint32_t pos) { return t.plain(n, pos) < 0; });
    if (lacks != stands.end()) {   // the rounds then take several lists: right, and slow
      none += free;
      std::printf("E: no list takes a row of each of %u requests at position %u%s\n", n, *lacks, free ? "  FAIL" : "");
    }
    const uint32_t deepest = chat.pos + *std::ranges::max_element(std::span(at).first(n));
    const int list = t.plain(n, deepest);
    if (list < 0) continue;
    std::vector<Ids> ids;
    std::vector<uint32_t> who;
    std::vector<mqb::berghain::Run> runs;
    for (uint32_t q = 0; q < n; ++q) ids.push_back({text[at[q]]}), who.push_back(q);
    for (uint32_t q = 0; q < n; ++q) runs.push_back({q, ids[q], {}});
    const std::span<const uint32_t> got = t.cards().verify(uint32_t(list), runs, who);
    const Ids next(got.begin(), got.begin() + n);
    std::vector<mqb::berghain::Keep> keeps;
    for (uint32_t q = 0; q < n; ++q) {
      const uint32_t due = text[at[q] + 1];
      t.cards().read_row(q, row);
      ++seen, other += next[q] != due;
      if (row[next[q]] - row[due] > kNear) {
        ++wrong;
        std::printf("E: request %u of %u, a row each, at position %u: id %u, the text's %u is %.2f logits below it  FAIL\n",
                    q, n, chat.pos + at[q], next[q], due, double(row[next[q]] - row[due]));
      }
      keeps.push_back({q, 0, due, {}});
      ++at[q];
    }
    t.keep(keeps);
  }
  std::printf("%-58s %u rows, %u with another id at the top, %u of them wrong\n",
              "E: a row of each request, 2 requests to all", seen, other, wrong);
  std::fflush(stdout);
  return none + wrong;
}

// E: `whole`: the first prompt's text, `rows`: the logits behind each of its ids, `chat`: the request behind the prompt.
void lists(Run& t, const Ids& text, const std::vector<std::vector<float>>& rows, const Run::Chat& chat, bool free) {
  const uint32_t R = t.requests();
  std::vector<uint32_t> at(R, 0);
  const auto place = [&](uint32_t q) {   // each request a few ids further than the one before it
    t.load(q, chat);
    for (at[q] = 0; at[q] < q % 4; ++at[q]) t.one(q, text[at[q]]);
  };
  for (uint32_t q = 0; q < R; ++q) place(q);
  std::vector<float> row(t.cards().facts().vocab);
  uint32_t bad = 0, first = 0;
  const auto& all = t.cards().facts().lists;
  for (uint32_t l = 0; l < all.size(); ++l) {
    const mqb::berghain::ListFacts& f = all[l];
    const std::string name = std::format("E: {} rows{}{}, {}..{} requests", f.rows, f.trees ? " as trees" : "",
                                         f.deal.empty() ? "" : " dealt", f.least, f.most);
    if (chat.pos + kText / 2 < f.from || chat.pos + 4 >= f.until) {
      std::printf("%-58s not at this length: from %u to %u\n", name.c_str(), f.from, f.until);
      continue;
    }
    const uint32_t dealt = uint32_t(f.deal.size());
    const uint32_t most = std::min({f.most, R, f.rows, dealt ? dealt : f.rows});
    if (most < f.least) {
      std::printf("%-58s not with %u requests\n", name.c_str(), R);
      continue;
    }
    uint32_t seen = 0, wrong = 0, bits = 0, picks = 0;   // picks: rows whose best ids are not the whole row's
    for (const uint32_t m : {f.least, most}) {
      if (f.one_request && !t.cards().in_order(0)) continue;
      if (f.whole && f.run != 0 && f.run * m < f.rows) continue;   // too few requests to fill it
      first = f.one_request || first + m > R ? 0 : first;
      for (const bool read : {true, false}) {
        std::vector<Ids> ids(m);
        std::vector<std::vector<uint8_t>> parent(m);
        std::vector<mqb::berghain::Run> runs;
        std::vector<uint32_t> asked;
        for (uint32_t i = 0; i < m; ++i) {
          const uint32_t q = first + i;
          const uint32_t n = std::min({dealt ? f.deal[i] : f.rows / m + (i < f.rows % m),
                                       f.run != 0 ? f.run : f.rows, kText / 2});
          if (at[q] + n + 2 >= text.size() || chat.pos + at[q] >= f.until) place(q);
          for (; chat.pos + at[q] < f.from; ++at[q]) t.one(q, text[at[q]]);
          // a chain of right ids; a tree has a wrong one beside its first
          ids[i].push_back(text[at[q]]);
          if (f.trees) parent[i].push_back(0);
          for (uint32_t k = 1; k < n; ++k) {
            const bool beside = f.trees && n > 2 && k == 1;
            const uint32_t depth = uint32_t(ids[i].size()) - (f.trees && n > 2 && k > 1 ? 1 : 0);
            ids[i].push_back(beside ? text[at[q] + 1] ^ 1 : text[at[q] + depth]);
            if (f.trees) parent[i].push_back(uint8_t(k < 3 && n > 2 ? 0 : k - 1));
          }
          runs.push_back({q, ids[i], parent[i]});
          asked.push_back(q);
        }
        const std::span<const uint32_t> got =
            t.cards().verify(l, runs, read ? std::span<const uint32_t>(asked) : std::span<const uint32_t>{});
        const Ids next(got.begin(), got.end());
        std::vector<mqb::berghain::Keep> keeps;
        std::vector<std::array<uint8_t, 1>> path(m);
        for (uint32_t i = 0, index = 0; i < m; ++i) {
          const uint32_t q = first + i, n = uint32_t(ids[i].size());
          const bool wide = f.trees && n > 2;
          for (uint32_t k = 0; k < n; ++k, ++index) {
            if (wide && k == 1) continue;
            const uint32_t depth = at[q] + k - (wide && k > 1 ? 1 : 0);
            bool same = next[index] == text[depth + 1];
            if (read && depth < rows.size()) {
              const mqb::berghain::Row best = t.cards().row(index);
              const Ids top(best.ids.begin(), best.ids.end());
              const std::vector<float> at_top(best.logits.begin(), best.logits.end());
              t.cards().read_row(index, row);
              picks += !best_of({top, at_top}, row);
              bits += std::memcmp(row.data(), rows[depth].data(), row.size() * sizeof(float)) == 0;
              same = free ? row[next[index]] - row[text[depth + 1]] <= kNear
                          : same && std::memcmp(row.data(), rows[depth].data(), row.size() * sizeof(float)) == 0;
            } else if (free) {
              continue;   // an id alone does not say how near the text's was
            }
            ++seen;
            if (same) continue;
            if (wrong++ == 0)
              std::printf("  request %u of %u, row %u of %u at position %u: id %u, the step's %u%s\n", i, m, k, n,
                          chat.pos + depth, next[index], text[depth + 1], read ? "" : " (no row read)");
          }
          const uint32_t kept = n > 1 ? 1 : 0;   // a right row behind the pending id's
          path[i] = {uint8_t(wide ? 2 : 1)};
          at[q] += kept + 1;
          keeps.push_back({q, kept, text[at[q]], f.trees && kept ? std::span<const uint8_t>(path[i]) : std::span<const uint8_t>{}});
        }
        t.keep(keeps);
      }
      first += m;
    }
    std::printf("%-58s %u of %u rows%s%s\n", name.c_str(), seen - wrong, seen,
                free ? std::format(", {} of them the one-row step's bit for bit", bits).c_str() : "",
                picks ? std::format("; {} rows' best ids are not the whole row's  FAIL", picks).c_str() : "");
    std::fflush(stdout);
    bad += wrong + picks;
  }
  // what the lists kept last goes on with the text
  for (uint32_t q = 0; q < R; ++q) {
    if (free || at[q] + 5 >= text.size()) continue;
    same("E: one row at a time behind them", t.write(q, text[at[q]], 4), {text.begin() + at[q], text.end()});
  }
  CHECK_EQ(bad, 0u);
}

// K: behind every list of one request's own rows, for each number of rows it keeps: the next rows, one at a time, have the
// same logits bit for bit whether the rows it did not keep held right ids or wrong ones, and they are the plain steps'
// (with --free: the text's id within kNear).
void kept(Run& t, const Ids& text, const std::vector<std::vector<float>>& rows, const Run::Chat& chat, bool free) {
  constexpr uint32_t kBehind = 6;
  const auto& all = t.cards().facts().lists;
  uint32_t bad = 0;
  for (uint32_t l = 0; l < all.size(); ++l) {
    const mqb::berghain::ListFacts& f = all[l];
    if (f.most > 1 || f.trees || f.rows < 2 || chat.pos + 1 < f.from || chat.pos + 2 * f.rows + 8 >= f.until) continue;
    uint32_t seen = 0, bits = 0, wrong = 0;
    for (uint32_t k = 0; k < f.rows; ++k) {
      std::array<std::vector<std::vector<float>>, 2> next;   // behind right ids, behind wrong ones
      for (const uint32_t other : {0u, 1u}) {
        t.load(0, chat);
        t.one(0, text[0]);
        Ids ids;   // the pending id, k that are kept, and the ones that are not
        while (ids.size() < f.rows) ids.push_back(text[1 + ids.size()] ^ (ids.size() > k ? other : 0));
        const std::array<mqb::berghain::Run, 1> run{mqb::berghain::Run{0, ids, {}}};
        const std::array<uint32_t, 1> who{0};
        t.cards().verify(l, run, who);
        const std::array<mqb::berghain::Keep, 1> keep{mqb::berghain::Keep{0, k, text[k + 2], {}}};
        t.keep(keep);
        for (uint32_t i = k + 2; i < k + 2 + kBehind; ++i)
          t.one(0, text[i], &next[other].emplace_back(rows[i].size()), &text[i + 1]);
      }
      for (uint32_t i = 0; i < kBehind; ++i, ++seen) {
        const std::vector<float>&row = next[1][i], &plain = rows[k + 2 + i];
        const uint32_t due = text[k + 3 + i];
        const bool same = row == plain;
        bits += same;
        if (row == next[0][i] && (free ? std::ranges::max(row) - row[due] <= kNear : same)) continue;
        if (wrong++ == 0)
          std::printf("  %u rows, %u kept: the row at position %u has other logits%s\n", f.rows, k + 1, chat.pos + k + 2 + i,
                      row == next[0][i] ? " than the plain step's" : " by the ids that were not kept");
      }
    }
    std::printf("%-58s %u of %u rows the plain step's bit for bit, %u wrong\n",
                std::format("K: behind {} rows of a request, any number kept", f.rows).c_str(), bits, seen, wrong);
    std::fflush(stdout);
    bad += wrong;
  }
  CHECK_EQ(bad, 0u);
}

// F
void memory(Run& t) {
  for (uint32_t r = 0; r < t.card_count(); ++r) {
    const size_t plan = mqb::serve::total(t.plan(r)), own = mqb::serve::total(t.copy().share(r).memory()), held = t.held(r);
    std::printf("F: card %u: %.3f GB planned and %.3f GB left for weights in a second form, %.3f GB by the share's own "
                "count, %.3f GB taken\n", r, plan / 1e9, t.spare(r) / 1e9, own / 1e9, held / 1e9);
    // the card engine and the crossings take a little beside the share, out of what is kept free
    CHECK(held <= plan + t.spare(r) + Run::reserve() / 4);
    CHECK(plan <= held + Run::reserve() / 4);
  }
}

// Whether the first draft of `ours` (the pending id, then the drafts) that is not `alone`'s stands beside it in the request's
// last offer with odds that are equal within kTied. The offer stays the chain.
bool tied(mqb::speculation::SpeculationEngine& d, uint32_t source, uint32_t request, const Ids& ours, const Ids& alone) {
  const auto [mine, theirs] = std::ranges::mismatch(ours, alone);   // ids behind a different one follow from it
  if (mine == ours.begin() || mine == ours.end() || theirs == alone.end()) return false;
  const mqb::draft_tree::DraftTree o = d.offer(source, request, mqb::draft_tree::kMostNodes);
  const auto child = [&](uint32_t parent, uint32_t id) {
    for (uint32_t n = 0; n < o.size(); ++n)
      if (o.parent[n] == parent && o.ids[n] == id) return n;
    return UINT32_MAX;
  };
  uint32_t at = mqb::draft_tree::kRoot;
  for (auto id = ours.begin() + 1; id != mine && at != UINT32_MAX; ++id) at = child(at, *id);
  const uint32_t a = child(at, *mine), b = child(at, *theirs);
  const bool near = a != UINT32_MAX && b != UINT32_MAX && std::abs(o.odds[a] - o.odds[b]) <= kTied * std::max(o.odds[a], o.odds[b]);
  if (a != UINT32_MAX && b != UINT32_MAX)
    std::printf("G: request %u drafts %u at odds %.4f, alone %u, here at %.4f\n", request, *mine, o.odds[a], *theirs, o.odds[b]);
  (void)d.offer(source, request);
  return near;
}

// G
void drafts(Run& t, const std::array<Ids, 2>& prompt, const std::array<Ids, 2>& text, const Run::Chat& chat, bool ties) {
  constexpr double kLeastKept = 0.5;   // drafts a round: a drafter that reads wrong rows keeps next to none
  mqb::speculation::SpeculationEngine& d = t.copy().drafters();
  const uint32_t source = t.source(), n = kText - 1;
  std::map<std::pair<uint32_t, uint32_t>, Ids> alone;   // by position and depth: what the first text's request drafted alone
  // `second`: request 1 writes the second prompt's text
  const auto write = [&](std::span<const uint32_t> who, const std::string& what, uint32_t most, bool second = false) {
    const auto text_of = [&](uint32_t q) -> const Ids& { return text[second && q == 1]; };
    std::vector<uint32_t> at(t.requests(), 0);
    uint64_t rounds = 0, kept = 0, given = 0, single = 0, held = 0, even = 0;   // even: ties that fell the other way
    const bool at_seam = std::ranges::any_of(who, [&](uint32_t q) { return t.cards().room(q) == 1; });
    for (;;) {
      std::vector<mqb::speculation::Ask> asks;
      for (const uint32_t q : who)
        if (at[q] + 1 < n) asks.push_back({.request = q, .pos = t.cards().pos(q), .anchor = text_of(q)[at[q]]});
      if (asks.empty()) break;
      // those furthest behind first, as many as a list takes with a draft each at least; then as deep as one takes them
      std::ranges::stable_sort(asks, {}, &mqb::speculation::Ask::pos);
      uint32_t depth = most;
      // one that has a single row left on its last page steps alone, without a draft
      if (const auto last = std::ranges::find_if(asks, [&](const auto& a) { return t.cards().room(a.request) == 1; }); last != asks.end()) {
        asks = {*last};
        depth = 0, ++single;
      }
      for (; depth > 0; asks.pop_back()) {
        CHECK(!asks.empty());
        const uint32_t m = uint32_t(asks.size());
        std::vector<uint32_t> q;
        for (const mqb::speculation::Ask& a : asks) q.push_back(a.request);
        std::ranges::sort(q);
        while (depth > 0 && t.list(std::vector<uint32_t>(m, depth + 1), q) < 0) --depth;
        if (depth > 0) break;
        depth = 1;
      }
      const uint32_t m = uint32_t(asks.size());
      std::ranges::sort(asks, {}, &mqb::speculation::Ask::request);
      for (mqb::speculation::Ask& a : asks) a.depth = depth;
      if (depth > 0) d.draft(source, asks);
      std::vector<Ids> ids;
      for (const mqb::speculation::Ask& a : asks) {
        const mqb::draft_tree::DraftTree o = depth > 0 ? d.offer(source, a.request) : mqb::draft_tree::DraftTree{};
        ids.push_back(join({&a.anchor, 1}, o.ids));
        given += o.ids.size();
        if (depth == 0 || (second && a.request == 1)) continue;
        // a tie before it, or rounds of other depths, lead where the one alone never stood
        if (who.size() > 1 && !alone.contains({a.pos, depth})) continue;
        const auto [first_time, fresh] = alone.try_emplace({a.pos, depth}, ids.back());
        if (fresh) continue;
        ++held;
        if (ids.back() == first_time->second) continue;
        if (ties && who.size() > 1 && tied(d, source, a.request, ids.back(), first_time->second)) ++even;
        else
          same(std::format("G: request {}'s {} drafts at position {}, alone", a.request, depth, a.pos).c_str(), ids.back(), first_time->second);
      }
      std::vector<mqb::berghain::Run> runs;
      for (uint32_t i = 0; i < m; ++i) runs.push_back({asks[i].request, ids[i], {}});
      const Ids next = t.step(runs);
      std::vector<mqb::berghain::Keep> keeps;
      for (uint32_t i = 0, row = 0; i < m; row += uint32_t(ids[i].size()), ++i) {
        const uint32_t q = asks[i].request;
        uint32_t k = 0;
        while (k + 1 < ids[i].size() && next[row + k] == ids[i][k + 1]) ++k;
        if (depth > 0) d.checked(source, q, first(uint32_t(ids[i].size()) - 1), first(k));
        for (uint32_t j = 0; j <= k && at[q] + 1 < n; ++j)
          if (next[row + j] != text_of(q)[++at[q]]) {
            std::printf("%s: request %u, id %u of its text: %u and %u\n", what.c_str(), q, at[q],
                        next[row + j], text_of(q)[at[q]]);
            std::exit(1);
          }
        keeps.push_back({q, k, next[row + k], {}});
        kept += k, ++rounds;
      }
      t.keep(keeps);
    }
    std::printf("%-58s %u ids each, %.2f of %.1f drafts kept a round, %llu of %llu drafts held against those alone%s%s\n",
                what.c_str(), n, double(kept) / double(rounds), double(given) / double(rounds),
                static_cast<unsigned long long>(held), static_cast<unsigned long long>(rounds),
                even ? std::format(", {} of them ties that fell the other way", even).c_str() : "",
                single ? std::format("; {} steps on a page's last row, without a draft", single).c_str() : "");
    std::fflush(stdout);
    CHECK(single > 0 || !at_seam);
    CHECK(held > 0 || who.size() == 1);
    CHECK(double(kept) >= kLeastKept * double(rounds));
  };
  const std::array<uint32_t, 1> one{0};
  const uint32_t most = t.ask().draft_most;
  CHECK_EQ(t.prompt(0, prompt[0]), text[0][0]);
  write(one, "G: one request with its drafter", most);
  t.load(0, chat);
  write(one, "G: the same from the chat in host memory", most);
  for (const uint32_t depth : {3u, 1u}) {
    if (depth >= most) continue;
    t.load(0, chat);
    write(one, std::format("G: one request, {} drafts a round", depth), depth);
  }
  t.load(0, chat);
  CHECK_EQ(t.prompt(1, prompt[1]), text[1][0]);
  write(std::array<uint32_t, 2>{0, 1}, "G: the two prompts together", most, true);
  std::vector<uint32_t> all;
  for (uint32_t q = 0; q < t.requests(); ++q) t.load(q, chat), all.push_back(q);
  write(all, "G: every request at once", most);
}

// B: a prompt for every place, as many in one call as it takes, parts of the two prompts, no two alike. `points`: parts
// of the longer one with a snapshot point in each, from whose state and K/V another request then reads the rest; else in each call's last alone.
void together(Run& t, const std::array<Ids, 2>& prompt, bool points, bool by_chunk) {
  constexpr std::array<uint32_t, 8> kShort{17, 40, 9, 63, 90, 33, 5, 64}, kLong{211, 90, 130, 70, 193, 100, 129, 256};
  constexpr uint32_t kBehind = 6, kLast = 90;
  const uint32_t R = t.requests();
  const uint32_t most = std::min(R, t.copy().prompt().facts().requests), grid = t.copy().prompt().facts().grid;
  std::vector<Ids> ids(R), alone(R);
  std::vector<uint32_t> point(R, 0);   // 0: none
  std::vector<std::vector<uint8_t>> state(R), kv(R);
  for (uint32_t q = 0; q < R; ++q) {
    const bool last = (q + 1) % most == 0 || q + 1 == R;
    const Ids& p = points ? *std::ranges::max_element(prompt, {}, &Ids::size) : prompt[q % 2];
    const uint32_t from = std::min((points ? 17 * q : 3 * (q / 2)) + 1, uint32_t(p.size()) / 2);
    const uint32_t n = points ? kLong[q % kLong.size()] : last ? kLast : kShort[q % kShort.size()];
    ids[q].assign(p.begin() + from, p.begin() + std::min(from + n + q / uint32_t(kLong.size()), uint32_t(p.size())));
    if (last || points) point[q] = uint32_t(ids[q].size() - 1) / grid * grid;
    alone[q] = t.write(0, t.prompt(0, ids[q]), kBehind);
  }
  std::vector<mqb::prefill::Run> runs;
  for (uint32_t q = 0; q < R; ++q) {
    t.reset(q);
    runs.push_back({.request = q, .ids = ids[q], .last = true});
    if (point[q] != 0) runs.back().snaps = {&point[q], 1};
  }
  uint32_t wrong = 0, other = 0, seen = 0;
  std::vector<float> row(t.cards().facts().vocab);
  const auto hold = [&](const char* where, uint32_t q, uint32_t i, uint32_t id) {
    const uint32_t due = alone[q][i];
    ++seen, other += id != due;
    if (row[id] - row[due] <= kNear) return;
    ++wrong;
    std::printf("B: request %u, a prompt of %zu ids%s %u: id %u is %u, alone %u, %.2f logits below it%s\n", q,
                ids[q].size(), where, point[q], i, id, due, double(row[id] - row[due]), by_chunk ? "" : "  FAIL");
  };
  const auto head = [&](const char* where, uint32_t q, uint32_t request) {
    const uint32_t id = t.head(request);
    t.conductor().read_head(request, row.data(), row.size());
    hold(where, q, 0, id);
    t.cards().set_pending(request, alone[q][0]);
  };
  const auto behind = [&](const char* where, uint32_t q, uint32_t request) {
    for (uint32_t i = 1; i < kBehind; ++i) hold(where, q, i, t.one(request, alone[q][i - 1], &row, &alone[q][i]));
  };
  for (uint32_t from = 0; from < R; from += most) {
    const uint32_t end = std::min(R, from + most);
    t.read(std::span(runs).subspan(from, end - from), [&](uint32_t q, uint32_t at) {
      CHECK_EQ(at, point.at(q));
      state[q].resize(t.conductor().state_bytes());
      kv[q].resize(t.conductor().kv_bytes(at));
      t.conductor().save_snapshot(q, at, state[q].data());
      t.conductor().save_kv(q, 0, at, kv[q].data());
    });
    for (uint32_t q = from; q < end; ++q) head(", its point at", q, q);   // every head behind the call, as the rounds ask
    for (uint32_t q = from; q < end; ++q) behind(", its point at", q, q);
  }
  t.conductor().copier().save_wait();
  for (uint32_t q = 0; q < R; ++q) t.reset(q);
  for (uint32_t q = 0; q < R; ++q) {   // taken up at its point by the place next to its own
    if (point[q] == 0) continue;
    CHECK(!state[q].empty());
    const uint32_t r = (q + 1) % R;
    CHECK(t.conductor().take_pages(r, uint32_t(ids[q].size()) + kBehind));
    t.conductor().load_kv(r, 0, point[q], kv[q].data());
    t.conductor().load_state(r, state[q].data(), point[q]);
    const mqb::prefill::Run rest{.request = r, .ids = std::span(ids[q]).subspan(point[q]), .last = true};
    t.read({&rest, 1});
    head(", read from its point at", q, r);
    behind(", read from its point at", q, r);
    t.reset(r);
  }
  std::printf("%-58s %u rows, %u with another id at the top, %u of them wrong\n",
              std::format("B: {} prompts, {} in one call{}", R, most, points ? ", a point in each" : "").c_str(), seen, other,
              wrong);
  std::fflush(stdout);
  CHECK(wrong == 0 || by_chunk);
}

// H: eight prompts in one call that fill its first chunk but for a few rows, a short prompt last in it, the first one
// going on behind rows read before. Each says what it says alone, and alone again after the call the same logits bit for
// bit: the call left nothing in memory that other requests read.
constexpr std::array<uint32_t, 8> kRows{2335, 28, 27, 23, 25, 314, 4986, 31};
void full(Run& t, const std::array<Ids, 2>& prompt) {
  constexpr uint32_t kBefore = 2306;
  const Ids& longer = prompt[prompt[1].size() > prompt[0].size()];
  if (const uint32_t most = std::min(t.requests(), t.copy().prompt().facts().requests); most < kRows.size()) {
    std::printf("H: a call takes %u prompts: no such call\n", most);
    return;
  }
  std::vector<Ids> ids;
  for (uint32_t q = 0; q < kRows.size(); ++q) {   // no two begin alike; a text that ends begins again
    ids.emplace_back(kRows[q]);
    for (uint32_t i = 0; i < kRows[q]; ++i) ids[q][i] = longer[(q + i) % longer.size()];
  }
  const size_t vocab = t.cards().facts().vocab;
  const auto alone = [&](uint32_t q) {
    std::vector<float> row(vocab);
    t.prompt(q, ids[q]);
    t.conductor().read_head(q, row.data(), row.size());
    t.reset(q);
    return row;
  };
  std::vector<std::vector<float>> want;
  for (uint32_t q = 0; q < kRows.size(); ++q) want.push_back(alone(q));
  uint32_t wrong = 0, apart = 0;
  const std::span<const uint32_t> first(ids[0]);
  const mqb::prefill::Run before{.request = 0, .ids = first.first(kBefore), .reach = uint32_t(first.size())};
  t.read({&before, 1});
  std::vector<mqb::prefill::Run> runs;
  for (uint32_t q = 0; q < kRows.size(); ++q)
    runs.push_back({.request = q, .ids = q ? std::span<const uint32_t>(ids[q]) : first.subspan(kBefore), .last = true});
  t.read(runs);
  for (uint32_t q = 0; q < kRows.size(); ++q) {
    std::vector<float> row(vocab);
    const uint32_t id = t.head(q), due = uint32_t(std::ranges::max_element(want[q]) - want[q].begin());
    t.conductor().read_head(q, row.data(), row.size());
    if (row[id] - row[due] <= kNear) continue;
    ++wrong;
    std::printf("H: request %u, %zu ids: id %u, alone %u, %.2f logits below it  FAIL\n", q, ids[q].size(), id, due,
                double(row[id] - row[due]));
  }
  for (uint32_t q = 0; q < kRows.size(); ++q) t.reset(q);
  for (uint32_t q = 0; q < kRows.size(); ++q) {
    const std::vector<float> row = alone(q);
    if (std::memcmp(row.data(), want[q].data(), vocab * sizeof(float)) == 0) continue;
    ++apart;
    std::printf("H: request %u, %zu ids: alone after the call its logits are others than before it  FAIL\n", q, ids[q].size());
  }
  std::printf("%-58s %u wrong, %u others after it\n", "H: eight prompts that fill a chunk", wrong, apart);
  std::fflush(stdout);
  CHECK_EQ(wrong + apart, 0u);
}

// W
void wide(Run& t, const Ids& text) {
  const uint32_t rows = t.ask().chunk_rows;
  if (rows <= kNarrow) std::printf("SKIP: the copy's chunks hold %u rows, no more than %u\n", rows, kNarrow), std::exit(77);
  Ids ids(2 * size_t(rows));
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = text[i % text.size()];   // a text that ends begins again
  const auto read = [&](uint32_t calls, std::vector<float>& head) {
    t.reset(0);
    for (uint32_t from = 0; from < ids.size(); from += calls) {
      const uint32_t n = std::min(calls, uint32_t(ids.size()) - from);
      const mqb::prefill::Run run{.request = 0, .ids = std::span(ids).subspan(from, n), .last = from + n == ids.size(),
                                 .reach = uint32_t(ids.size())};
      t.read({&run, 1});
    }
    t.head(0);
    head.resize(t.cards().facts().vocab);
    t.conductor().read_head(0, head.data(), head.size());
    return t.save(0);
  };
  std::vector<float> one, many;
  const Run::Chat a = read(uint32_t(ids.size()), one), b = read(kNarrow, many);
  const bool logits = std::memcmp(one.data(), many.data(), one.size() * sizeof(float)) == 0;
  std::printf("W: %zu ids in chunks of %u rows and in calls of %u: state %s, K/V %s, logits %s\n", ids.size(), rows, kNarrow,
              a.state == b.state ? "alike" : "APART", a.kv == b.kv ? "alike" : "APART", logits ? "alike" : "APART");
  CHECK(a.state == b.state && a.kv == b.kv && logits);
}

void points(Run& t, const Ids& text, uint32_t positions) {
  const mqb::prefill::Facts& f = t.copy().prompt().facts();
  const uint32_t grid = f.grid, n = std::min(f.most_rows, positions - 1) - grid / 8 - 1;
  Ids ids(n);
  for (uint32_t i = 0; i < n; ++i) ids[i] = text[i % text.size()];   // a text that ends begins again
  Ids at{n / 4 / grid * grid, (n - 1) / f.block * f.block, (n - grid / 8) / grid * grid};
  std::ranges::sort(at);
  at.erase(std::ranges::unique(at).begin(), at.end());
  std::erase(at, 0u);
  CHECK(!at.empty());
  const auto read = [&](uint32_t to, std::span<const uint32_t> snaps, const std::function<void(uint32_t, uint32_t)>& stored) {
    t.reset(0);
    const mqb::prefill::Run run{.request = 0, .ids = std::span(ids).first(to), .last = to == n, .snaps = snaps, .reach = to};
    t.read({&run, 1}, stored);
  };
  uint32_t first_id = 0;   // the last head's
  const auto logits = [&] {
    std::vector<float> row(t.cards().facts().vocab);
    first_id = t.head(0);
    t.conductor().read_head(0, row.data(), row.size());
    return row;
  };
  read(n, {}, {});
  const std::vector<float> plain = logits();
  std::map<uint32_t, Run::Chat> kept;
  read(n, at, [&](uint32_t, uint32_t p) {
    Run::Chat& c = kept[p];
    c.state.resize(t.conductor().state_bytes()), c.kv.resize(t.conductor().kv_bytes(p));
    t.conductor().save_snapshot(0, p, c.state.data());
    t.conductor().save_kv(0, 0, p, c.kv.data());
  });
  const uint32_t walks = uint32_t(t.copy().prompt().last_plan().walks.size());
  const std::vector<float> through = logits();
  t.conductor().copier().save_wait();
  CHECK_EQ(kept.size(), at.size());
  bool alike = std::memcmp(plain.data(), through.data(), plain.size() * sizeof(float)) == 0;
  std::printf("S: %u ids in %u walk%s, logits %s\n", n, walks, walks == 1 ? "" : "s", alike ? "alike" : "APART");
  struct Next {
    std::vector<float> logits;
    Ids drafts;
    bool operator==(const Next&) const = default;
  };
  const auto next = [&](const Run::Chat& from, uint32_t p) {   // the rows behind the point, read from its state
    t.load(0, from);
    const mqb::prefill::Run run{.request = 0, .ids = std::span(ids).subspan(p, std::min(n - p, 2 * grid)), .last = true};
    t.read({&run, 1});
    Next o{.logits = logits(), .drafts = {}};
    if (t.drafts()) {
      const mqb::speculation::Ask ask{.request = 0, .pos = t.cards().pos(0), .anchor = first_id, .depth = std::min(4u, t.ask().draft_most)};
      t.copy().drafters().draft(t.source(), {&ask, 1});
      const mqb::draft_tree::DraftTree tree = t.copy().drafters().offer(t.source(), 0);
      o.drafts.assign(tree.ids.begin(), tree.ids.end());
    }
    return o;
  };
  for (const uint32_t p : at) {
    read(p, {}, {});
    const Run::Chat ended = t.save(0);
    kept[p].pos = p;
    const Next through_it = next(kept[p], p), behind_end = next(ended, p);
    const bool kv = kept[p].kv == ended.kv, rows = through_it.logits == behind_end.logits, drafts = through_it.drafts == behind_end.drafts;
    // the bytes of a state may differ where nothing reads them: a drafter's window before the prompt's first row
    const std::vector<uint8_t>&a = kept[p].state, &b = ended.state;
    size_t other = 0;
    for (size_t i = 0; i < ended.kv.size(); ++i) other += kept[p].kv[i] != ended.kv[i];
    size_t apart = 0, lo = a.size(), hi = 0;
    for (size_t i = 0; i < a.size(); ++i)
      if (a[i] != b[i]) ++apart, lo = std::min(lo, i), hi = i;
    std::printf("S: the point %u: K/V %s, the rows behind it %s, the drafts %s, %s\n", p,
                kv ? "alike" : std::format("APART in {} of {} bytes", other, ended.kv.size()).c_str(),
                rows ? "alike" : "APART", drafts ? "alike" : "APART",
                apart == 0 ? "the state's bytes alike"
                           : std::format("{} of the state's {} bytes apart, from {} to {}", apart, a.size(), lo, hi).c_str());
    alike = alike && kv && rows && drafts;
  }
  CHECK(alike);
}

// --sums
void sums(Run& t, const Ids& text, std::span<const uint32_t> lengths) {
  const auto sum = [](std::span<const std::byte> bytes) {   // FNV-1a over 8 bytes at a time
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < bytes.size(); i += 8) {
      uint64_t w = 0;
      std::memcpy(&w, bytes.data() + i, std::min<size_t>(8, bytes.size() - i));
      h = (h ^ w) * 1099511628211ull;
      h ^= h >> 32;
    }
    return h;
  };
  for (const uint32_t n : lengths) {
    Ids ids(n);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = text[i % text.size()];
    t.reset(0);
    const mqb::prefill::Run run{.request = 0, .ids = ids, .last = true, .reach = n};
    t.read({&run, 1});
    t.head(0);
    std::vector<float> head(t.cards().facts().vocab);
    t.conductor().read_head(0, head.data(), head.size());
    const Run::Chat c = t.save(0);
    std::printf("sums: %u ids: state %016llx, K/V %016llx, logits %016llx\n", n,
                (unsigned long long)sum(std::as_bytes(std::span(c.state))), (unsigned long long)sum(std::as_bytes(std::span(c.kv))),
                (unsigned long long)sum(std::as_bytes(std::span(head))));
  }
}
}  // namespace

int main(int argc, char** argv) {
  std::string expect;
  std::vector<uint32_t> lengths;
  bool by_chunk = false, only_kept = false, only_lists = false, only_wide = false, tied_drafts = false;
  uint32_t positions = 0;   // --points
  const Args args(argc, argv, [&](int& i) {
    if (std::string(argv[i]) == "--by-chunk") return by_chunk = true;
    if (std::string(argv[i]) == "--kept") return only_kept = true;
    if (std::string(argv[i]) == "--lists") return only_lists = true;
    if (std::string(argv[i]) == "--wide") return only_wide = true;
    if (std::string(argv[i]) == "--tied-drafts") return tied_drafts = true;
    if (std::string(argv[i]) == "--points" && i + 1 < argc) return (positions = uint32_t(std::stoul(argv[++i]))) != 0;
    if (std::string(argv[i]) == "--sums" && i + 1 < argc) {
      for (const char* at = argv[++i]; *at;) {
        char* end = nullptr;
        lengths.push_back(uint32_t(std::strtoul(at, &end, 10)));
        CHECK(lengths.back() != 0 && (*end == ',' || *end == 0));
        at = *end ? end + 1 : end;
      }
      return true;
    }
    if (std::string(argv[i]) != "--expect" || i + 1 >= argc) return false;
    expect = argv[++i];
    return true;
  });
  CHECK_EQ(args.files.size(), size_t(3));
  CHECK(args.free || !by_chunk);
  const std::array<Ids, 2> prompt{read_ids(args.files[1]), read_ids(args.files[2])};
  if (!lengths.empty()) {
    Run t(args, std::ranges::max(lengths) + 1, 1);
    return sums(t, prompt[1], lengths), 0;
  }
  if (only_wide) {
    Run t(args, 2 * args.chunk + 1, 1);
    return wide(t, prompt[1]), 0;
  }
  if (positions != 0) {
    Run t(args, positions, 1);
    return points(t, prompt[1], positions), 0;
  }
  Run t(args, uint32_t(std::max({prompt[0].size(), prompt[1].size(), size_t(std::ranges::max(kRows))})) + 2 * kText, 2);

  // A
  std::array<Ids, 2> text;
  for (uint32_t q = 0; q < 2; ++q) text[q] = t.write(q, t.prompt(q, prompt[q]), kText);
  if (!expect.empty()) same("A: the ids expected", text[0], read_ids(expect));
  std::string line;
  for (const uint32_t id : text[0]) line += std::to_string(id) + " ";
  std::printf("A: %s\n", line.c_str());
  {
    t.reset(0);
    const uint32_t cut = uint32_t(prompt[0].size() / 2 / 64 * 64);
    const std::span<const uint32_t> all(prompt[0]);
    if (cut != 0) {
      const mqb::prefill::Run first{.request = 0, .ids = all.first(cut), .reach = uint32_t(all.size())};
      t.read({&first, 1});
    }
    const mqb::prefill::Run rest{.request = 0, .ids = all.subspan(cut), .last = true};
    t.read({&rest, 1});
    const Ids again = t.write(0, t.head(0), 16);
    if (!args.free) same("A: the first prompt in two calls", again, text[0]);
  }

  // E and F, on whatever lists
  const auto every = [&] {
    CHECK_EQ(t.prompt(0, prompt[0]), text[0][0]);
    const Run::Chat chat = t.save(0);
    CHECK_EQ(t.prompt(1, prompt[0]), text[0][0]);
    const Run::Chat twin = t.save(1);
    std::printf("A: read again in another request's pages: state %s, K/V %s\n", twin.state == chat.state ? "alike" : "APART",
                twin.kv == chat.kv ? "alike" : "APART");
    CHECK(twin.state == chat.state && twin.kv == chat.kv);
    std::vector<std::vector<float>> rows(kText - 1);
    for (uint32_t i = 0; i + 1 < kText; ++i) {
      const uint32_t id = t.one(0, text[0][i], &rows[i], &text[0][i + 1]);
      CHECK(id == text[0][i + 1] || (args.free && rows[i][id] - rows[i][text[0][i + 1]] <= kNear));
    }
    const uint32_t bad = only_kept ? 0 : plain(t, text[0], chat, args.free);
    if (!only_lists) kept(t, text[0], rows, chat, args.free);
    if (only_kept) return void(std::printf("family_copy_test ok\n"));
    lists(t, text[0], rows, chat, args.free);
    memory(t);
    if (t.drafts() && !args.free) drafts(t, prompt, text, chat, tied_drafts);
    CHECK_EQ(bad, 0u);
    std::printf("family_copy_test ok\n");
  };

  if (only_kept || only_lists) return every(), 0;

  // B
  for (const bool points : {false, true}) together(t, prompt, points, by_chunk);
  full(t, prompt);
  if (args.free) return every(), 0;
  std::array<uint32_t, 2> at{};   // the ids of its text each request has as its rows; the next one is pending
  t.reset(0), t.reset(1);
  const std::array<mqb::prefill::Run, 2> both{mqb::prefill::Run{.request = 0, .ids = prompt[0], .last = true},
                                     mqb::prefill::Run{.request = 1, .ids = prompt[1], .last = true}};
  t.read(both);
  for (uint32_t q = 0; q < 2; ++q) same("B: both prompts in one call, the first id", {t.head(q)}, text[q]);

  // C
  const auto shared = [&](uint32_t right0, uint32_t right1, bool wrong) {
    const std::array<uint32_t, 2> right{right0, right1};
    std::array<Ids, 2> ids;
    std::vector<mqb::berghain::Run> runs;
    for (uint32_t q = 0; q < 2; ++q) {   // the pending id, `right` ids of the text, a wrong one
      ids[q] = Ids(text[q].begin() + at[q], text[q].begin() + at[q] + 1 + right[q]);
      if (wrong) ids[q].push_back(text[q][at[q] + 1 + right[q]] ^ 1);
      runs.push_back({q, ids[q], {}});
    }
    const Ids next = t.step(runs);
    std::vector<mqb::berghain::Keep> keeps;
    for (uint32_t q = 0, row = 0; q < 2; row += uint32_t(ids[q].size()), ++q) {
      const Ids seen(next.begin() + row, next.begin() + row + right[q] + 1);
      if (!std::ranges::equal(seen, std::span(text[q]).subspan(at[q] + 1, right[q] + 1)))
        same("C: two requests in one list", seen, {text[q].begin() + at[q] + 1, text[q].end()});
      at[q] += right[q] + 1;
      keeps.push_back({q, right[q], text[q][at[q]], {}});
    }
    t.keep(keeps);
  };
  // each has a pending and a wrong row beside its right ones, as many of them as the copy has a list for; where a request
  // brings one row, the pending ids alone
  const std::array<uint32_t, 2> who{0, 1};
  const auto fits = [&](uint32_t a, uint32_t b) { return t.list(std::array<uint32_t, 2>{a, b}, who) >= 0; };
  const auto share = [&](uint32_t a, uint32_t b) {
    while (b > 0 && !fits(a + 2, b + 2)) --b;
    if (fits(a + 2, b + 2)) shared(a, b, true);
    else if (fits(1, 1)) shared(0, 0, false);
  };
  for (const auto& [a, b] : {std::pair{0u, 0u}, {1u, 0u}, {2u, 3u}, {0u, 2u}, {3u, 1u}}) share(a, b);
  std::printf("%-58s to ids %u and %u\n", "C: two requests in one list", at[0], at[1]);
  // each alone behind it, the rows it kept its state
  for (uint32_t q = 0; q < 2; ++q) {
    const Ids more = t.write(q, text[q][at[q]], 4);
    same("C: one row at a time behind it", more, {text[q].begin() + at[q], text[q].end()});
    at[q] += 3;
  }

  // D
  share(2, 1);
  const Ids whole = join(prompt[0], text[0]);
  const uint32_t from = uint32_t(prompt[0].size()) + at[0], end = uint32_t(whole.size()) - 8;
  CHECK_EQ(t.conductor().pos(0), from);
  const uint32_t snap = (end - 8) / 64 * 64;   // the grid point before the end
  CHECK(snap > from);
  std::vector<uint8_t> state(t.conductor().state_bytes()), kv(t.conductor().kv_bytes(snap));
  uint32_t stored = 0;
  const mqb::prefill::Run next{.request = 0, .ids = std::span(whole).subspan(from, end - from), .last = true,
                      .snaps = {&snap, 1}};
  t.read({&next, 1}, [&](uint32_t request, uint32_t p) {
    CHECK_EQ(request, 0u);
    CHECK_EQ(p, snap);
    t.conductor().save_snapshot(0, p, state.data());
    t.conductor().save_kv(0, 0, p, kv.data());
    ++stored;
  });
  CHECK_EQ(stored, 1u);
  const Ids tail(whole.end() - 8, whole.end()), said = t.write(0, t.head(0), 8);
  std::printf("%-58s %zu of 8 ids\n", "D: the next rows as a prompt behind a shared step",
              size_t(std::ranges::mismatch(said, tail).in1 - said.begin()));
  CHECK_EQ(said[0], tail[0]);
  t.conductor().copier().save_wait();
  t.reset(1);
  CHECK(t.conductor().take_pages(1, end));
  t.conductor().load_kv(1, 0, snap, kv.data());
  t.conductor().load_state(1, state.data(), snap);
  const mqb::prefill::Run rest{.request = 1, .ids = std::span(whole).subspan(snap, end - snap), .last = true};
  t.read({&rest, 1});
  same("D: another request from the point's state", t.write(1, t.head(1), 8), said);

  every();
}
