// host: the batched draft's row packing and tables (mqb/speculation/dflash/dflash_rows.h).
//
//   1. pack_rows: blocks first fit into 8-row blocks in run order, never across an 8-row edge; the list is the first
//      whose rows hold the blocks used and whose slots hold the runs (four requests at K 3 take the 16-row list, not
//      the 32-row one; without a 16-row list the 32-row one; eight blocks the 32- or 64-row list over eight slots).
//      every_list_rows: the lists over every request - past eight requests the 64-row one, which takes sixteen requests
//      at K 3 and refuses blocks past eight 8-row blocks (each session group then has its own list).
//   2. fill_seqs_table / fill_proj_table: the words the SEQS kernels read, and their refusals (a block outside the
//      list, twice, two blocks on a row, K not rows - 1, a draft block across an 8-row edge).
//   3. A mock drafter over the table - row-wise steps and a block-aware step that reads a block's rows from its first
//      row on, as the DPAS attention part does - gives every request's rows the same values packed beside others as
//      drafted alone in the 8-row list, at every list and every mix of K; sixteen requests in the one 64-row list also as
//      in the two groups' 32-row lists.
//   4. A mock rows projection: one table-driven pass a group writes each session's ring the same as each session's
//      own projection of its committed rows.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "kernels/drafter/kernels.h"
#include "kernels/drafter/dims.h"
#include "mqb/speculation/dflash/dflash_rows.h"

namespace rd = mqb::speculation::dflash;

namespace {

bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// a run: its request, K, its anchor's position and the anchor
struct Run {
  uint32_t slot, k, pos, anchor;
};

uint32_t mix(uint32_t a, uint32_t b) { return (a ^ (b + 0x9E3779B9u + (a << 6) + (a >> 2))) * 2654435761u; }

// The mock drafter: a row's input from its block's request, anchor and position (the prep), a row-wise step, then the
// block-aware step - row r sums its block's rows from the block's first row to r (causal within the block, as the
// part reads them) - and another row-wise step. Unused rows (0xFFFFFFFF) stay 0.
std::vector<uint32_t> mock_draft(const std::vector<uint32_t>& t, uint32_t M, uint32_t slots) {
  std::vector<uint32_t> x(M, 0);
  for (uint32_t r = 0; r < M; ++r) {
    const uint32_t z = t[r];
    if (z == 0xFFFFFFFFu) continue;
    CHECK(z < slots);
    const uint32_t* f = &t[M + 8 * z];
    CHECK(r >= f[0] && r < f[0] + f[1]);
    x[r] = mix(mix(f[4], f[2] + (r - f[0])), f[3]);
  }
  std::vector<uint32_t> y(M, 0);
  for (uint32_t r = 0; r < M; ++r) {
    const uint32_t z = t[r];
    if (z == 0xFFFFFFFFu) continue;
    const uint32_t row0 = t[M + 8 * z];
    CHECK(row0 / kernels::drafter::kM == r / kernels::drafter::kM);   // the part reads the block from the 8-row block that holds its first row
    uint32_t s = 0;
    for (uint32_t i = row0; i <= r; ++i) s = mix(s, x[i] * 3u + 1u);
    y[r] = mix(s, 7u);
  }
  return y;
}

// each run's drafted rows: a pass of `runs` packed by pack_rows over `lists`, the table filled as the drafters fill it
std::vector<std::vector<uint32_t>> draft_pass(const std::vector<Run>& runs, const std::vector<rd::SeqsList>& lists,
                                              uint32_t* rows_out = nullptr) {
  std::vector<uint32_t> need;
  for (const Run& r : runs) need.push_back(r.k + 1);
  const rd::RowsPack p = rd::pack_rows(need, lists);
  CHECK(p.rows != 0);
  uint32_t slots = 0;
  for (const rd::SeqsList& l : lists)
    if (l.rows == p.rows) slots = l.slots;
  std::vector<rd::SeqsBlock> blocks;
  for (size_t i = 0; i < runs.size(); ++i)
    blocks.push_back({runs[i].slot, p.row0[i], runs[i].k + 1, runs[i].pos, runs[i].k, runs[i].anchor, 0.0f, 1, 2});
  std::vector<uint32_t> t(rd::seqs_table_words(p.rows, slots));
  rd::fill_seqs_table(t.data(), p.rows, slots, blocks);
  const std::vector<uint32_t> y = mock_draft(t, p.rows, slots);
  std::vector<std::vector<uint32_t>> out;
  for (size_t i = 0; i < runs.size(); ++i)
    out.emplace_back(y.begin() + p.row0[i], y.begin() + p.row0[i] + runs[i].k + 1);
  if (rows_out) *rows_out = p.rows;
  return out;
}

}  // namespace

int main() {
  const std::vector<rd::SeqsList> four = {{kernels::drafter::kM, kernels::drafter::kSeqs},
      {kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs}, {kernels::drafter::kSeqsRows, kernels::drafter::kSeqs}};
  const std::vector<rd::SeqsList> no16 = {{kernels::drafter::kM, kernels::drafter::kSeqs},
      {kernels::drafter::kSeqsRows, kernels::drafter::kSeqs}};
  const std::vector<rd::SeqsList> every = {{kernels::drafter::kSeqsRows, kernels::drafter::kSeqsWide},
      {kernels::drafter::kSeqsRowsWide, kernels::drafter::kSeqsWide}};
  const std::vector<rd::SeqsList> sixteen = {{kernels::drafter::kSeqsRowsWide, kernels::drafter::kSeqsMost}};   // nine to sixteen requests

  // 1. packing and the list
  {
    const uint32_t k3[] = {4, 4, 4, 4};
    rd::RowsPack p = rd::pack_rows(k3, four);
    CHECK_EQ(p.rows, kernels::drafter::kSeqsRowsHalf);
    CHECK((p.row0 == std::vector<uint32_t>{0, 4, 8, 12}));
    CHECK_EQ(rd::pack_rows(k3, no16).rows, kernels::drafter::kSeqsRows);   // without the 16-row list the 32-row one
    const uint32_t tight[] = {3, 2, 3};                       // 8 rows: the 8-row list, packed tight
    p = rd::pack_rows(tight, four);
    CHECK_EQ(p.rows, kernels::drafter::kM);
    CHECK((p.row0 == std::vector<uint32_t>{0, 3, 5}));
    const uint32_t first_fit[] = {5, 5, 3, 3};   // the 3s go back to the first blocks with room
    p = rd::pack_rows(first_fit, four);
    CHECK_EQ(p.rows, kernels::drafter::kSeqsRowsHalf);
    CHECK((p.row0 == std::vector<uint32_t>{0, 8, 5, 13}));
    const uint32_t three[] = {8, 5, 5};
    CHECK_EQ(rd::pack_rows(three, four).rows, kernels::drafter::kSeqsRows);
    const uint32_t eight_k3[] = {4, 4, 4, 4, 4, 4, 4, 4};
    CHECK_EQ(rd::pack_rows(eight_k3, every).rows, kernels::drafter::kSeqsRows);   // eight at K 3: 32 rows over eight slots
    CHECK_EQ(rd::pack_rows(eight_k3, four).rows, 0u);               // more runs than the lists' slots
    const uint32_t eight_k7[] = {8, 8, 8, 8, 8, 8, 8, 8};
    CHECK_EQ(rd::pack_rows(eight_k7, every).rows, kernels::drafter::kSeqsRowsWide);
    const uint32_t five_k7[] = {8, 8, 8, 8, 8};
    CHECK_EQ(rd::pack_rows(five_k7, four).rows, 0u);   // five blocks: no list of four
    // the lists over every request, by the requests and the scratch's rows
    using Rows = std::vector<uint32_t>;
    CHECK((rd::every_list_rows(4, 32) == Rows{32}));
    CHECK((rd::every_list_rows(8, 64) == Rows{32, 64}));
    CHECK((rd::every_list_rows(8, 32) == Rows{32}));
    CHECK(rd::every_list_rows(8, 8).empty());
    for (const uint32_t n : {9u, 12u, 16u}) {
      CHECK((rd::every_list_rows(n, 64) == Rows{64}));
      CHECK_EQ(kernels::drafter::seqs_blocks(n), kernels::drafter::kSeqsMost);
    }
    // Qwen4-35B-A3B's drafter takes sixteen requests in one pass, Flash-Next's eight
    CHECK(kernels::drafter::one_pass_requests(2048) == kernels::drafter::kSeqsMost &&
        kernels::drafter::one_pass_requests(kernels::drafter::kFlashNextHidden) == kernels::drafter::kSeqsWide);
    CHECK(kernels::drafter::seqs_blocks(4) == kernels::drafter::kSeqs && kernels::drafter::seqs_blocks(5) ==
        kernels::drafter::kSeqsWide && kernels::drafter::seqs_blocks(8) == kernels::drafter::kSeqsWide);
    CHECK_EQ(rd::pack_rows(Rows(16, 4), sixteen).rows, kernels::drafter::kSeqsRowsWide);   // sixteen at K 3: all 64 rows
    CHECK_EQ(rd::pack_rows(Rows(15, 4), sixteen).rows, kernels::drafter::kSeqsRowsWide);
    CHECK_EQ(rd::pack_rows(Rows(2, 4), sixteen).rows, kernels::drafter::kSeqsRowsWide);    // two, one a group: the one list there is
    CHECK_EQ(rd::pack_rows(Rows(8, 8), sixteen).rows, kernels::drafter::kSeqsRowsWide);    // eight at K 7
    CHECK_EQ(rd::pack_rows(Rows(9, 8), sixteen).rows, 0u);                   // nine: a list a group
    CHECK_EQ(rd::pack_rows(Rows(16, 5), sixteen).rows, 0u);                  // sixteen at K 4: an 8-row block each
    Rows deep(16, 4);
    deep[5] = 5;   // one at K 4 among sixteen: a ninth 8-row block
    CHECK_EQ(rd::pack_rows(deep, sixteen).rows, 0u);
    deep.pop_back();
    deep.pop_back();   // fourteen: thirteen at K 3 and the deeper one in eight
    CHECK_EQ(rd::pack_rows(deep, sixteen).rows, kernels::drafter::kSeqsRowsWide);
    CHECK_EQ(rd::pack_rows(Rows(17, 1), sixteen).rows, 0u);
    const uint32_t bad[] = {9};
    CHECK(throws([&] { rd::pack_rows(bad, four); }));
  }

  // 2. the tables
  {
    std::vector<uint32_t> t(rd::seqs_table_words(kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs), 0xABu);
    const rd::SeqsBlock b[] = {{2, 0, 4, 100, 3, 77, 0.5f, 9, 10}, {0, 8, 2, 50, 1, 66, 0.0f, 0, 0}};
    rd::fill_seqs_table(t.data(), kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs, b);
    for (uint32_t r = 0; r < kernels::drafter::kSeqsRowsHalf; ++r)
      CHECK_EQ(t[r], r < 4 ? 2u : r == 8 || r == 9 ? 0u : 0xFFFFFFFFu);
    const uint32_t* f = &t[kernels::drafter::kSeqsRowsHalf + 8 * 2];
    float temp = 0;
    std::memcpy(&temp, &f[5], 4);
    CHECK(f[0] == 0 && f[1] == 4 && f[2] == 100 && f[3] == 3 && f[4] == 77 && temp == 0.5f && f[6] == 9 && f[7] == 10);
    for (uint32_t w = 0; w < 8; ++w) CHECK_EQ(t[kernels::drafter::kSeqsRowsHalf + 8 * 1 + w], 0u);   // no run: zeros
    const rd::SeqsBlock outside[] = {{4, 0, 2, 0, 1, 0, 0.0f, 0, 0}};
    CHECK(throws([&] { rd::fill_seqs_table(t.data(), kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs, outside); }));
    const rd::SeqsBlock twice[] = {{1, 0, 2, 0, 1, 0, 0.0f, 0, 0}, {1, 4, 2, 0, 1, 0, 0.0f, 0, 0}};
    CHECK(throws([&] { rd::fill_seqs_table(t.data(), kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs, twice); }));
    const rd::SeqsBlock overlap[] = {{0, 0, 4, 0, 3, 0, 0.0f, 0, 0}, {1, 3, 2, 0, 1, 0, 0.0f, 0, 0}};
    CHECK(throws([&] { rd::fill_seqs_table(t.data(), kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs, overlap); }));
    const rd::SeqsBlock past[] = {{0, 14, 4, 0, 3, 0, 0.0f, 0, 0}};
    CHECK(throws([&] { rd::fill_seqs_table(t.data(), kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs, past); }));
    const rd::SeqsBlock edge[] = {{0, 6, 4, 0, 3, 0, 0.0f, 0, 0}};   // rows 6..9: across the 8-row edge
    CHECK(throws([&] { rd::fill_seqs_table(t.data(), kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs, edge); }));
    const rd::SeqsBlock k_rows[] = {{0, 0, 4, 0, 2, 0, 0.0f, 0, 0}};
    CHECK(throws([&] { rd::fill_seqs_table(t.data(), kernels::drafter::kSeqsRowsHalf, kernels::drafter::kSeqs, k_rows); }));

    {   // sixteen blocks in 64 rows: 192 words, the last block's at words 184 ..
      CHECK_EQ(rd::seqs_table_words(kernels::drafter::kSeqsRowsWide, kernels::drafter::kSeqsMost), size_t(192));
      std::vector<uint32_t> w(192, 0xABu);
      const rd::SeqsBlock last[] = {{15, 60, 4, 9000, 3, 55, 0.7f, 3, 4}};
      rd::fill_seqs_table(w.data(), kernels::drafter::kSeqsRowsWide, kernels::drafter::kSeqsMost, last);
      for (uint32_t r = 0; r < kernels::drafter::kSeqsRowsWide; ++r) CHECK_EQ(w[r], r < 60 ? 0xFFFFFFFFu : 15u);
      CHECK(w[184] == 60 && w[185] == 4 && w[186] == 9000 && w[187] == 3 && w[188] == 55 && w[190] == 3 && w[191] == 4);
    }

    std::vector<uint32_t> p(rd::seqs_table_words(kernels::drafter::kSeqsRows, kernels::drafter::kSeqs), 0xABu);
    const rd::ProjBlock c[] = {{1, 5, 3, 200}, {3, 12, 1, 40}};   // committed rows may sit across 8-row edges
    rd::fill_proj_table(p.data(), kernels::drafter::kSeqsRows, kernels::drafter::kSeqs, c);
    for (uint32_t r = 0; r < kernels::drafter::kSeqsRows; ++r)
      CHECK_EQ(p[r], r >= 5 && r < 8 ? 1u : r == 12 ? 3u : 0xFFFFFFFFu);
    CHECK(p[kernels::drafter::kSeqsRows + 8] == 5 && p[kernels::drafter::kSeqsRows + 9] == 3 &&
        p[kernels::drafter::kSeqsRows + 10] == 200);
    for (uint32_t w = 3; w < 8; ++w) CHECK_EQ(p[kernels::drafter::kSeqsRows + 8 + w], 0u);
    // eight sessions' table at 32 rows fits the eight-request buffer (kSeqsRowsWide rows of eight blocks)
    CHECK_EQ(rd::proj_blocks(kernels::drafter::kSeqs), kernels::drafter::kSeqs);
    CHECK_EQ(rd::proj_blocks(kernels::drafter::kSeqs + 1), kernels::drafter::kSeqsWide);
    CHECK(rd::seqs_table_words(kernels::drafter::kSeqsRows, rd::proj_blocks(8)) <=
        size_t(kernels::drafter::kSeqsRowsWide + 8 * kernels::drafter::kSeqsWide));
  }

  // 3. every request's drafted rows packed equal its rows alone, at every K mix of up to four requests (and eight over
  // the lists of every slot)
  {
    uint32_t mixes = 0, by_rows[65] = {};
    for (uint32_t n = 2; n <= kernels::drafter::kSeqs; ++n) {
      std::vector<uint32_t> ks(n, 1);
      for (;;) {
        std::vector<Run> runs;
        for (uint32_t i = 0; i < n; ++i) runs.push_back({n - 1 - i, ks[i], 1000 + 37 * i, 500 + i});
        uint32_t rows = 0;
        const auto packed = draft_pass(runs, four, &rows);
        ++by_rows[rows];
        for (size_t i = 0; i < runs.size(); ++i) {
          const Run alone{0, runs[i].k, runs[i].pos, runs[i].anchor};
          CHECK(packed[i] == draft_pass(std::vector<Run>{alone}, four)[0]);
        }
        ++mixes;
        uint32_t i = 0;
        while (i < n && ++ks[i] > kernels::drafter::kM - 1) ks[i++] = 1;
        if (i == n) break;
      }
    }
    std::printf("dflash_rows_test: %u K mixes of 2..4 requests - 8 rows %u, 16 rows %u, 32 rows %u\n", mixes,
                by_rows[8], by_rows[16], by_rows[32]);
    CHECK(by_rows[8] > 0 && by_rows[16] > 0 && by_rows[32] > 0);
    for (const uint32_t k : {1u, 3u, 7u}) {
      std::vector<Run> runs;
      for (uint32_t s = 0; s < kernels::drafter::kSeqsWide; ++s) runs.push_back({7 - s, k, 64 * s, 9 * s});
      const auto packed = draft_pass(runs, every);
      for (size_t i = 0; i < runs.size(); ++i)
        CHECK(packed[i] == draft_pass(std::vector<Run>{Run{0, k, runs[i].pos, runs[i].anchor}}, four)[0]);
    }
    // sixteen requests in the one list, K 3 for all and mixed, against the two groups' lists (sessions 0..7 and 8..15,
    // block z session 8 g + z)
    for (const bool mixed : {false, true}) {
      std::vector<Run> runs, group[2];
      for (uint32_t s = 0; s < kernels::drafter::kSeqsMost; ++s) {
        const Run r{s, mixed ? s % 3 + 1 : 3, 100 + 61 * s, 7 + 5 * s};
        runs.push_back(r);
        group[s / 8].push_back({s % 8, r.k, r.pos, r.anchor});
      }
      uint32_t rows = 0;
      const auto one = draft_pass(runs, sixteen, &rows);
      CHECK_EQ(rows, kernels::drafter::kSeqsRowsWide);
      for (uint32_t g = 0; g < 2; ++g) {
        const auto two = draft_pass(group[g], every, &rows);
        CHECK_EQ(rows, kernels::drafter::kSeqsRows);
        for (uint32_t z = 0; z < 8; ++z) CHECK(one[8 * g + z] == two[z]);
      }
    }
  }

  // 4. the rows projection: one pass over every session's commits (eight blocks) writes every ring as each session's
  // own projection
  {
    constexpr uint32_t sessions = 8, ring = 64;
    std::vector<uint32_t> taps(kernels::drafter::kSeqsRows);
    for (uint32_t r = 0; r < kernels::drafter::kSeqsRows; ++r) taps[r] = mix(r, 11u);
    struct Commit {
      uint32_t slot, row0, n, pos;
    };
    const std::vector<Commit> commits = {{0, 0, 3, 10}, {2, 4, 4, 20}, {3, 13, 1, 5}, {5, 16, 8, 60}, {7, 28, 2, 7}};
    std::vector<std::vector<uint32_t>> own(sessions, std::vector<uint32_t>(ring, 0)), table(own);
    for (const Commit& c : commits)   // each session's own projection: rows row0.. into its ring at pos..
      for (uint32_t i = 0; i < c.n; ++i) own[c.slot][(c.pos + i) % ring] = taps[c.row0 + i];
    std::vector<uint32_t> t(rd::seqs_table_words(kernels::drafter::kSeqsRows, rd::proj_blocks(sessions)));
    std::vector<rd::ProjBlock> b;
    for (const Commit& c : commits) b.push_back({c.slot, c.row0, c.n, c.pos});
    rd::fill_proj_table(t.data(), kernels::drafter::kSeqsRows, rd::proj_blocks(sessions), b);
    for (uint32_t r = 0; r < kernels::drafter::kSeqsRows; ++r) {   // drafter_prep_context_store's SEQS form: a row its block's ring
      if (t[r] == 0xFFFFFFFFu) continue;
      const uint32_t* f = t.data() + kernels::drafter::kSeqsRows + 8 * t[r];
      table[t[r]][(f[2] + r - f[0]) % ring] = taps[r];
    }
    CHECK(own == table);
  }

  std::printf("dflash_rows_test: PASS\n");
  return 0;
}
