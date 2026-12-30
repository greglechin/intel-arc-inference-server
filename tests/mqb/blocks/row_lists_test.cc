// The lists of kernels that take a row by its words (mqb/blocks/row_lists.h): a list for every number of rows at every number of requests, and the
// words of chains, of draft trees and of what is kept of them, against the rows walked by hand.
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "mqb/blocks/row_lists.h"

using namespace model;
using namespace mqb::blocks;

namespace {

bool refused(const ListRow& list, std::vector<StepRun> runs) {
  try {
    step_words(list, runs, 4, 2, 4096);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  for (const uint32_t requests : {1u, 2u, 4u, 8u, 16u})
    for (const bool trees : {false, true}) {
      const std::vector<ListRow> t = row_lists(requests, trees);
      const uint32_t most = requests == 1 ? 16 : requests == 2 ? 32 : 64;
      CHECK_EQ(most_rows(t), most);
      CHECK(t[0].role == ListRole::Step && t[0].rows == 1 && t[0].at_start);
      for (uint32_t rows = 1; rows <= most; ++rows) {
        const auto count = [&](ListRole role) {
          uint32_t n = 0;
          for (const ListRow& l : t) n += l.role == role && l.rows == rows;
          return n;
        };
        CHECK_EQ(count(ListRole::Step), 1u);
        CHECK_EQ(count(ListRole::Best), 1u);
        CHECK_EQ(count(ListRole::Keep), rows > 1 ? 1u : 0u);
        CHECK_EQ(count(ListRole::Tree), trees && rows > 2 ? 1u : 0u);
      }
    }

  const ListRow chains{.role = ListRole::Step, .rows = 4}, tree{.role = ListRole::Tree, .rows = 7};
  // request 1 with one row, request 0 with three
  const std::array<uint32_t, 3> three{7, 8, 9};
  const std::array<uint32_t, 1> one{5};
  StepWords w = step_words(chains, std::array{StepRun{.request = 1, .pos = 100, .ids = one, .row0 = 0},
                                              StepRun{.request = 0, .pos = 2050, .ids = three, .row0 = 1}}, 4, 2, 4096);
  CHECK(w.runs[0].write == 1 && w.alone[0].rows == 1 && w.runs[1].write == 0 && w.alone[1].rows == 0);
  CHECK(w.row[0].request == 1 && w.row[0].pages == 4 && w.row[0].pos == 100 && w.row[0].parent == RowWords::kNone);
  CHECK(w.row[0].back[0] == (RowWords::kKept | 2) && w.row[0].back[2] == RowWords::kKept);
  CHECK(w.row[3].pos == 2052 && w.row[3].seen == 2050 && w.row[3].mask[0] == 0b111u && w.id[3] == 9);
  CHECK(w.row[3].parent == 2 && w.row[3].back[1] == 1 && w.row[3].back[2] == (RowWords::kKept | 2));
  CHECK(w.groups[1][0] == 1 && w.groups[1][1] == 3 && w.groups[2][1] == 0 && w.runs[2].rows == 0);

  // a drafting layer's rows behind them: a position back, on the hidden row kept (of 2 requests), then the parent's
  BehindWords b = behind_words(w, 4, 2);
  CHECK(b.row[0].pos == 99 && b.hidden[0] == 1 && b.held[0][0] == 2 && b.held[0][1] == 1);
  CHECK(b.row[1].pos == 2049 && b.hidden[1] == 0 && b.hidden[3] == 4 && b.held[1][0] == RowWords::kNone && b.held[2][0] == RowWords::kNone);
  w = step_words({.role = ListRole::Step, .rows = 1}, std::array{StepRun{.request = 0, .pos = 0, .ids = one}}, 4, 2, 4096);
  CHECK(behind_words(w, 1, 2).row[0].pos == RowWords::kNone);

  // a chunk's rows: the same rows in front of each as a step's, and every position up to its own
  std::array<RowWords, 8> chunk{};
  chain_words(chunk, 2, 5, 1, 2046, 4);
  CHECK(chunk[2].parent == RowWords::kNone && chunk[2].back[0] == (RowWords::kKept | 2) && chunk[2].pages == 4);
  CHECK(chunk[3].back[0] == 2 && chunk[3].back[1] == (RowWords::kKept | 2) && chunk[6].back[2] == 3);
  CHECK(chunk[6].pos == 2050 && chunk[6].seen == 2050 && chunk[6].mask[0] == 1 && chunk[6].request == 1 && chunk[7].request == 0);

  // a tree: 0 - 1 - 2, 0 - 3 - 4, 4's child 5, and 6 behind the anchor
  const std::array<uint32_t, 7> ids{1, 2, 3, 4, 5, 6, 7};
  const std::array<uint8_t, 7> parent{0, 0, 1, 0, 3, 4, 0};
  w = step_words(tree, std::array{StepRun{.request = 0, .pos = 10, .ids = ids, .parent = parent}}, 4, 2, 4096);
  CHECK(w.row[5].mask[0] == 0b111001u && w.row[5].pos == 15 && w.row[5].seen == 10);
  CHECK(w.row[5].back[0] == 4 && w.row[5].back[1] == 3 && w.row[5].back[2] == 0);
  CHECK(w.row[6].mask[0] == 0b1000001u && w.row[6].parent == 0 && w.row[6].back[1] == (RowWords::kKept | 2));

  CHECK(refused({.role = ListRole::Step, .rows = 7}, {{.request = 0, .pos = 10, .ids = ids, .parent = parent}}));
  CHECK(refused(chains, {{.request = 0, .pos = 0, .ids = three}}));                       // a row left over
  CHECK(refused(chains, {{.request = 2, .pos = 0, .ids = three}, {.request = 0, .ids = one, .row0 = 3}}));
  CHECK(refused(chains, {{.request = 0, .pos = 0, .ids = three}, {.request = 1, .ids = one, .row0 = 2}}));
  CHECK(refused(chains, {{.request = 0, .pos = 4094, .ids = three}, {.request = 1, .ids = one, .row0 = 3}}));

  KeepWords k;
  const std::array<uint8_t, 3> path{0, 3, 4};
  keep_words(k, 0, {.list = {}, .request = 0, .row0 = 0, .had = 7, .rows = 3, .pos = 10, .path = path});
  CHECK(k.runs[0].rows == 3 && k.path[0][1] == 3 && k.path[0][2] == 4);
  CHECK(held_row({.list = {}, .request = 0, .row0 = 0, .had = 7, .rows = 3, .pos = 10, .path = path}, 2)[0] == 6);
  keep_words(k, 0, {.list = {}, .request = 0, .row0 = 0, .had = 7, .rows = 1, .pos = 10, .path = path});   // shortened
  CHECK(k.runs[0].rows == 1);
  keep_words(k, 1, {.list = {}, .request = 1, .row0 = 7, .had = 1, .rows = 1, .pos = 3});
  CHECK(k.runs[1].rows == 0);
  std::printf("lists for 1 to 16 requests; chains, a tree and what is kept of them\n");
  return 0;
}
