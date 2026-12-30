#pragma once
// Muse Glimmer 1.5's decode lists as data: which lists a card records (the table), and what a step writes for its list.
// Host arithmetic alone; the launches are record.cc's.
//
// A request is data to the kernels: a row of a list carries its position and its request, so one list a row count takes
// any requests, and one request alone is the case of one run. The words of a list are mqb::blocks::Control blocks, one for
// each 16 rows, and for a list of draft trees a mqb::draft_tree::TreeRow a row behind them.
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "model/model_family.h"
#include "mqb/blocks/control.h"
#include "mqb/draft_tree/rows.h"

namespace model::muse {

// The rows one Control names; a longer list has a Control for each half of it.
inline constexpr uint32_t kHalf = 16;
inline constexpr uint32_t kMostRows = 2 * kHalf;

// What of the build decides the table: the same files for every card of a copy.
struct Built {
  bool rows32 = false;        // the linears' forms for 32 rows
  bool tree8 = false, tree16 = false;   // the kernels that read a row's keys by its path, and the mover of a kept path
};

// The copy's lists. The first is the plain step (a prompt's head leaves its answers where that step's row lies).
std::vector<ListRow> lists(uint32_t requests, const Built& built);
// Whether a list takes draft trees.
bool has_trees(std::span<const ListRow> table);

// The keys of a global layer's block for a row with `len` keys (attention/step_fp32.cl's blk_keys), the same at every row count.
uint32_t block_keys(uint32_t len);

// A step's words: a Control a half, a tree's rows, and the form of the list that runs it.
struct Fill {
  std::array<mqb::blocks::Control, 2> ctrl{};
  std::array<mqb::draft_tree::TreeRow, kMostRows> tree{};
  uint32_t halves = 1;
  // 1: one request's rows whose global keys lie in blocks of one length, which a list of 4 rows and more reads once for
  // all of them (attention_step_fp32_shared), the same bits as the plain form.
  uint32_t variant = 0;
};
// `stride`: the positions a request's part of the page table covers; `requests` and `max_len`: the copy's. Throws, with
// nothing written, where a run does not fit the list or the copy.
Fill fill(const ListRow& list, std::span<const StepRun> runs, uint32_t stride, uint32_t requests, uint32_t max_len);

}  // namespace model::muse
