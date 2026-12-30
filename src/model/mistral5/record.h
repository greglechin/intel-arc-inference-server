#pragma once
// The launches of Mistral 5's decode lists for card r of N (record.cc), and of its drafting layer.
#include <array>
#include <cstdint>

#include "l0/cmdlist.h"
#include "model/mistral5/share.h"
#include "mqb/experts/host.h"

namespace model::mistral5 {

// A step's rows; `host`: the CPU's side of the experts in host memory (null: the card reads every expert itself).
// `reach`: the position the list's rows reach at most, which their scores have room for. The answer: up to where it holds.
uint32_t record_step(Share& c, uint32_t rows, uint32_t reach, const mqb::experts::Host* host, l0::CmdList& into);
// What the runs of a step of `rows` rows keep: the delta states behind the rows kept, a tree's kept path moved in the pool.
void record_keep(Share& c, uint32_t rows, l0::CmdList& into);

// The drafting layer's own memory for a step of up to every request, beside a step's (taps.cc). The words: a row's
// (StepWords, a run of one row each) and its hidden rows' numbers.
struct DraftWords {
  std::array<mqb::blocks::RowWords, kMostRequests> row{};
  std::array<uint32_t, kMostRequests> id{}, hidden{};
  std::array<std::array<uint32_t, 2>, kMostRequests> groups{}, held{};   // held: {row, request}
};
struct DraftRoom {
  void *words = nullptr, *best = nullptr;
  void* hidden = nullptr;   // bf16 [requests][hidden]: what the step before left a request
};
// Step `step` of a draft over `rows` rows. A card without the layer waits for its rows and ranks its share of the head.
void record_draft(Share& c, const DraftRoom& room, uint32_t rows, uint32_t step, void* drafted, l0::CmdList& into);

}  // namespace model::mistral5
