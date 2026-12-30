#pragma once
// The launches of Qwen3.8-27B's decode lists on card r of N. What a step changes it reads from the requests' words when
// it runs, so a list is recorded once.
//
// The residual, bf16 rows, is advanced by the norm in front of each block alone: it folds the partial sums the block
// before left and writes the normed rows to `x`. A step:
//
//   embedding
//   delta net     norm - q||k||v||z, a||b - the state's step - gate - out
//   attention     norm - q||gate||k||v - keys and values - read, fold - o
//   both          norm - gate||up, silu - down
//   head          norm - the int8 head - each row's best id
//   drafting head behind a verify: its keys and values of the same rows, one position behind
//
// Where a product has a build that takes the norm in (and one card's gate||up the activation), it is one launch. Among
// several cards each computes its halves: out, o and down send their part into the other card's landing, and the norm
// behind waits for the other's and folds both in one order.
//
// A request's own lists are bound to its state. Those of several requests read a table: each row's position, its part of
// the cache and its request.
#include "l0/cmdlist.h"
#include "model/model_family.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::q38 {

class Card;

// A list of steps of the card's table (lists.h), or its Settle list: the rows that wait beside a request's state into it.
void record_step(Card& card, const ListKey& key, l0::CmdList& into);
// A step of the drafting head over a row of each request.
void record_draft(Card& card, const mqb::speculation::StepList& list, l0::CmdList& into);

}  // namespace model::q38
