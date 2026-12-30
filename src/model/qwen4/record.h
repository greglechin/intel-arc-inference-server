#pragma once
// The launches of Qwen4-35B-A3B's and Qwen3.8-Flash-Next's steps on card r of N, for one request and for several. What a
// step changes it reads from the requests' Controls when it runs, so a list is recorded once.
//
// The residual H, four streams of bf16 rows, is written by the combines alone. A block leaves its output and its weights
// into the streams, and the next combine folds them in together with the norm of the read behind it: the embedding (which
// it repeats into the streams), a mixer's partial sums, the experts' rows, or nothing. One gated residual is a combine,
// the low-rank down product and the up product with its mix:
//
//   embedding
//   delta net     residual - q||k||v||z, a||b - the state's step - gate - out - (between the cards)
//   attention     residual - q||gate||k||v, indexer - keys and values, the blocks' keys - score, select - attend - o - (")
//   experts       residual - router, route - gate||up, down of the routed and the shared expert - (")
//   n-gram layer  a combine, the rows of the table, their product and the block, in front of its mixer
//   head          the final mixer, the head's product, the best id a row
//   MTP head      behind a verify the drafting layer's keys and values of the same rows, one position behind
//
// Several requests share every product; what has a state of its own (the n-gram block, the delta net's state, keys and
// values) runs for all of them in one launch where a build takes their buffers (_RUNS), else a launch a request.
//
// A list of 5 rows and more of a request writes no slot of the rings a layer keeps of its last positions (Form::Rings).
#include <cstdint>

#include "l0/cmdlist.h"
#include "model/model_family.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::qwen4 {

class Card;

// A list of launches of the card's table (lists.h). Returns the position up to which it holds, for requests that end at
// `reach` (UINT32_MAX: any).
uint32_t record_step(Card& card, const ListKey& key, uint32_t reach, l0::CmdList& into);
// A step of the drafting layer over the rows of one request or several, a row each, on the card that holds the layer. The
// other cards of a copy take its normed rows and compute their shares of the vocabulary.
void record_draft(Card& card, const mqb::speculation::StepList& list, l0::CmdList& into);

}  // namespace model::qwen4
