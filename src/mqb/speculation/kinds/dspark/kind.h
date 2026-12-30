#pragma once
// DSpark: a model's own block drafter (BlockHead). The kind is the flow over it. A request's memory lies in the model's
// share: the rings of the layers that read a window, the rows of the layers that read every position, the newest
// position's taps; the kind keeps the images of the rings and the taps at snapshot points.
//
//   a draft        a list a request: its position and pending id copied in, the block with its drafts chained inside
//                  the list, the ids copied out. The lists of several requests ride one submission. On several cards
//                  every card ends with the same ids.
//   kept rows      a list a request in the front of the next submission, over the rows the step kept
//   a prompt       every row of it, whatever the request reaches: a layer reads all positions
//
// A draft does not wait behind a step: it reads the taps of the last row the step kept, which its own list of kept rows
// writes.
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation::dspark {

const Kind& dspark();

}  // namespace mqb::speculation::dspark
