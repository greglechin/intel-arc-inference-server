#pragma once
// MTP: a model's own drafting layer (StepHead), an id a request at a time. The kind is the flow over it and holds no
// weights and no memory of a chat: what the layer reads of the model's last kept row lies with the request in the
// model's own state. A stage is one step of the draft over the requests that go on:
//
//   on the cards   the step's list: each request's position and id copied in, the layer, each card's best id of its
//                  share of the vocabulary with the two words its odds are made of
//   on the host    the cards' best ids joined; a greedy request takes the best one, a sampled one draws from its row
//                  with the noise the model's sampler has for that position; the next step reads that id
//
// Every list is asked for by the requests it serves (StepList::requests), so no call reads what another one chose.
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation::mtp {

const Kind& mtp();

}  // namespace mqb::speculation::mtp
