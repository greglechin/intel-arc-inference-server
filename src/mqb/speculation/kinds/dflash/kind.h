#pragma once
// The block drafters as kinds of the SpeculationEngine: DFlash 2 and DSpine, one flow (drafter.h) over the build's
// forms of their checkpoints (recorder.h).
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation::dflash {

const Kind& dflash2();
const Kind& dspine();

}  // namespace mqb::speculation::dflash
