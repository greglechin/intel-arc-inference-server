#pragma once
// The forms of block drafter checkpoints the build holds (recorder.h).
#include "mqb/speculation/kinds/dflash/recorder.h"

namespace mqb::speculation::dflash {

// Linears packed in 16-row tiles, int4 with a scale a group of 64 or int8 with a scale a row, the df_* kernels
// (tiled.cc).
const Form& tiled_form();
// Linears packed in 4-bit groups of 256 inputs with fractional offsets, the kernels of kPackedBuilds
// (kernels/drafter/kernels.h, packed4.cc).
const Form& packed4_form();

}  // namespace mqb::speculation::dflash
