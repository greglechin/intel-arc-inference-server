// The kinds of drafter the build holds, a line a kind.
#include "mqb/speculation/kinds/dflash/kind.h"
#include "mqb/speculation/kinds/dspark/kind.h"
#include "mqb/speculation/kinds/mtp/kind.h"
#include "mqb/speculation/speculation_engine.h"

namespace mqb::speculation {

const Kind* kind_of(uint32_t number) {
  static const Kind* const all[] = {
      &dflash::dflash2(),
      &dflash::dspine(),
      &dspark::dspark(),
      &mtp::mtp(),
  };
  for (const Kind* k : all)
    if (k->number() == number) return k;
  return nullptr;
}

}  // namespace mqb::speculation
