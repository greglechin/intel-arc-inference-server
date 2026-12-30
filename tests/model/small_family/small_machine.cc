// Four cards of the stand-in driver (l0/ze_null.h) before main(): a program that opens a checkpoint by itself runs on the
// small family where it links this object, small_family and ze_null.
#include <cstdlib>

#include "l0/ze_null.h"

namespace {
const bool ready = [] {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  return true;
}();
}  // namespace
