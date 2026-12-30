// KernelSet::has (mqb/blocks/kernel_set.h) on the driver that is not there, over a binary of this build: an entry the
// binary holds is there, one it does not is not, and a binary that is not there is an error.
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "check.h"
#include "l0/context.h"
#include "l0/ze_null.h"
#include "mqb/blocks/kernel_set.h"

int main() {
  if (!mqb::blocks::KernelSet::built("support_noop")) {
    std::printf("SKIP: this build makes no device binary\n");
    return 77;
  }
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::cards(1);
  l0::Context ctx;
  mqb::blocks::KernelSet set(ctx, false);
  CHECK(set.has("support_noop", "support_noop"));
  CHECK(!set.has("support_noop", "no_such_entry"));
  bool threw = false;
  try {
    set.has("no_such_binary", "support_noop");
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  std::printf("kernel_set_test OK\n");
  return 0;
}
