// What a start counts for a drafter before anything is loaded is what the drafter then takes, on the driver that is not
// there: any model of the registry with its real checkpoint, whose weights are read and laid out as on the cards.
//   family_start_test <snapshot> --draft D [--cards N] and family_run.h's options
// One request and the most, the copy made as a program makes it; Run holds the three counts against one another: the
// start's (FamilyDrafter::bytes), the kind's over the loaded share's taps, and the drafter's own. And the rounds have a list,
// with its time from the model's settings, for a row of each of any number of its requests, wherever they stand.
#include <cstdio>
#include <cstdlib>

#include "golden/family_run.h"
#include "l0/ze_null.h"
#if __has_include("model/qwen4/qwen4_null.h")
#include "model/qwen4/qwen4_null.h"
#endif

int main(int argc, char** argv) {
  using namespace family;
  Args args(argc, argv);
  if (args.files.empty() || args.draft.empty()) {
    std::fprintf(stderr, "usage: family_start_test <snapshot> --draft D [--cards N]\n");
    return 2;
  }
  args.free = true;   // as b70-serve makes a copy unless told otherwise
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::cards(args.cards, 33557000000ull);
#if __has_include("model/qwen4/qwen4_null.h")
  qwen4_null::load_checks();
#endif
  for (const uint32_t requests : {1u, 0u}) {   // 0: the model's most
    args.requests = requests;
    const Run run(args, 16384, 1);
    CHECK(run.drafts());
    for (uint32_t n = 1; n <= run.requests(); ++n)
      for (uint32_t pos = 1; pos < 16384; pos *= 2)
        if (run.plain(n, pos) < 0) std::printf("no list with a time takes a row of each of %u requests at position %u\n", n, pos), std::exit(1);
  }
  std::printf("family_start_test OK\n");
  return 0;
}
