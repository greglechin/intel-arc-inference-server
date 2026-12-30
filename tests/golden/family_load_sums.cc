// What a load leaves in every buffer, on the driver that is not there: any model of the registry with its real
// checkpoint, made as a program makes it, then a line a buffer that holds bytes (ze_null::sums), sorted. Two loaders
// that lay the weights out alike print the same.
//   family_load_sums <snapshot> [--draft D] [--cards N] and family_run.h's options; the lines go to stdout
// It keeps every byte of the cards' memory in the host's: as much as the model's weights.
#include <cstdio>
#include <cstdlib>

#include "golden/family_run.h"
#include "l0/ze_null.h"
#include "model/qwen4/qwen4_null.h"

int main(int argc, char** argv) {
  using namespace family;
  Args args(argc, argv);
  if (args.files.empty()) {
    std::fprintf(stderr, "usage: family_load_sums <snapshot> [--draft D] [--cards N]\n");
    return 2;
  }
  if (args.requests == 0) args.requests = 1;
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::whole(true);
  ze_null::cards(args.cards, 33557000000ull);
  qwen4_null::load_checks();
  const Run run(args, 16384, 1);
  std::printf("== sums\n%s", ze_null::sums().c_str());
  return 0;
}
