// Host-only: the new-version check's comparison of this build's version with the latest release tag. No network.
#include <cstdio>
#include <string>

#include "check.h"
#include "server/update_check.h"

int main() {
  using server::update_line;
  CHECK_EQ(update_line("1.4.2", "v1.5.0"),
           std::string("b70-serve 1.5.0 is available (this is 1.4.2): docker pull "
                       "urakozz/intel-arc-inference-server:1.5.0 or "
                       "https://github.com/urakozz/intel-arc-inference-server/releases/latest\n"));
  CHECK(!update_line("1.9.9", "v1.10.0").empty());   // numbers, not text: 10 > 9
  CHECK(update_line("1.10.0", "v1.9.9").empty());    // this build is newer
  CHECK(update_line("1.4.2", "v1.4.2").empty());     // equal
  CHECK(update_line("1.4.2-dirty", "v1.5.0").empty());   // a development version
  CHECK(update_line("1.4.2", "1.5.0").empty());          // a tag without its v
  CHECK(update_line("1.4.2", "v1.5").empty());
  CHECK(update_line("1.4.2", "v1.5.0-rc1").empty());
  CHECK(update_line("1.4.2", "vx.y.z").empty());
  CHECK(update_line("1.4.2", "").empty());
  std::puts("update_check_test: OK");
  return 0;
}
