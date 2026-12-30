// Where a round's time goes (common/round_parts.h): host time and waits go to the part under way, the counts are the
// round's own, and a thread that is timed in no round pays for none of it. Host only.
#include <chrono>
#include <string>
#include <thread>

#include "check.h"
#include "common/round_parts.h"

namespace {

void pass(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

}  // namespace

int main() {
  using common::RoundCount, common::RoundPart;
  common::round_part(RoundPart::Step);   // in no round
  common::round_count(RoundCount::Passes);

  common::RoundParts parts;
  {
    const common::RoundTimed timed(&parts);
    parts.begin();
    common::round_part(RoundPart::Offer);
    pass(2);
    common::round_parts->waiting();
    pass(2);
    common::round_parts->beside_done();
    pass(2);
    common::round_parts->waited();
    common::round_part(RoundPart::Cut);
    pass(2);
    common::round_count(RoundCount::Passes, 2);
    common::round_count(RoundCount::Again);
  }
  CHECK(common::round_parts == nullptr);
  const std::string line = parts.line();
  CHECK(has(line, " offer ") && has(line, "+") && has(line, " cut "));
  CHECK(!has(line, " step ") && !has(line, " prompt "));   // no time passed there
  CHECK(!has(line, "beside a wait 0.00"));
  CHECK(has(line, "2 draft passes (1 made again), 0 nodes, 0 lists recorded"));

  parts.begin();   // the next round starts from nothing
  CHECK(has(parts.line(), "0 draft passes (0 made again)"));
  return 0;
}
