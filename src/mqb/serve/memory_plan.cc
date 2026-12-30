#include "mqb/serve/memory_plan.h"

#include <stdexcept>
#include <string>

namespace mqb::serve {

std::string pool_problem(const PoolShape& s) {
  const std::string shape = "a pool of " + std::to_string(s.pages) + " pages (" + std::to_string(s.seqs) +
                            " sequences, one up to " + std::to_string(s.cap) + ", ceiling " +
                            std::to_string(s.ceiling) + ", segments of " + std::to_string(s.seg) + ")";
  if (s.seqs == 0) return shape + " holds no sequence";
  if (s.pages == 0) return shape + " has no pages";
  if (s.cap == 0 || uint64_t(s.cap) > s.positions()) return shape + " cannot hold one sequence at its cap";
  if (s.ceiling == 0) return s.seg == 0 ? "" : shape + " names a segment and no ceiling";
  if (s.ceiling < s.pages) return shape + " starts above its ceiling";
  if (s.ceiling == s.pages) return "";
  if (s.seg == 0 || (s.ceiling - s.pages) % s.seg != 0) return shape + " does not grow in whole segments";
  return "";
}

void check(const PoolShape& s) {
  if (const std::string why = pool_problem(s); !why.empty()) throw std::invalid_argument(why);
}

}  // namespace mqb::serve
