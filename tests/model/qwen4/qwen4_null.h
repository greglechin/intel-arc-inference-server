#pragma once
// The Qwen4 family's load checks (model/qwen4/load_check.h) on the driver that is not there: the check of the n-gram
// table's host pages in host code, as its kernel reads them. Card memory holds no weights here, so the experts' is off.
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "l0/ze_null.h"

namespace qwen4_null {
inline bool wrong_word = false;   // the last page reads as another word than the loader wrote
inline void load_checks() {
  setenv("B70_Q4_EXPERT_CHECK", "off", 1);
  ze_null::kernel("embedding_ngram_step_check", [](const ze_null::Launch& l) {
    const uint32_t pages = l.value<uint32_t>(3);
    std::vector<uint32_t> first(33);
    std::vector<uint64_t> at(32), out(pages);
    ze_null::read(l.ptr(1), first.data(), first.size() * 4);
    ze_null::read(l.ptr(0), at.data(), at.size() * 8);
    for (uint32_t g = 0, r = 0; g < pages; ++g) {
      while (r + 1 < 32 && first[r + 1] <= g) ++r;
      out[g] = *reinterpret_cast<const uint64_t*>(at[r] + uint64_t(g - first[r]) * (uint64_t(2) << 20));
    }
    if (wrong_word) out.back() ^= 1;
    ze_null::write(l.ptr(2), out.data(), out.size() * 8);
    return true;
  });
}
}  // namespace qwen4_null
