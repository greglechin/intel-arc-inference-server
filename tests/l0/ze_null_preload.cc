// The shared library's own host kernels (l0/ze_null.h): the entries a program's start reads back and compares with
// what it wrote, so a start on the stand-in driver gets past its own check.
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "l0/ze_null.h"

namespace {
template <class T>
std::vector<T> words(const uint8_t* from, size_t n) {
  std::vector<T> v(n);
  ze_null::read(from, v.data(), n * sizeof(T));
  return v;
}

// embedding_ngram_step_check(ptrs u64[ranges], first u32[ranges + 1], out u64[pages], pages): the first word of every 2 MiB page of
// the ranges, which lie in host memory.
bool page_words(const ze_null::Launch& l) {
  constexpr size_t kPage = size_t(2) << 20;
  const uint32_t pages = l.value<uint32_t>(3);
  std::vector<uint64_t> out(pages);
  for (uint32_t g = 0, r = 0; g < pages; ++r) {
    const uint32_t end = words<uint32_t>(l.ptr(1) + size_t(r + 1) * 4, 1)[0], begin = g;
    if (end == begin) continue;
    const uint64_t at = words<uint64_t>(l.ptr(0) + size_t(r) * 8, 1)[0];
    for (; g < end; ++g) out[g] = *reinterpret_cast<const uint64_t*>(at + (g - begin) * kPage);
  }
  ze_null::write(l.ptr(2), out.data(), out.size() * 8);
  return true;
}

const bool kGiven = (ze_null::kernel("embedding_ngram_step_check", page_words), true);
// No card opens, so a machine's card lock is not asked for. Only here: a program that was to run on this library and
// did not load it is refused before it opens a card.
const bool kNoLock = unsetenv("B70_REQUIRE_GPU_LOCK") == 0;
}  // namespace
