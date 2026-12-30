#include "mqb/experts/pool_loans.h"

#include <algorithm>

#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace mqb::experts {

Segment segment_of(std::span<const std::vector<size_t>> tensors) {
  std::vector<size_t> all;
  for (const std::vector<size_t>& card : tensors) all.insert(all.end(), card.begin(), card.end());
  Segment s{.pages = mnemosyne::seg_pages(all, vm_page)};
  for (const std::vector<size_t>& card : tensors) {
    s.bytes.push_back(0);
    for (const size_t b : card) s.bytes.back() += b * s.pages;
  }
  return s;
}

uint32_t start_pages(uint32_t pages, uint32_t segment, uint32_t requests, uint32_t max_len) {
  if (segment == 0 || pages < segment) return 0;
  const uint32_t start = pages / segment * segment;
  return start != pages && pages >= std::max(mnemosyne::kv_pages(max_len), pages_first(requests, max_len)) ? 0 : start;
}

uint32_t loans(const Budget& b, const Segment& s, uint32_t base, uint32_t most, uint32_t first,
               const std::function<bool(const Budget&)>& holds) {
  if (s.pages == 0 || base % s.pages != 0 || most <= base) return 0;
  const auto whole = [&](uint32_t pages) { return pages > base ? (pages - base + s.pages - 1) / s.pages : 0; };
  uint32_t low = 0, high = most_segments(b, s.bytes, whole(most), whole(first));
  while (low < high) {
    const uint32_t mid = (low + high + 1) / 2;
    if (holds(with_segments(b, s.bytes, mid))) low = mid;
    else high = mid - 1;
  }
  return low;
}

}  // namespace mqb::experts
