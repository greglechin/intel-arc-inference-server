// probe_copy_region [GiB]: zeCommandListAppendMemoryCopyRegion (depth 0, a 2D copy) on a card's copy-engine immediate
// list, between a device allocation of GiB (default 6) and host memory, at offsets below and past 4 GiB: 34 rows of
// 512 B, the device rows 512 B apart and the host's 1024 B (tensor parallel's kv-head halves). Each against the same
// bytes by contiguous copies; prints one line an offset and direction.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <level_zero/ze_api.h>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"

int main(int argc, char** argv) {
  const size_t gib = size_t(1) << 30, total = (argc > 1 ? size_t(std::atoi(argv[1])) : 6) * gib;
  constexpr size_t kRows = 34, kW = 512, kHostPitch = 1024;
  l0::Context ctx(0u);
  l0::Mem dev(ctx, l0::MemKind::Device, total);
  l0::Mem host(ctx, l0::MemKind::Host, kRows * kHostPitch);
  l0::CmdList cp = l0::CmdList::immediate_copy(ctx);
  // every 4-byte word of the device holds its own word index (mod 2^32), written 64 MiB at a time
  std::vector<uint32_t> chunk((64 << 20) / 4);
  for (size_t at = 0; at < total; at += chunk.size() * 4) {
    for (size_t i = 0; i < chunk.size(); ++i) chunk[i] = uint32_t(at / 4 + i);
    cp.copy(static_cast<uint8_t*>(dev.ptr()) + at, chunk.data(), chunk.size() * 4);
  }
  cp.host_synchronize();
  int bad = 0;
  for (const size_t off : {size_t(0), 3 * gib, 4 * gib - 64 * 1024, 4 * gib + 4096, total - gib}) {
    uint8_t* d = static_cast<uint8_t*>(dev.ptr()) + off;
    const ze_copy_region_t region{0, 0, 0, uint32_t(kW), uint32_t(kRows), 0};
    // device -> host: every other half-row of the host
    std::memset(host.ptr(), 0xEE, kRows * kHostPitch);
    if (zeCommandListAppendMemoryCopyRegion(cp.handle(), host.ptr(), &region, kHostPitch, 0, d, &region, kW, 0,
                                            nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
      std::printf("offset %zu: the region copy was refused\n", off);
      ++bad;
      continue;
    }
    cp.host_synchronize();
    std::vector<uint8_t> want(kRows * kW);
    cp.copy(want.data(), d, want.size());
    cp.host_synchronize();
    size_t wrong = 0;
    for (size_t r = 0; r < kRows; ++r)
      wrong += std::memcmp(host.as<uint8_t>() + r * kHostPitch, want.data() + r * kW, kW) != 0;
    std::printf("offset %.4f GiB: device -> host 2D copy, %zu of %zu rows wrong\n", double(off) / gib, wrong, kRows);
    bad += wrong != 0;
    // host -> device: rows of a new pattern back into the device rows, read back contiguously
    for (size_t r = 0; r < kRows; ++r) std::memset(host.as<uint8_t>() + r * kHostPitch, int(0x40 + r), kW);
    if (zeCommandListAppendMemoryCopyRegion(cp.handle(), d, &region, kW, 0, host.ptr(), &region, kHostPitch, 0,
                                            nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
      std::printf("offset %zu: the region copy was refused\n", off);
      ++bad;
      continue;
    }
    cp.host_synchronize();
    cp.copy(want.data(), d, want.size());
    cp.host_synchronize();
    wrong = 0;
    for (size_t r = 0; r < kRows; ++r)
      for (size_t i = 0; i < kW; ++i) wrong += want[r * kW + i] != uint8_t(0x40 + r) ? 1 : 0;
    std::printf("offset %.4f GiB: host -> device 2D copy, %zu of %zu bytes wrong\n", double(off) / gib, wrong,
                kRows * kW);
    bad += wrong != 0;
  }
  return bad ? 1 : 0;
}
