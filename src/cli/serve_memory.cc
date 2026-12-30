// The memory every model's start asks for in one place (cli/serve_memory.h).
#include "cli/serve_memory.h"

#include <algorithm>
#include <chrono>
#include <format>
#include <print>
#include <stdexcept>
#include <string>

#include "cli/host_adapters.h"
#include "cli/prefix_cache_size.h"
#include "common/host_memory.h"
#include "l0/context.h"
#include "mqb/serve/vram_bars.h"
#include "server/server.h"

namespace cli::serve {

std::unique_ptr<PinnedAlloc> prefix_cache(l0::Context& context, bool prefix_auto, uint32_t prefix_cache_gb, size_t later,
                                          server::Options& options) {
  std::unique_ptr<PinnedAlloc> prefix_alloc;
  cli::HostMemory host = cli::host_memory();
  host.available -= std::min<uint64_t>(host.available, later);
  std::string prefix_why = "explicit";
  if (prefix_auto) {
    const cli::PrefixCacheChoice c = cli::auto_prefix_cache(host);
    prefix_cache_gb = c.gib;
    prefix_why = c.why;
  } else if (const std::string w = cli::prefix_cache_warning(prefix_cache_gb, host); !w.empty()) {
    std::print(stderr, "warning: {}\n", w);
  }
  if (prefix_cache_gb == 0 && !options.prefix_disk.dir.empty())
    throw std::runtime_error(std::format("--prefix-cache-disk needs the prefix cache in RAM - its entries reach the disk from it and "
                                         "come back through it - and it is off ({}); give --prefix-cache-gb N, or drop "
                                         "--prefix-cache-disk", prefix_why));
  if (prefix_cache_gb > 0) {
    const auto t0 = std::chrono::steady_clock::now();
    prefix_alloc = std::make_unique<PinnedAlloc>(context, size_t(prefix_cache_gb) << 30);
    options.prefix_cache_bytes = prefix_alloc->size();
    options.prefix_alloc = prefix_alloc.get();
    std::print(stderr, "prefix cache: {:d} GiB pinned system RAM ({}), allocated in {:.0f} ms\n",
               prefix_cache_gb, prefix_why.c_str(),
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count());
    std::print(stderr, "{}", mqb::serve::vram_host_line({{"prefix cache", prefix_alloc->size()}}));
  } else {
    std::print(stderr, "prefix cache: off ({})\n", prefix_why.c_str());
  }
  return prefix_alloc;
}

void disk_namespace(server::Options& options, cli::Parallel mode) {
  if (tp_layout(mode) && !options.prefix_disk.dir.empty()) options.prefix_disk.model += " parallel tp";
}

}  // namespace cli::serve
