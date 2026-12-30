#pragma once
// The memory every model's start asks for, in one place: the prefix cache's pinned host memory, and
// the key of its disk tier.
#include <cstdint>
#include <memory>

#include "cli/pipeline_args.h"   // cli::Parallel

struct PinnedAlloc;   // cli/host_adapters.h
namespace l0 {
class Context;
}
namespace server {
struct Options;
}

namespace cli::serve {

// Every layer's sums are split over a pair of cards (tp, replica-tp): other numbers for the same ids than one card,
// in one card's layout. replica runs each layer whole on one card, bit for bit one card's.
constexpr bool tp_layout(cli::Parallel mode) {
  return mode == cli::Parallel::Tp || mode == cli::Parallel::ReplicaTp;
}

// the prefix cache's pinned system RAM, sized after the model is loaded (so
// "available" already excludes the process's own load) - shared by every model's paths. `later`: the host memory the
// model takes once it runs, which the cache leaves. Returns null when the cache is off; sets
// options.prefix_cache_bytes / prefix_alloc.
std::unique_ptr<PinnedAlloc> prefix_cache(l0::Context& context, bool prefix_auto, uint32_t prefix_cache_gb, size_t later,
                                          server::Options& options);

// The disk tier's key under `mode` as resolved (auto may pick any): tp's entries (tp_layout) are keyed apart from one
// card's, replica shares one card's.
// --host-experts is not keyed: the CPU route is bit for bit the card's (cpu/expert_q4.h), whichever way auto splits.
void disk_namespace(server::Options& options, cli::Parallel mode);

}  // namespace cli::serve
