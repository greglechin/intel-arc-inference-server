// b70-visiond - the vision sidecar: a model's towers in a process of their own, reachable over one Unix socket
// (docs/20-vision-sidecar.md). It holds the flow b70-serve has in its own process (mqb/media_tower/engine.h) over the same units, so
// a file has the same rows and digest whichever of the two encodes it.
#include <charconv>
#include <cstdint>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>

#include "cli/checkpoint.h"
#include "kernels/kernels.h"
#include "l0/context.h"
#include "mqb/loader/snapshot.h"
#include "model/registry.h"
#include "mqb/media_tower/remote/daemon.h"
#include "mqb/media_tower/start.h"

namespace {

void usage() {
  std::print(stderr,
             "usage: b70-visiond --socket PATH --model DIR [--device N] [--max-pixels N] [--min-pixels N]\n"
             "  --socket PATH  the Unix socket b70-serve connects to (required)\n"
             "  --model DIR    the release whose towers to load, a directory or a repo id of the Hugging Face\n"
             "                 cache (required)\n"
             "  --device N     the Level Zero GPU to hold, in this process's own view of the cards\n"
             "                 (default 0; independent of the text process's device, and of its\n"
             "                 ZE_AFFINITY_MASK: a launcher that starts both decides each one's cards)\n"
             "  --max-pixels N the largest image the tower's scratch is sized for - b70-serve's\n"
             "                 --vision-max-pixels, and the same value on both ends (default: the\n"
             "                 checkpoint's own)\n"
             "  --min-pixels N the smallest image scaled up to - b70-serve's --vision-min-pixels\n"
             "                 (default: the checkpoint's own)\n"
             "  --lifeline FD  the read end of a pipe the daemon ends with: b70-serve passes one to the daemon it\n"
             "                 starts, whose write end closes when the server ends, however it ends\n");
}

template <class T>
T number(const std::string& flag, const std::string& v) {
  T n = 0;
  const auto parsed = std::from_chars(v.data(), v.data() + v.size(), n);   // no throw, reports the reason
  if (parsed.ec != std::errc() || parsed.ptr != v.data() + v.size()) throw std::runtime_error(flag + ": not a number: " + v);
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  mqb::media_tower::remote::DaemonOptions o;
  mqb::media_tower::Asked asked;
  asked.every = true;
  std::string dir;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto value = [&] {
        if (i + 1 >= argc) throw std::runtime_error(arg + " needs a value");
        return std::string(argv[++i]);
      };
      if (arg == "--help" || arg == "-h") {
        usage();
        return 0;
      }
      if (arg == "--socket") o.socket_path = value();
      else if (arg == "--model") dir = value();
      else if (arg == "--max-pixels") asked.max_pixels = number<uint32_t>(arg, value());
      else if (arg == "--min-pixels") asked.min_pixels = number<uint32_t>(arg, value());
      else if (arg == "--device") o.device = number<uint32_t>(arg, value());
      else if (arg == "--lifeline") o.lifeline = int(number<uint16_t>(arg, value()));
      else throw std::runtime_error("unknown flag " + arg);
    }
    if (o.socket_path.empty()) throw std::runtime_error("--socket PATH is required (the socket b70-serve connects to)");
    if (dir.empty()) throw std::runtime_error("--model DIR is required (the release whose towers to load)");

    kernels::check_whole_build();
    const cli::Checkpoint checkpoint(mqb::loader::resolve_snapshot(dir));
    const model::ModelFamily* const family = model::family_of(checkpoint.facts());
    if (!family) throw std::runtime_error("--model " + dir + ": no model of this build");
    mqb::media_tower::Start start(*family, checkpoint.facts(), asked);
    if (start.units().empty()) throw std::runtime_error("--model " + dir + " holds no tower for images or sound");
    o.towers = [&start](l0::Context& card) {
      size_t free = card.memory_bytes();
      start.place({&free, 1});
      l0::Context* const cards[] = {&card};
      return start.open(cards);
    };
    mqb::media_tower::remote::Daemon d(std::move(o));
    d.open();
    std::print(stderr, "{}\n", d.describe());
    d.run();
  } catch (const std::exception& e) {
    std::print(stderr, "b70-visiond: {}\n", e.what());
    return 1;
  }
  return 0;
}
