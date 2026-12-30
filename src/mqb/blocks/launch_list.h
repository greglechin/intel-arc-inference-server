#pragma once
// The launches of a recorder into one list, as a callable (src/mqb/blocks/, UbersMeerSums). The list gives each
// its event and its label where it is recorded for a profile (l0::CmdList::profile).
#include <cstdint>

#include "l0/cmdlist.h"
#include "l0/kernel.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/recorder.h"

namespace mqb::blocks {

struct Launch {
  l0::CmdList& list;
  void operator()(l0::Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) const { list.launch(k, gx, gy, gz); }
};

// The same behind a Recorder, over the card's binaries.
struct ListRecorder final : Recorder {
  ListRecorder(l0::CmdList& to, KernelSet& from) : list(to), kernels(from) {}
  l0::CmdList& list;
  KernelSet& kernels;
  void run(const Binding& b, const ArgList& a) override { run_list(kernels, Launch{list}, b, a.all()); }
  void copy(void* dst, const void* src, size_t bytes) override { list.copy(dst, src, bytes); }
  void signal(ze_event_handle_t e) override { list.barrier_signal(e); }
  void wait(ze_event_handle_t e) override { list.wait_event(e); }
  void reset(ze_event_handle_t e) override { list.reset_event(e); }
};

}  // namespace mqb::blocks
