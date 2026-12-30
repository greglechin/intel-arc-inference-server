#pragma once
// A list being recorded, for a block whose parts stand behind virtual calls (an expert's form): what mqb/blocks/launch.h's
// pair of calls is to the others.
#include <cstddef>

#include "mqb/blocks/args.h"
#include "mqb/blocks/launch.h"

namespace mqb::blocks {

struct Recorder {
  virtual ~Recorder() = default;
  virtual void run(const Binding& b, const ArgList& a) = 0;
  virtual void copy(void* dst, const void* src, size_t bytes) = 0;
  // Events: signalled behind what is recorded, waited for in front of what follows.
  virtual void signal(ze_event_handle_t) = 0;
  virtual void wait(ze_event_handle_t) = 0;
  virtual void reset(ze_event_handle_t) = 0;
  // The launches so far since the last call were this, for a profile.
  enum class Stage { Sorted, Gathered, Products };
  virtual void stage(Stage) {}
};

}  // namespace mqb::blocks
