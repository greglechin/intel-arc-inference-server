#pragma once
#include <cstdint>

// The bounds on an engine's device waits (Qwen4ExpEngine and KolibriEngine).
namespace runtime {

struct PipelineOptions {
  uint32_t timeout_ms = 30000;      // one step's fence wait
  // one prefill wait's bound - the host waits for a device to finish a chunk it appended up to two chunks earlier;
  // the bound is for a hang, not a slow chunk.
  uint32_t prefill_timeout_ms = 120000;
};

}  // namespace runtime
