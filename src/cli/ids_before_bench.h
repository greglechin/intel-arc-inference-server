#pragma once
// b70-decode --ids <file> --n N --bench: the prompt's greedy ids first (on stdout, one per line, as --ids prints
// them), then the engine back to the state the load left (POST /v1/control/reset's path: reset_to_load where the
// engine has one, else reset) and the bench on the same load. A candidate's ids, timing and (B70_Q4_PROFILE) profile
// then cost one load instead of two or three.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <print>
#include <vector>

namespace cli {

template <class E>
void ids_before_bench(E& eng, const std::vector<uint32_t>& prompt, uint32_t n, bool prefill, uint32_t chunk) {
  const auto t0 = std::chrono::steady_clock::now();
  if (prefill)
    eng.prefill(prompt, chunk);
  else
    eng.ingest(prompt);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  eng.generate(n, [](uint32_t id) {
    std::print("{:d}\n", id);
    std::fflush(stdout);
  });
  std::print(stderr, "--ids: {:d} prompt ids {} in {:.1f} ms, {:d} generated at {:.2f} t/s; the engine reset to its "
             "loaded state for --bench\n", prompt.size(), prefill ? "prefilled" : "ingested", ms, n,
             eng.last_tok_per_s());
  if constexpr (requires { eng.reset_to_load(); })
    eng.reset_to_load();
  else
    eng.reset();
}

// b70-decode --bench --prefill-length: one untimed prompt pass of the first length and its n generated ids, then the
// engine back to its loaded state, before the timed ones. Qwen4-35B-A3B one card, 4k default pass: timed first in a
// fresh process 8,979 t/s, after an untimed 32k pass alone 9,308, after a 4k pass and its 64 ids 9,697 (after a 32k
// pass and its ids 9,741). Inkling's engines have no plain generate: the pass alone (its 4k reads the same after a
// separate warm-up load).
template <class E>
void warm_prompt_pass(E& eng, const std::vector<uint32_t>& prompt, uint32_t chunk, uint32_t n) {
  eng.prefill(prompt, chunk);
  if constexpr (requires { eng.generate(n); }) eng.generate(n);
  if constexpr (requires { eng.reset_to_load(); })
    eng.reset_to_load();
  else
    eng.reset();
  std::print(stderr, "--prefill-length: one untimed {:d}-id prompt pass first, the engine reset to its loaded state\n",
             prompt.size());
}

}  // namespace cli
