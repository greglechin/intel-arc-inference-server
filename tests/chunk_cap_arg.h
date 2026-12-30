// `--chunk-cap 2048|4096` anywhere on a test's command line: the rows of the prompt scratch the test makes, 2048 without
// it. The pair is removed from argv, so the test's own positional arguments are unchanged. tests/CMakeLists.txt registers
// the `_cap4096` runs with it.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace b70test {

inline uint32_t chunk_cap = 2048;

inline uint32_t take_chunk_cap_arg(int& argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--chunk-cap") != 0) continue;
    const unsigned long v = i + 1 < argc ? std::strtoul(argv[i + 1], nullptr, 10) : 0;
    if (v != 2048 && v != 4096) throw std::invalid_argument("--chunk-cap needs 2048 or 4096");
    chunk_cap = uint32_t(v);
    for (int j = i; j + 2 <= argc; ++j) argv[j] = argv[j + 2];   // drop the pair (argv[argc] stays null)
    argc -= 2;
    std::printf("prefill chunk cap: %lu (--chunk-cap)\n", v);
    break;
  }
  return chunk_cap;
}

}  // namespace b70test
