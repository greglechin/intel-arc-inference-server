#pragma once
// The kernel binaries of a program on the stand-in driver (l0/ze_null.h), in place of the build's: a folder of its own, whose
// files hold their own names, so that a record names each binary. Included by the program's one source file: it defines what
// the build defines for the others (kernels::compiled_kernel_dir).
#include <errno.h>

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>

#include "kernels/kernels.h"

namespace kernels {
const char* compiled_kernel_dir() {
  static const std::string dir = [] {
    const std::filesystem::path own = std::filesystem::temp_directory_path() / program_invocation_short_name;
    std::filesystem::create_directories(own);
    return own.string();
  }();
  return dir.c_str();
}
}  // namespace kernels

namespace ze_null {
inline void make_binary(const std::filesystem::path& file) { std::ofstream(file) << file.filename().string(); }
// Before the first context, which loads support_scratch_reserve: that one, and `variants`.
inline void make_binaries(std::initializer_list<std::string> variants = {}) {
  const std::filesystem::path dir = kernels::kernel_dir();
  make_binary(dir / "support_scratch_reserve.bin");
  for (const std::string& v : variants) make_binary(dir / (v + ".bin"));
}
}  // namespace ze_null
