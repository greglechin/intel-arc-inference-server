#pragma once
// The binaries the build's CMake declares (add_ocloc_kernel's names, written to <build>/kernel_manifest.txt at
// configure time). A names test asks this, not the kernel directory: an incremental build directory keeps the .bin of
// a CMake line that was removed, a clean build (the release image) does not.
#include <fstream>
#include <set>
#include <string>

#include "check.h"
#include "kernels/kernels.h"

inline const std::set<std::string>& kernel_manifest() {
  static const std::set<std::string> names = [] {
    std::ifstream f(kernels::kernel_dir() + "/../kernel_manifest.txt");
    CHECK(f.good());
    std::set<std::string> s;
    for (std::string line; std::getline(f, line);) s.insert(line);
    CHECK(!s.empty());
    return s;
  }();
  return names;
}

inline bool kernel_declared(const std::string& variant) { return kernel_manifest().contains(variant); }
