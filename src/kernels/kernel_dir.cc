#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>

#include "kernels/kernels.h"

namespace kernels {

std::string resolve_kernel_dir(const std::string& compiled, const std::string& exe_path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::is_directory(compiled, ec)) return compiled;
  std::string beside;
  if (!exe_path.empty()) {
    const fs::path rel = fs::path(exe_path).parent_path() / ".." / "kernels";
    beside = rel.lexically_normal().string();
    const fs::path abs = fs::weakly_canonical(rel, ec);
    if (!ec && fs::is_directory(abs, ec)) return abs.string();
  }
  throw std::runtime_error("no compiled kernel directory found: looked at '" + compiled + "' and '" +
                           (beside.empty() ? std::string("<the executable's directory>/../kernels") : beside) + "'");
}

const std::string& kernel_dir() {
  static const std::string dir = [] {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    return resolve_kernel_dir(compiled_kernel_dir(), ec ? std::string() : exe.string());
  }();
  return dir;
}

namespace {
bool own_binaries_only() {   // B70_EXTRA_KERNELS=0: the variant's own binary even where an extra form is built
  const char* use_extra = std::getenv("B70_EXTRA_KERNELS");
  return use_extra && std::string(use_extra) == "0";
}
std::atomic<std::set<std::string>*> g_asked{nullptr};
void note_asked(const std::string& variant) {
  if (!g_asked.load(std::memory_order_relaxed)) return;
  static std::mutex mu;
  const std::lock_guard lock(mu);
  if (std::set<std::string>* const into = g_asked.load()) into->insert(variant);
}
}  // namespace

void record_asked(std::set<std::string>* into) { g_asked = into; }

std::string variant_path(const std::string& dir, const std::string& variant) {
  note_asked(variant);
  std::error_code ec;
  const std::string extra = dir + "/extra_" + variant + ".bin";
  if (!own_binaries_only() && std::filesystem::exists(extra, ec)) return extra;
  return dir + "/" + variant + ".bin";
}

std::string path(const std::string& variant) { return variant_path(kernel_dir(), variant); }

std::string variant_for(const std::string& dir, const std::string& use, const std::string& variant) {
  std::error_code ec;
  const std::string second = use + "_" + variant;
  note_asked(second);
  return !own_binaries_only() && std::filesystem::exists(dir + "/" + second + ".bin", ec) ? second : variant;
}

std::string variant_for(const std::string& use, const std::string& variant) {
  return own_binaries_only() ? variant : variant_for(kernel_dir(), use, variant);
}

std::vector<std::string> missing_listed(const std::string& dir) {
  std::ifstream list(dir + "/kernels.list");
  std::vector<std::string> missing;
  std::error_code ec;
  for (std::string name; std::getline(list, name);)
    if (!name.empty() && !std::filesystem::exists(dir + "/" + name + ".bin", ec)) missing.push_back(name);
  return missing;
}

void check_whole_build() {
  const std::vector<std::string> missing = missing_listed(kernel_dir());
  if (!missing.empty())
    throw std::runtime_error(std::format("kernel {} is not there ({}/{}.bin), and {} more that {}/kernels.list names: "
                                         "this build is not whole, install or build it again",
                                         missing[0], kernel_dir(), missing[0], missing.size() - 1, kernel_dir()));
}

}  // namespace kernels
