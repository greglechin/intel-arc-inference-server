#pragma once
// The kernels a part of a model binds on one card, by binary and entry: each loaded at its first use and kept.
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#include "kernels/kernels.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/module.h"

namespace mqb::blocks {

class KernelSet {
 public:
  // `of_several`: the card is one of several that share the model, which may have binaries of their own with the same
  // entries and bytes (kernels::variant_for).
  KernelSet(l0::Context& ctx, bool of_several) : ctx(ctx), of_several_(of_several) {}

  static bool built(const std::string& bin) { return std::filesystem::exists(kernels::path(bin)); }
  // A kernel a start cannot do without: throws where this build has none, naming it and what asked for it.
  static void require(const std::string& bin, std::string_view asked_by) {
    if (!built(bin))
      throw std::runtime_error(std::format("{} is not built ({}), needed for {}: this build cannot serve it", bin,
                                           kernels::path(bin), asked_by));
  }
  // The entry of a binary; its arguments are set again before each launch.
  l0::Kernel& kernel(const std::string& bin, const char* entry) {
    const std::string key = bin + ":" + entry;
    const auto it = kernels_.find(key);
    if (it != kernels_.end()) return it->second;
    return kernels_.emplace(key, module(bin).kernel(entry)).first->second;
  }
  l0::Kernel& operator()(const std::string& bin, const char* entry) { return kernel(bin, entry); }
  // Whether the binary holds the entry. A binary that is missing or does not load throws, as kernel() does.
  bool has(const std::string& bin, const char* entry) {
    const std::string key = bin + ":" + entry;
    const auto it = has_.find(key);
    return it != has_.end() ? it->second : has_.emplace(key, module(bin).has(entry)).first->second;
  }

  l0::Context& ctx;

 private:
  l0::Module& module(const std::string& bin) {
    auto& mod = modules_[bin];
    if (!mod) mod = ctx.module(kernels::path(of_several_ ? kernels::variant_for("tp", bin) : bin));
    return *mod;
  }
  bool of_several_;
  std::map<std::string, std::shared_ptr<l0::Module>> modules_;
  std::map<std::string, l0::Kernel> kernels_;
  std::map<std::string, bool> has_;
};

}  // namespace mqb::blocks
