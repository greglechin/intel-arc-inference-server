#pragma once
#include <string>
#include "l0/context.h"

namespace l0 {
class Kernel;
// A native (ocloc-built) device binary loaded into the context.
class Module {
 public:
  Module(Context& ctx, const std::string& bin_path);
  ~Module();
  Module(const Module&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  Module& operator=(const Module&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  Kernel kernel(const char* name);
  bool has(const char* name) const;   // whether the binary holds the entry
  ze_module_handle_t handle() const { return m_; }
  const std::string& name() const { return name_; }   // the binary's file without its folder and ending

 private:
  friend class Context;   // reserve_scratch's own module, the one that does not call it
  Module() = default;
  void load(Context& ctx, const std::string& bin_path);
  ze_module_handle_t m_ = nullptr;
  std::string name_;
};
}  // namespace l0
