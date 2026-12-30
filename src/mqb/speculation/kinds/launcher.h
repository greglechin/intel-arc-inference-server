#pragma once
// A card's kernels as a kind's recorders launch them: a binary and its entry, the work-group it is built for, the
// grid, then the arguments in the kernel's order: a pointer into card memory, a number by value, or a run of pointers
// (one argument each: a ring a block). The kernels live as long as this object, which outlives the lists recorded
// with it. A linear layer is mqb/blocks/linear.h's.
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"

namespace mqb::speculation {

class Launcher {
 public:
  struct Grid {
    uint32_t x = 1, y = 1, z = 1;
  };
  // `of_several`: mqb::blocks::KernelSet's.
  explicit Launcher(l0::Context& ctx, bool of_several = false) : kernels_(ctx, of_several) {}

  template <class... A>
  void operator()(l0::CmdList& into, const std::string& variant, const char* entry, uint32_t group, Grid g,
                  const A&... args) {
    l0::Kernel& k = kernels_.kernel(variant, entry);
    k.group_size(group);
    uint32_t i = 0;
    (set(k, i, args), ...);
    into.launch(k, g.x, g.y, g.z);
  }
  void operator()(l0::CmdList& into, const blocks::StepLinear& w, uint32_t rows, const void* x, void* out) {
    w.record(kernels_, blocks::Launch{into}, rows, x, out);
  }

 private:
  template <class T>
  static void set(l0::Kernel& k, uint32_t& i, const T& v) {
    if constexpr (std::is_convertible_v<const T&, std::span<const void* const>>) {
      for (const void* p : std::span<const void* const>(v)) k.arg_ptr(i++, p);
    } else if constexpr (std::is_convertible_v<const T&, const void*>) {
      k.arg_ptr(i++, v);
    } else {
      static_assert(sizeof(T) == 4, "a kernel's number is 32 bits here");
      k.arg(i++, v);
    }
  }

  blocks::KernelSet kernels_;
};

}  // namespace mqb::speculation
