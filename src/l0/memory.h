#pragma once
#include <cstddef>
#include <cstdint>
#include <utility>
#include "l0/context.h"

namespace l0 {
enum class MemKind { Device, Host, Shared, Reserved };
// What card memory holds: rows the kernels write and read, or weights, which are written once (compress_weights).
enum class Holds : uint8_t { Rows, Weights };

// One allocation. Device memory is not host-accessible; Host memory is
// host-resident and device-visible; Shared migrates (used for the control block).
// Host memory is the driver's own: no change of the process's pages takes it from a card in the middle of a copy. Short
// of memory the machine may swap it out, and the driver stops a card meanwhile (common/host_memory.h).
// Reserved is an address range with nothing mapped (zeVirtualMemReserve, the size rounded up to the device's page for
// it): mqb::mnemosyne::ElasticKv maps the card's physical memory into it and out of it, and unmaps it all before the range
// is freed.
class Mem {
 public:
  Mem(Context& ctx, MemKind kind, size_t bytes, size_t align = 64, Holds holds = Holds::Rows);
  // No allocation: a buffers struct's member until its constructor swaps the allocation in (the reflection walks of
  // model/qwen4/buffers.cc).
  Mem() noexcept : ctx_(nullptr), kind_(MemKind::Device), bytes_(0) {}
  ~Mem();
  Mem(Mem&& o) noexcept;
  Mem& operator=(Mem&&) = delete("a captured command list holds the buffer's address; swap() one before capture");
  Mem(const Mem&) = delete("a device buffer owns card memory; move it");
  // Exchanges the two allocations. Spelled out rather than a move-assignment, which
  // stays deleted: a captured command list bakes ptr(), so replacing an allocation in
  // place is only ever correct before any capture, and a call site should say so.
  void swap(Mem& o) noexcept {
    std::swap(ctx_, o.ctx_);
    std::swap(kind_, o.kind_);
    std::swap(bytes_, o.bytes_);
    std::swap(ptr_, o.ptr_);
    std::swap(reserved_, o.reserved_);
  }

  void* ptr() const { return ptr_; }
  size_t size() const { return bytes_; }
  MemKind kind() const { return kind_; }
  template <class T> T* as() const { return static_cast<T*>(ptr_); }

 private:
  Context* ctx_;
  MemKind kind_;
  size_t bytes_;
  void* ptr_ = nullptr;
  size_t reserved_ = 0;   // Reserved: the range's bytes
};

inline uint8_t* at(const Mem& m, size_t off) { return m.as<uint8_t>() + off; }

// The bytes from `p` to the end of the allocation it lies in; 0: the driver knows none there (a reserved range).
size_t bytes_behind(const Context& ctx, const void* p);

// From this call on, Device memory for weights (Holds::Weights, what the loader fills) is asked for with the driver's
// memory compression (`on`, the driver's default and the state before the first call) or without it (a
// ze_memory_compression_hints_ext_desc_t in the descriptor's chain). Quantised weights do not shrink, and a kernel reads
// memory the driver does not compress a little faster. Rows keep the compression: a prompt pass writes and reads them
// faster with it. One value a process: a program sets it from the model's settings before its first card allocation, and
// a drafter's weights follow its target's. The physical pages of l0::ZeVm are never compressed.
void compress_weights(bool on);
bool weights_compressed();
}  // namespace l0
