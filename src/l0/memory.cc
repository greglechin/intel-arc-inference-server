#include "l0/memory.h"
#include <atomic>
#include "l0/error.h"
#include "l0/written_once.h"

namespace l0 {
namespace {
std::atomic<bool> g_compress_weights{true};
}  // namespace

size_t bytes_behind(const Context& ctx, const void* p) {
  void* base = nullptr;
  size_t size = 0;
  if (zeMemGetAddressRange(ctx.handle(), p, &base, &size) != ZE_RESULT_SUCCESS || base == nullptr) return 0;
  return size - size_t(static_cast<const std::byte*>(p) - static_cast<const std::byte*>(base));
}

void compress_weights(bool on) { g_compress_weights = on; }
bool weights_compressed() { return g_compress_weights; }

Mem::Mem(Context& ctx, MemKind kind, size_t bytes, size_t align, Holds holds)
    : ctx_(&ctx), kind_(kind), bytes_(bytes) {
  ze_device_mem_alloc_desc_t dd{};
  dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  ze_host_mem_alloc_desc_t hd{};
  hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
  // Allocations above the device's maxMemAllocSize need the relaxed-limits
  // extension; the 8 GB bandwidth probe and the 2.5 GB lm_head both do. It goes
  // on whichever descriptor the alloc call takes, so chain it onto both: Host
  // allocations only see hd, Device only dd, Shared reads it once from either.
  ze_relaxed_allocation_limits_exp_desc_t relaxed{};
  relaxed.stype = ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC;
  relaxed.flags = ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE;
  if (bytes > ctx.props().maxMemAllocSize) {
    dd.pNext = &relaxed;
    hd.pNext = &relaxed;
  }

  // Weights the driver does not compress (compress_weights): the hint heads the device descriptor's chain.
  ze_memory_compression_hints_ext_desc_t plain{};
  plain.stype = ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC;
  plain.flags = ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED;

  switch (kind) {
    case MemKind::Device:
      if (holds == Holds::Weights && !g_compress_weights) {
        plain.pNext = dd.pNext;
        dd.pNext = &plain;
      }
      ZE_CHECK(zeMemAllocDevice(ctx.handle(), &dd, bytes, align, ctx.device(), &ptr_));
      ctx.hold(bytes);
      break;
    case MemKind::Host:
      ZE_CHECK(zeMemAllocHost(ctx.handle(), &hd, bytes, align, &ptr_));
      break;
    case MemKind::Shared:
      ZE_CHECK(zeMemAllocShared(ctx.handle(), &dd, &hd, bytes, align, ctx.device(), &ptr_));
      break;
    case MemKind::Reserved: {
      size_t page = 0;
      ZE_CHECK(zeVirtualMemQueryPageSize(ctx.handle(), ctx.device(), bytes, &page));
      reserved_ = (bytes + page - 1) / page * page;   // the range reserved
      ZE_CHECK(zeVirtualMemReserve(ctx.handle(), nullptr, reserved_, &ptr_));
      break;
    }
  }
}

Mem::~Mem() {
  if (!ptr_) return;
  if (kind_ == MemKind::Reserved) {
    zeVirtualMemFree(ctx_->handle(), ptr_, reserved_);
    return;
  }
  if (kind_ == MemKind::Device) written_once::freed(ptr_, bytes_);
  zeMemFree(ctx_->handle(), ptr_);
  if (kind_ == MemKind::Device) ctx_->let_go(bytes_);
}

Mem::Mem(Mem&& o) noexcept
    : ctx_(o.ctx_), kind_(o.kind_), bytes_(o.bytes_), ptr_(o.ptr_), reserved_(o.reserved_) {
  o.ptr_ = nullptr;
}
}  // namespace l0
