#include "l0/memory.h"
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include "common/host_memory.h"
#include "l0/error.h"
#include "l0/written_once.h"

namespace l0 {
namespace {
std::atomic<bool> g_compress_weights{true};
std::atomic<bool> g_lock{false};
std::atomic<size_t> g_locked{0}, g_plain{0};

// ZEX_HOST_MEM_ALLOC_FLAG_USE_HOST_PTR of compute-runtime's zex_memory.h: zeMemAllocHost takes the memory at *pptr and
// maps it for every card of the context. The external system memory extension (ze_external_memmap_sysmem_ext_desc_t)
// maps it for the first card alone: a copy on the second one then fails with ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY.
constexpr ze_host_mem_alloc_flags_t kUseHostPtr = ZE_BIT(30);

// `bytes` (whole pages) at a multiple of `align`, locked against swap; null where the system refuses.
void* locked_pages(size_t bytes, size_t align) {
  // mmap aligns to a page only: `align` bytes more, cut off at both ends
  void* raw = mmap(nullptr, bytes + align, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) return nullptr;
  auto* lo = static_cast<uint8_t*>(raw);
  auto* p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(lo) + align - 1) / align * align);
  if (p > lo) munmap(lo, size_t(p - lo));
  munmap(p + bytes, size_t(lo + align - p));
  // 2 MiB pages where free memory holds them all: they lock faster than small ones. Short of it the kernel compacts
  // memory for each of them, many times slower, and a prefix restore runs the same on either.
  if (common::host_free() >= bytes) madvise(p, bytes, MADV_HUGEPAGE);
  // a child (the vision daemon started again) shares no page: sharing them would take them all from the cards
  madvise(p, bytes, MADV_DONTFORK);
  if (mlock(p, bytes) == 0) return p;
  munmap(p, bytes);
  return nullptr;
}
}  // namespace

size_t bytes_behind(const Context& ctx, const void* p) {
  void* base = nullptr;
  size_t size = 0;
  if (zeMemGetAddressRange(ctx.handle(), p, &base, &size) != ZE_RESULT_SUCCESS || base == nullptr) return 0;
  return size - size_t(static_cast<const std::byte*>(p) - static_cast<const std::byte*>(base));
}

void lock_host_memory() {
  rlimit r{};
  if (getrlimit(RLIMIT_MEMLOCK, &r) == 0 && r.rlim_cur != r.rlim_max) {
    r.rlim_cur = r.rlim_max;
    setrlimit(RLIMIT_MEMLOCK, &r);
  }
  g_lock = true;
}
HostLock host_lock() {
  rlimit r{};
  getrlimit(RLIMIT_MEMLOCK, &r);
  return {.locked = g_locked, .plain = g_plain, .limit = r.rlim_cur == RLIM_INFINITY ? SIZE_MAX : size_t(r.rlim_cur)};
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
    case MemKind::HostLocked: {
      const size_t page = size_t(sysconf(_SC_PAGESIZE)), whole = (bytes + page - 1) / page * page;
      if (void* const pages = g_lock ? locked_pages(whole, std::max(align, page)) : nullptr) {
        hd.flags = kUseHostPtr;
        ptr_ = pages;
        if (zeMemAllocHost(ctx.handle(), &hd, whole, align, &ptr_) == ZE_RESULT_SUCCESS) {
          reserved_ = whole;
          g_locked += bytes;
          break;
        }
        hd.flags = 0;
        munmap(pages, whole);
      }
      ZE_CHECK(zeMemAllocHost(ctx.handle(), &hd, bytes, align, &ptr_));
      g_plain += bytes;
      break;
    }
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
  if (kind_ != MemKind::HostLocked) return;
  if (reserved_ != 0) munmap(ptr_, reserved_);
  (reserved_ != 0 ? g_locked : g_plain) -= bytes_;
}

Mem::Mem(Mem&& o) noexcept
    : ctx_(o.ctx_), kind_(o.kind_), bytes_(o.bytes_), ptr_(o.ptr_), reserved_(o.reserved_) {
  o.ptr_ = nullptr;
}
}  // namespace l0
