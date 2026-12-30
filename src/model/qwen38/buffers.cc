#include "model/qwen38/buffers.h"

#include <cstddef>
#include <stdexcept>
#include <string_view>

#include "l0/cmdlist.h"
#include "mqb/blocks/control.h"

// Every size here comes from model/qwen38/buffer_sizes.cc - the formulas, the model
// constants they read and the arithmetic tests/model/qwen38/buffers_test.cc pins all live
// there (the memory planner adds up the same functions). What stays here
// is what is not a size: the memory kind of each allocation and the zero fills.
namespace model::q38 {
namespace gs = mqb::blocks::gpu_state;

// --- PersistentBuffers -------------------------------------------------------

PersistentBuffers::PersistentBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                                     mqb::mnemosyne::KvCache kv, l0::MemKind control_kind)
    : max_len(max_len), kv_lay(kv_layout(max_len, desc, desc.fa_layers, kv)) {
  gs::allocate<l0::Mem>(ctx, *this, sizes(max_len, desc, kv),
                        [&](std::string_view name) { return name == "control" ? control_kind : l0::MemKind::Device; });
  // A run starts from an empty GDN state, an empty conv ring, an empty KV
  // cache and pos = 0. Scratch is written before it is read every token, so
  // it is left alone. The immediate list is synchronous: the fills have
  // landed when the constructor returns.
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  zero(imm);
}

namespace {
// one K or V allocation of layout L at positions [0, end) of every layer, and at int8 their scales; the whole
// allocation, as before, once end reaches max_len.
void zero_kv(l0::CmdList& imm, l0::Mem& m, const KvLayout& L, uint32_t end) {
  if (end >= L.max_len) {
    imm.fill(m.ptr(), 0u, m.size());
    return;
  }
  if (end == 0) return;
  uint8_t* b = m.as<uint8_t>();
  for (uint32_t l = 0; l < L.layers; ++l) {
    imm.fill(b + L.rows_offset(l), 0u, size_t(end) * L.row_bytes());
    if (L.scale_row_bytes()) imm.fill(b + L.scales_offset(l), 0u, size_t(end) * L.scale_row_bytes());
  }
}
// The buffers of `b` that a reset zeroes, K and V at positions [0, kv_end).
template <class Sizes, class B>
void zero_all(B& b, l0::CmdList& imm, uint32_t kv_end) {
  gs::zero<l0::Mem, Sizes>(b, [&](l0::Mem& m) {
    if (&m == &b.kv_k || &m == &b.kv_v) zero_kv(imm, m, b.kv_lay, kv_end);
    else imm.fill(m.ptr(), 0u, m.size());
  });
}
l0::MemKind on_card(std::string_view) { return l0::MemKind::Device; }
}  // namespace

void PersistentBuffers::zero(l0::CmdList& imm, uint32_t kv_end) { zero_all<PersistentSizes>(*this, imm, kv_end); }

size_t PersistentBuffers::bytes() const { return gs::buffer_bytes<l0::Mem, PersistentSizes>(*this); }

// --- DecodeScratch -----------------------------------------------------------

DecodeScratch::DecodeScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, uint32_t rows) {
  gs::allocate<l0::Mem>(ctx, *this, sizes(max_len, desc, rows), on_card);
}

size_t DecodeScratch::bytes() const { return gs::buffer_bytes<l0::Mem, DecodeScratchSizes>(*this); }

// --- PrefillScratch ----------------------------------------------------------

PrefillScratch::PrefillScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                               uint32_t chunk_cap, uint32_t kv8_len)
    : max_len(max_len), kv8_len(kv8_len ? kv8_len : max_len), ctx_(&ctx), desc_(&desc), chunk_cap_(chunk_cap) {
  // `ids` is the one Host allocation: the host writes C ids per chunk and the device gathers embeddings from them.
  // Nothing is zero-filled: no prefill kernel reads scratch it has not first written.
  gs::allocate<l0::Mem>(ctx, *this, sizes(max_len, desc, chunk_cap),
                        [](std::string_view name) { return name == "ids" ? l0::MemKind::Host : l0::MemKind::Device; });
}

size_t PrefillScratch::bytes() const { return gs::buffer_bytes<l0::Mem, PrefillScratchSizes>(*this); }

l0::Mem& PrefillScratch::slab_buffer() {
  if (!slab)
    slab = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, sizes(max_len, *desc_, chunk_cap_).slab);
  return *slab;
}
l0::Mem& PrefillScratch::pf_s_buffer() {
  if (!pf_s)
    pf_s = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, sizes(max_len, *desc_, chunk_cap_).pf_s);
  return *pf_s;
}
l0::Mem& PrefillScratch::pf_p_buffer() {
  if (!pf_p)
    pf_p = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, sizes(max_len, *desc_, chunk_cap_).pf_p);
  return *pf_p;
}
l0::Mem& PrefillScratch::kv8_raw_buffer() {
  if (!kv8_raw) {
    const size_t bytes = sizes(kv8_len, *desc_, chunk_cap_).kv8_raw;   // one sequence's positions
    if (bytes == 0) throw std::runtime_error("int8 raw prefill scratch requires 24 query / 4 KV heads (or a TP card's 12 / 2)");
    kv8_raw = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, bytes);
  }
  return *kv8_raw;
}
l0::Mem& PrefillScratch::pf_split_buffer() {
  if (!pf_split) {
    const size_t bytes = sizes(kv8_len, *desc_, chunk_cap_).pf_split;   // one sequence's depth
    if (bytes == 0) throw std::runtime_error("the split flash's scratch requires 24 query / 4 KV heads (or a TP card's 12 / 2)");
    pf_split = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, bytes);
  }
  return *pf_split;
}
l0::Mem& PrefillScratch::gemm_slab(const void* w, size_t bytes, bool& fresh) {
  auto it = gemm_slabs_.find(w);
  fresh = it == gemm_slabs_.end();
  if (fresh) it = gemm_slabs_.try_emplace(w, *ctx_, l0::MemKind::Device, bytes).first;
  if (it->second.size() != bytes) throw std::logic_error("model::q38::PrefillScratch::gemm_slab: one weight, two sizes");
  return it->second;
}
const l0::Mem* PrefillScratch::resident_slabs(const void* w) const {
  const auto it = resident_.find(w);
  return it == resident_.end() ? nullptr : &it->second;
}
l0::Mem& PrefillScratch::make_resident_slabs(const void* w, size_t bytes) {
  return resident_.try_emplace(w, *ctx_, l0::MemKind::Device, bytes).first->second;
}
size_t PrefillScratch::resident_bytes() const {
  size_t b = 0;
  for (const auto& [w, m] : resident_) b += m.size();
  return b;
}
size_t PrefillScratch::lazy_bytes() const {
  size_t g = 0;
  for (const auto& [w, m] : gemm_slabs_) g += m.size();
  return gs::buffer_bytes<l0::Mem, PrefillLazySizes>(*this) + g;
}

// --- MtpBuffers -----------------------------------------------------

MtpBuffers::MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, mqb::mnemosyne::KvCache kv, uint32_t seqs, uint32_t shared)
    : MtpBuffers(ctx, max_len, sizes(max_len, desc, kv, seqs, shared), kv_layout(max_len, desc, 1, kv)) {}

MtpBuffers::MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& card,
                       const model::ModelDesc& head, mqb::mnemosyne::KvCache kv, uint32_t seqs, uint32_t shared)
    : MtpBuffers(ctx, max_len, tp_sizes(max_len, card, head, kv, seqs, shared), kv_layout(max_len, head, 1, kv)) {}

MtpBuffers::MtpBuffers(l0::Context& ctx, uint32_t max_len, const MtpSizes& s, const KvLayout& kv)
    : max_len(max_len), kv_lay(kv) {
  gs::allocate<l0::Mem>(ctx, *this, s,
                        [](std::string_view name) { return name == "hctl" ? l0::MemKind::Shared : l0::MemKind::Device; });
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  zero(imm);
}

void MtpBuffers::zero(l0::CmdList& imm, uint32_t kv_end) { zero_all<MtpSizes>(*this, imm, kv_end); }

size_t MtpBuffers::bytes() const { return gs::buffer_bytes<l0::Mem, MtpSizes>(*this); }

}  // namespace model::q38
