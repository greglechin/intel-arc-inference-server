#include "model/qwen38/linear_l0.h"

#include <stdexcept>
#include <string>

#include "kernels/linear/kernels.h"
#include "mqb/blocks/linear.h"
#include "mqb/prefill/block_calls.h"
#include "model/qwen38/gdn.h"
#include "mqb/prefill/gdn.h"
#include "mqb/prefill/gemm_l0.h"

namespace model::q38 {
namespace {
constexpr uint32_t kNs = kernels::linear::kPfSlabWidth;
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("model::q38::linear_l0: " + what);
}

// Shared checks do not allocate scratch or open a module: a fused call needs neither slab nor dequant.
void check_linear(const model::q38::PrefillScratch& s, const mqb::blocks::Matrix& w, uint32_t M) {
  require(w.form == mqb::blocks::Matrix::Form::Int4, "the prefill walk's linears are all int4; this one is not");
  require(w.N % kNs == 0, "N = " + std::to_string(w.N) + " is not a whole number of 1024-column slabs");
  require(w.K % 64 == 0, "K = " + std::to_string(w.K) + " is not a multiple of the group size 64");
  require(w.layout == 0 || w.layout == 1, "layout " + std::to_string(w.layout) + " is neither 0 nor 1");
  require(w.layout != 0 || w.scales != nullptr, "layout 0 weight has no independent scales allocation");
  require(M > 0 && mqb::prefill::pad256(M) <= s.chunk_cap(),
          "M = " + std::to_string(M) + " padded to 256 exceeds the " + std::to_string(s.chunk_cap()) +
              "-row scratch (the chunk cap)");
}

constexpr uint32_t kPlainRows = 2048;
// a chunk wider than kPlainRows walks with the block-store conversion and the
// N-fastest GEMM order - both bit-identical to the plain pair, which a chunk of so many keeps (past
// one wave of work-groups a slab, the plain order reads each row block of x once a wave instead
// of once a slab).
bool wide_chunk(uint32_t M) { return mqb::prefill::pad256(M) > kPlainRows; }

// The chunk's rows times the weight. The slab buffer is made where a slab is unpacked: a chunk that reads the int4 words
// as they are, or slabs held for the session, needs none.
void walk(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, mqb::blocks::PromptLinear& linear, const uint16_t* x, uint32_t M,
          void* out, uint32_t pitch) {
  const bool wide = wide_chunk(M);
  if (wide) linear.product.order = mqb::blocks::DenseProduct::Order::Columns;
  if (!linear.unpacked && !linear.direct(M)) {
    linear.slab = s.slab_buffer().ptr();
    require(s.slab_buffer().size() >= size_t(linear.w.K) * kNs * 2, "the slab buffer is smaller than [K][1024] bf16");
  }
  linear.record(mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx, mqb::prefill::Phase::kSlabGemm),
                [&](void* slab, uint32_t n0, uint32_t) {
                  mqb::blocks::unpack_int4(mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx, mqb::prefill::Phase::kSlabDequant), linear.w, slab, n0, wide);
                },
                M, s.chunk_cap(), x, out, pitch);
}
}  // namespace

void linear_l0(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const mqb::blocks::Matrix& w,
               const uint16_t* x, uint32_t M, float* out, bool bf16_out) {
  check_linear(s, w, M);
  require(out != nullptr || s.partials.size() >= size_t(mqb::prefill::pad256(M)) * w.N * 4,
          "`partials` is smaller than the [pad256(M)][N] fp32 this linear writes");
  require(!bf16_out || M > mqb::prefill::kPfSmallMaxRows, "a bf16 output needs a chunk of more than " +
                                                std::to_string(mqb::prefill::kPfSmallMaxRows) + " rows (linear_prompt_bf16)");
  mqb::blocks::PromptLinear linear{.w = w};
  linear.product.out = bf16_out ? mqb::blocks::Sums::Bf16 : mqb::blocks::Sums::F32;
  if (const l0::Mem* res = s.resident_slabs(w.data)) linear.unpacked = res->ptr();   // held for the session
  walk(cx, kc, s, linear, x, M, out ? static_cast<void*>(out) : s.partials.ptr(), w.N);
}

void linear_l0_silu(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s,
                    const mqb::blocks::Matrix& w, const uint16_t* x, uint32_t M, uint16_t* out,
                    uint32_t ldx) {
  check_linear(s, w, M);
  // The interleave is `gflat = (k/16).32 + k%16`: the linear's N columns are
  // N/2 gate||up PAIRS, so the x row this writes is exactly N/2 wide and the
  // pitch must be it. An `ldx` that is not N/2 would mean a caller whose x is
  // not this linear's output, which is a different kernel's contract.
  require(size_t(ldx) * 2 == size_t(w.N),
          "ldx = " + std::to_string(ldx) + " is not N/2 for N = " + std::to_string(w.N));
  // Every slab base is a multiple of 1024 and hence of 32, which is what makes
  // the kernel's "atom b is gate iff b is even" true of the global column too.
  static_assert(kNs % 32 == 0, "the slab width must keep the gate||up 32-column phase");
  mqb::blocks::PromptLinear linear{.w = w};
  linear.product.out = mqb::blocks::Sums::Silu;
  if (M > mqb::prefill::kPfSmallMaxRows) linear.product.silu_table = kc.silu_table(cx);
  walk(cx, kc, s, linear, x, M, out, ldx);
}

void make_resident_l0(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const mqb::blocks::Matrix& w) {
  require(w.N % kNs == 0 && (w.layout == 0 || w.layout == 1), "a resident weight is the walk's int4 linear");
  l0::Mem& m = s.make_resident_slabs(w.data, size_t(w.K) * w.N * 2);
  for (uint32_t n0 = 0; n0 < w.N; n0 += kNs)
    mqb::blocks::unpack_int4(mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx), w, m.as<uint16_t>() + size_t(n0) * w.K, n0,
                        false);
}

void make_route_slabs(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const Weights& m,
                      uint32_t first, uint32_t last) {
  const model::ModelDesc& d = *m.desc;
  if (!model::q38::ab_on_gemm(d)) return;
  for (const mqb::blocks::LayerDesc& L : d.layer_descs()) {
    if (L.index < first || L.index >= last || L.kind != mqb::blocks::LayerKind::GDN) continue;
    const mqb::blocks::Matrix ab = m.prompt_ab(L.index);
    model::q38::tiled_slab(cx, kc, s, ab.data, ab.N, d.hidden);
  }
}

}  // namespace model::q38
