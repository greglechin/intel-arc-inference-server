// The ways the block drafter's linears run over a prompt's rows, by the packing of their weights (block.h).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "kernels/drafter/kernels.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/kernels.h"
#include "mqb/speculation/kinds/dflash/block.h"

namespace mqb::speculation::dflash {
namespace {


[[noreturn]] void too_small(size_t bytes, uint32_t rows) {
  throw std::runtime_error("dflash: a prompt chunk's scratch of " + std::to_string(bytes) + " bytes holds no " +
                           std::to_string(rows) + " rows of the drafter's context");
}

// Dense products over the weight unpacked a slab of columns at a time into the scratch (int4 as two bf16 slabs whose
// sum is the exact weight, a product with each and their sum).
class Tiled final : public WideLinear {
 public:
  Tiled(l0::Context& ctx, const kernels::drafter::Shape& s, uint32_t fc_inputs, bool int4)
      : ctx_(ctx), kernels_(ctx), v_(kernels::drafter::proj_wide_variant(s)), H_(s.H), KV_(2 * s.NKV * s.HD), fc_(fc_inputs),
        int8_(!int4) {}

  // x bf16 [m][H], the products fp32 [m][H] and [m][KV], the rest for a slab and int4's two partial products. `m` rows
  // at a time, as many as leave the widest linear a slab of 256 columns.
  Room room(const PromptBind& b) override {
    uint32_t m = b.n;
    while (m > 256 && rows_bytes(m) + slab_bytes(m, fc_, 256) > b.scratch_bytes) m = mqb::prefill::pad256(m / 2);
    if (rows_bytes(m) + slab_bytes(m, fc_, 256) > b.scratch_bytes) too_small(b.scratch_bytes, m);
    const size_t rows = mqb::prefill::pad256(m);
    void *const fc = at(b.scratch, rows * H_ * 2), *const kv = at(fc, rows * H_ * 4);
    tail_ = at(kv, rows * KV_ * 4);
    tail_bytes_ = b.scratch_bytes - rows_bytes(m);
    return {.rows = m, .x = b.scratch, .fc = fc, .kv = kv};
  }

  Sums product(Launcher&, l0::CmdList& into, const PromptBind&, const blocks::StepLinear& of, const void* x, uint32_t n,
               void* out) override {
    using mqb::prefill::arg_val, mqb::prefill::PtrArg;
    const uint32_t K = of.w.K, N = of.w.N;
    const auto* const A = static_cast<const uint16_t*>(x);
    auto* const C = static_cast<float*>(out);
    mqb::prefill::Context cx(ctx_, into);
    uint32_t cols = 1024;
    while (cols > 256 && (N % cols != 0 || slab_bytes(n, K, cols) > tail_bytes_)) cols /= 2;
    auto* const slab = static_cast<uint16_t*>(tail_);
    const size_t half = size_t(K) * cols, part = size_t(mqb::prefill::pad256(n)) * cols;
    auto* const sums = reinterpret_cast<float*>(slab + 2 * half);
    for (uint32_t c = 0; c < N; c += cols) {
      cx.launch(kernels_(v_, int8_ ? "drafter_project_wide_slab_i8" : "drafter_project_wide_slab_q4"), cols / 256, K / (int8_ ? 16 : 64), 1,
                {PtrArg(of.w.data), PtrArg(slab), arg_val(c), arg_val(K), arg_val(cols)});
      if (int8_) {
        mqb::prefill::gemm_l0(cx, kernels_, mqb::prefill::GemmBatch{n, K, cols, 1, K, cols, N, 0, 0, 0}, A, slab, C + c, /*transB=*/false);
        continue;
      }
      if (n > mqb::prefill::kPfSmallMaxRows)   // both slabs in one launch
        mqb::prefill::gemm_l0(cx, kernels_, mqb::prefill::GemmBatch{n, K, cols, 2, K, cols, cols, 0, half, part}, A, slab, sums,
                              false);
      else
        for (uint32_t i = 0; i < 2; ++i)
          mqb::prefill::gemm_l0(cx, kernels_, mqb::prefill::GemmBatch{n, K, cols, 1, K, cols, cols, 0, 0, 0}, A, slab + i * half,
                      sums + i * part, false);
      cx.launch(kernels_(v_, "drafter_project_wide_add"), cols / 256, n, 1,
                {PtrArg(sums), PtrArg(C + c), arg_val(cols), arg_val(N), arg_val(part)});
    }
    return {.scales = int8_ ? of.w.scales : out, .scaled = int8_};
  }

 private:
  size_t rows_bytes(uint32_t m) const { return size_t(mqb::prefill::pad256(m)) * (size_t(H_) * 6 + size_t(KV_) * 4); }
  size_t slab_bytes(uint32_t m, uint32_t K, uint32_t cols) const {
    return size_t(cols) * (int8_ ? size_t(K) * 2 : size_t(K) * 4 + size_t(2) * mqb::prefill::pad256(m) * 4);
  }

  l0::Context& ctx_;
  mqb::prefill::KernelCache kernels_;
  const std::string v_;
  const uint32_t H_, KV_, fc_;
  const bool int8_;
  void* tail_ = nullptr;
  size_t tail_bytes_ = 0;
};

// The weights read as they are by one launch, into bf16 rows of all its outputs, of which the wanted ones are widened.
class Packed4 final : public WideLinear {
 public:
  Packed4(const kernels::drafter::Shape& s, Kernel gemm, Kernel columns)
      : H_(s.H), KV_(2 * s.NKV * s.HD), QKV_(s.NH * s.HD + KV_), gemm_(std::move(gemm)), columns_(std::move(columns)) {}

  Room room(const PromptBind& b) override {
    const size_t bf16 = size_t(kRows) * std::max(H_, QKV_) * 2, f32 = size_t(kRows) * std::max(H_, KV_) * 4;
    if (b.scratch_bytes < bf16 + f32 + size_t(kRows) * H_ * 2) too_small(b.scratch_bytes, kRows);
    void* const sums = at(b.scratch, bf16);
    return {.rows = kRows, .x = at(sums, f32), .fc = sums, .kv = sums};
  }
  Sums product(Launcher& launch, l0::CmdList& into, const PromptBind& b, const blocks::StepLinear& of, const void* x,
               uint32_t rows, void* out) override {
    const blocks::Matrix& w = of.w;
    if (rows <= 16) {   // the few-row form
      launch(into, of, rows, x, out);
      return {};
    }
    const uint32_t all = w.of ? w.of : w.N;
    launch(into, gemm_.binary, gemm_.entry, 64, {1, all / 64}, x, w.data, w.scales, w.offsets, b.scratch, rows, w.K, all,
           w.K, all);
    launch(into, columns_.binary, columns_.entry, kernels::drafter::kWg, {(w.N +
        kernels::drafter::kWg - 1) / kernels::drafter::kWg, rows}, b.scratch, out, w.N,
           w.first, all);
    return {};
  }

 private:
  static constexpr uint32_t kRows = 64;
  const uint32_t H_, KV_, QKV_;
  const Kernel gemm_, columns_;
};

}  // namespace

std::unique_ptr<WideLinear> tiled_wide(l0::Context& ctx, const kernels::drafter::Shape& shape, uint32_t fc_inputs,
    bool int4) {
  return std::make_unique<Tiled>(ctx, shape, fc_inputs, int4);
}
std::unique_ptr<WideLinear> packed4_wide(const kernels::drafter::Shape& shape, Kernel gemm, Kernel columns) {
  return std::make_unique<Packed4>(shape, std::move(gemm), std::move(columns));
}

}  // namespace mqb::speculation::dflash
