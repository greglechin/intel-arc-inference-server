#include "mqb/prefill/gemm_l0.h"

#include <cstdint>
#include <string>

#include "kernels/linear/kernels.h"

namespace mqb::prefill {
namespace {
bool aligned64(const void* p, size_t elem_bytes, size_t stride_elems, uint32_t L) {
  const auto base = reinterpret_cast<uintptr_t>(p);
  if (base % 64 != 0) return false;
  return L <= 1 || (stride_elems * elem_bytes) % 64 == 0;
}
// linear_prompt_bf16_short over the rows pad(M, 8 NA) covers: same arguments as linear_prompt_bf16's minus the batch
// strides, `ldc` carrying ldx under the SiLU epilogue.
void launch_small(Context& cx, KernelCache& kc, const PfSmallTile& t, bool silu, uint32_t M,
                  uint32_t K, uint32_t N, const uint16_t* A, const uint16_t* B, void* C, uint32_t lda,
                  uint32_t ldb, uint32_t ldc)
  pre(N % t.cols() == 0) {
  const uint32_t Mt = (M + t.rows() - 1) / t.rows() * t.rows();
  l0::Kernel& k = kc(kernels::linear::pf_gemm_small_variant(t.na, t.nb, t.sn, silu), "linear_prompt_bf16_short");
  cx.launch(k, N / t.cols(), Mt / t.rows(), 1,   // columns first (linear/prompt_bf16_short.cl)
            {PtrArg(A), PtrArg(B), PtrArg(C), arg_val(Mt), arg_val(K), arg_val(N), arg_val(lda),
             arg_val(ldb), arg_val(ldc)});
}
}  // namespace

void gemm_q4(Context& cx, KernelCache& kc, const PfSmallTile& t, uint32_t layout, bool silu, uint32_t M,
             uint32_t K, uint32_t N, const uint16_t* A, uint32_t lda, const void* qw, const void* scales,
             void* C, uint32_t ldc) {
  const bool slm = silu && t.nb == 1;
  contract_assert(!silu || t.nb % 2 == 0 || slm);   // the SiLU epilogue: paired atoms or NB1 sub-groups
  contract_assert(!slm || (layout == 0 && t.na == 8 && (t.sn == 2 || t.sn == 4)));   // SLM SiLU: A8_B1_S2/S4, layout 0
  contract_assert(aligned64(A, 2, 0, 1) && aligned64(qw, 4, 0, 1) && aligned64(C, 4, 0, 1) &&
                  (scales == nullptr || aligned64(scales, 2, 0, 1)));
  const uint32_t Mt = (M + t.rows() - 1) / t.rows() * t.rows();
  const std::string variant = slm ? kernels::linear::pf_gemm_q4_slm_variant(t.na, t.sn)
                                  : kernels::linear::pf_gemm_q4_variant(t.na, t.nb, t.sn, layout, silu);
  l0::Kernel& k = kc(variant, "linear_prompt_int4");
  cx.launch(k, N / t.cols(), Mt / t.rows(), 1,   // columns first (linear/prompt_int4.cl)
            {PtrArg(A), PtrArg(qw), PtrArg(scales), PtrArg(C), arg_val(Mt), arg_val(K), arg_val(N),
             arg_val(lda), arg_val(ldc)});
}

void gemm_l0(Context& cx, KernelCache& kc, const GemmBatch& b, const uint16_t* A,
             const uint16_t* B, float* C, bool transB, bool raster, bool bf16_c, uint32_t small_max) {
  const uint32_t M = pad256(b.M);
  const uint32_t N = transB ? pad256(b.N) : b.N;
  // untransposed B is a slab or P·V's 256 columns; the caller pads everything else
  contract_assert(N % kPfGemmTile == 0);
  contract_assert(transB ? b.ldb >= b.K : b.ldb >= N);
  contract_assert(b.ldc >= N);
  contract_assert(aligned64(A, 2, b.strideA, b.L));   // each batch's base 64-byte aligned
  contract_assert(aligned64(B, 2, b.strideB, b.L));
  contract_assert(aligned64(C, bf16_c ? 2 : 4, b.strideC, b.L));

  const uint32_t lda = uint32_t(b.lda), ldb = uint32_t(b.ldb), ldc = uint32_t(b.ldc);
  if (const PfSmallTile* t = !transB && b.L == 1 ? pf_small_tile(b.M, small_max) : nullptr) {
    launch_small(cx, kc, *t, /*silu=*/false, b.M, b.K, N, A, B, C, lda, ldb, ldc);
    return;
  }
  l0::Kernel& k = kc(bf16_c ? kernels::linear::pf_gemm_bf16c_variant(raster) : kernels::linear::pf_gemm_variant(transB,
      raster),
                     "linear_prompt_bf16");
  const uint64_t sA = b.strideA, sB = b.strideB, sC = b.strideC;
  cx.launch(k, M / kPfGemmTile, N / kPfGemmTile, b.L,
            {PtrArg(A), PtrArg(B), PtrArg(C), arg_val(M), arg_val(b.K), arg_val(N),
             arg_val(lda), arg_val(ldb), arg_val(ldc), arg_val(sA), arg_val(sB), arg_val(sC)});
}

void gemm_l0_silu(Context& cx, KernelCache& kc, const GemmBatch& b, const uint16_t* A,
                  const uint16_t* B, uint16_t* X, uint32_t ldx, bool raster, uint32_t small_max) {
  const uint32_t M = pad256(b.M);
  const uint32_t N = uint32_t(b.N);
  contract_assert(aligned64(A, 2, b.strideA, b.L) && aligned64(B, 2, b.strideB, b.L) && aligned64(X, 2, 0, 1));

  const uint32_t lda = uint32_t(b.lda), ldb = uint32_t(b.ldb);
  if (const PfSmallTile* t = pf_small_tile(b.M, small_max)) {
    launch_small(cx, kc, *t, /*silu=*/true, b.M, b.K, N, A, B, X, lda, ldb, ldx);
    return;
  }
  l0::Kernel& k = kc(kernels::linear::pf_gemm_silu_variant(raster), "linear_prompt_bf16");
  const uint64_t sA = b.strideA, sB = b.strideB, sC = 0;
  cx.launch(k, M / kPfGemmTile, N / kPfGemmTile, 1,
            {PtrArg(A), PtrArg(B), PtrArg(X), arg_val(M), arg_val(b.K), arg_val(N),
             arg_val(lda), arg_val(ldb), arg_val(ldx), arg_val(sA), arg_val(sB), arg_val(sC),
             PtrArg(kc.silu_table(cx))});
}

void route_slab(Context& cx, KernelCache& kc, const void* w, uint32_t N, uint32_t K, uint16_t* slab) {
  cx.launch(kc(kernels::linear::pf_route_slab_variant(K, N), "linear_prompt_rows_bf16_wide_slab"),
      kernels::linear::pf_route_slab_pitch(N) / 256, K / 8, 1,
            {PtrArg(w), PtrArg(slab)});
}

void tiled_gemm(Context& cx, KernelCache& kc, const uint16_t* slab, uint32_t N, uint32_t K, const uint16_t* A,
                uint32_t C, float* out) {
  const uint32_t P = kernels::linear::pf_route_slab_pitch(N);
  gemm_l0(cx, kc, GemmBatch{C, K, P, 1, K, P, P, 0, 0, 0}, A, slab, out, /*transB=*/false);
}

}  // namespace mqb::prefill
