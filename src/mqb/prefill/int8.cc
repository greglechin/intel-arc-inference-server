#include "mqb/prefill/int8.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/linear/kernels.h"
#include "l0/written_once.h"
#include "mqb/blocks/linear.h"
#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/int8_signs.h"
#include "mqb/prefill/profile.h"

namespace mqb::prefill {
namespace {
constexpr uint32_t kNs = kernels::linear::kPfSlabWidth;
constexpr uint32_t kRotBlock = 1024;
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("mqb::prefill::linear_i8: " + what);
}

// What linear_prompt_int8_colmax / linear_prompt_int8_requant need of the weight: int4, either layout (or the W8A16 export's int8 layout 4),
// zero-extended 1024-k rotation blocks up to the largest K the scratch holds.
void check_weight(const mqb::blocks::Matrix& w, uint32_t max_k) {
  require(w.form == mqb::blocks::Matrix::Form::Int4, "the h8 path's linears are all int4; this one is not");
  require(w.K % 64 == 0, "K is not a whole number of int4 scale groups");
  require(int8_padded_k(w.K) <= max_k, "rotated K = " + std::to_string(int8_padded_k(w.K)) + " exceeds the int8 scratch's " +
                             std::to_string(max_k));
  require(w.layout == 0 || w.layout == 1 || w.layout == 4, "layout " + std::to_string(w.layout) + " is not 0, 1 or 4");
  require(w.layout == 1 || w.scales != nullptr, "layout 0 / 4 weight has no independent scales allocation");
}

// The walk's slab: the whole 1024-column slabs w8_slab ([max_k / 4][1024] u32, max_k x 1024 bytes)
// holds at this rotated K, at most N.
uint32_t slab_cols(uint32_t K, uint32_t N, uint32_t max_k) {
  return std::min(N, max_k / int8_padded_k(K) * kNs);
}

// Everything linear_l0's walks require, on the h8 path. `rows`: the fewer of the two
// scratches' chunk caps (the chunk's partials, Int8State's xq / xs).
void check_walk(const mqb::blocks::Matrix& w, uint32_t M, uint32_t max_k, uint32_t rows) {
  check_weight(w, max_k);
  require(w.N % kNs == 0, "N = " + std::to_string(w.N) + " is not a whole number of 1024-column slabs");
  require(M > 0 && pad256(M) <= rows,
          "M = " + std::to_string(M) + " padded to 256 exceeds the " + std::to_string(rows) +
              "-row scratch (the chunk cap)");
}

// The shared walk: the rows rotated and quantised once (`quantised`: their producer did), then the weight, as many
// 1024-column slabs of it at a time as w8_slab holds at this K (gate||up's K 5120: 3072 columns, down's 17408: 1024) -
// fewer, larger launches, the same bytes. `f32`: x is fp32 rows (fp32_operands()).
void walk(Context& cx, KernelCache& kc, Int8State& q, const mqb::blocks::Matrix& w, const void* x, uint32_t M,
          mqb::blocks::Sums out, void* to, uint32_t ldc, bool quantised, bool f32) {
  const std::pair<l0::Mem, l0::Mem>& sc = q.scales(cx, kc, w);   // cached after the first call
  const uint32_t Mp = pad256(M), Kq = int8_padded_k(w.K);
  const bool silu = out == mqb::blocks::Sums::Silu || out == mqb::blocks::Sums::SiluF32;
  require(!quantised || w.K == Kq, "a quantised linear's K is not whole rotation blocks");
  if (!quantised)
    mqb::blocks::RotatedRows{w.K, f32}.record(block_kernels(kc), block_launches(cx, Phase::kI8Quant), Mp, x,
                                          q.signs_f32(Kq).ptr(), q.xq().ptr(), q.xs().ptr());
  const l0::Mem* const res = q.resident(w.data);   // the int8 slabs held for the session
  const mqb::blocks::PromptInt8 linear{.weight = {w, q.sign_bits(Kq).ptr(), sc.second.ptr()},
                                  .scales = sc.first.ptr(),
                                  .out = out,
                                  .silu_table = silu ? kc.silu_table(cx) : nullptr,
                                  .columns = slab_cols(w.K, w.N, q.max_k()),
                                  .slab = q.w8_slab().ptr(),
                                  .unpacked = res ? res->ptr() : nullptr};
  const auto launch = [&](l0::Kernel& k, uint32_t gx, uint32_t gy) {
    block_launches(cx, k.name() == "linear_prompt_int8_requant" ? Phase::kI8Requant : Phase::kI8Gemm)(k, gx, gy);
  };
  // the residual's kernel stores the rows that are there, the others whole tiles of 256
  linear.record(block_kernels(kc), launch, out == mqb::blocks::Sums::Residual ? M : Mp, quantised ? q.rows() : q.xq().ptr(),
                quantised ? q.row_scales() : q.xs().ptr(), to, ldc);
}
}  // namespace

Int8State::Int8State(l0::Context& ctx, uint32_t max_k, uint32_t chunk_cap, bool f32_rows)
    : ctx_(ctx),
      max_k_(max_k),
      chunk_cap_(chunk_cap),
      imm_(l0::CmdList::immediate(ctx)),
      // mqb/prefill/int8_sizes.h: int8 [chunk_cap][max_k], fp32
      // [chunk_cap], u32 [max_k / 4][kNs] - the sizes the memory planner adds up.
      xq_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).xq),
      xs_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).xs),
      w8_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).w8) {
  if (f32_rows && fp32_down())
    f32_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, int8_f32_rows_bytes(max_k, chunk_cap));
}

float* Int8State::f32_rows() { return f32_ ? f32_->as<float>() : nullptr; }

const l0::Mem& Int8State::signs_f32(uint32_t K) {
  auto it = signs_.find(K);
  if (it == signs_.end()) {
    const std::vector<float> d = int8_signs(K);
    it = signs_.emplace(K, l0::Mem(ctx_, l0::MemKind::Device, d.size() * 4)).first;
    imm_.copy(it->second.ptr(), d.data(), d.size() * 4);
    l0::written_once::landed(ctx_, "the int8 prompt pass's signs", it->second.ptr(), it->second.size());
  }
  return it->second;
}

const l0::Mem& Int8State::sign_bits(uint32_t K) {
  auto it = bits_.find(K);
  if (it == bits_.end()) {
    const std::vector<uint32_t> b = int8_sign_bits(K);
    it = bits_.emplace(K, l0::Mem(ctx_, l0::MemKind::Device, b.size() * 4)).first;
    imm_.copy(it->second.ptr(), b.data(), b.size() * 4);
    l0::written_once::landed(ctx_, "the int8 prompt pass's signs", it->second.ptr(), it->second.size());
  }
  return it->second;
}

const std::pair<l0::Mem, l0::Mem>& Int8State::scales(Context& cx, KernelCache& kc,
                                                     const mqb::blocks::Matrix& w) {
  auto it = scales_.find(w.data);
  if (it != scales_.end()) return it->second;
  check_weight(w, max_k_);
  require(w.N % 16 == 0, "N = " + std::to_string(w.N) + " is not a whole number of 16-column tiles");
  // colmax[n] = float bits of max_k |(W R_K)[k, n]|, by atomic_max over blocks
  // from zero, then ws = max / 127 (1 for an all-zero column), inv = 1 / ws.
  const std::vector<uint32_t> zero(w.N, 0u);
  l0::Mem colmax(ctx_, l0::MemKind::Device, size_t{w.N} * 4);
  imm_.copy(colmax.ptr(), zero.data(), zero.size() * 4);
  const l0::Mem& bits = sign_bits(int8_padded_k(w.K));
  cx.launch(kc(kernels::linear::pf_requant_rot_variant(w.layout, w.K != int8_padded_k(w.K)),
      "linear_prompt_int8_colmax"), w.N / 16,
            int8_padded_k(w.K) / kRotBlock, 1,
            {PtrArg(w.data), PtrArg(w.layout != 1 ? w.scales : nullptr), PtrArg(bits.ptr()), PtrArg(colmax.ptr()),
             arg_val(0u), arg_val(w.N), arg_val(w.K)});
  // Profiled, its own bucket: a bare wait would leave these launches to the walk's first phase
  // wait (the "norm" row). Unprofiled, cx.wait().
  timed_wait(cx, Phase::kSetup);
  std::vector<uint32_t> mx(w.N);
  imm_.copy(mx.data(), colmax.ptr(), mx.size() * 4);
  std::vector<float> ws(w.N), inv(w.N);
  for (uint32_t n = 0; n < w.N; ++n) {
    float m;
    std::memcpy(&m, &mx[n], 4);
    ws[n] = m > 0.0f ? m / 127.0f : 1.0f;
    inv[n] = 1.0f / ws[n];
  }
  l0::Mem dws(ctx_, l0::MemKind::Device, ws.size() * 4);
  l0::Mem dinv(ctx_, l0::MemKind::Device, inv.size() * 4);
  imm_.copy(dws.ptr(), ws.data(), ws.size() * 4);
  imm_.copy(dinv.ptr(), inv.data(), inv.size() * 4);
  const std::pair<l0::Mem, l0::Mem>& kept =
      scales_.emplace(w.data, std::pair<l0::Mem, l0::Mem>(std::move(dws), std::move(dinv))).first->second;
  for (const l0::Mem* m : {&kept.first, &kept.second})
    l0::written_once::landed(ctx_, "a linear's column scales of the int8 prompt pass", m->ptr(), m->size());
  return kept;
}

l0::Mem& Int8State::xq() { return xq_; }
l0::Mem& Int8State::xs() { return xs_; }
l0::Mem& Int8State::w8_slab() { return w8_; }

size_t Int8State::bytes() const {
  size_t b = xq_.size() + xs_.size() + w8_.size() + (f32_ ? f32_->size() : 0);
  for (const auto& [ptr, p] : scales_) b += p.first.size() + p.second.size();
  return b;
}

const l0::Mem* Int8State::resident(const void* w) const {
  const auto it = resident_.find(w);
  return it == resident_.end() ? nullptr : &it->second;
}
size_t Int8State::resident_bytes(uint32_t K, uint32_t N) { return size_t(int8_padded_k(K)) * N; }
size_t Int8State::resident_bytes() const {
  size_t b = 0;
  for (const auto& [w, m] : resident_) b += m.size();
  return b;
}
void Int8State::make_resident(Context& cx, KernelCache& kc, const mqb::blocks::Matrix& w) {
  check_weight(w, max_k_);
  require(w.N % kNs == 0, "N = " + std::to_string(w.N) + " is not a whole number of 1024-column slabs");
  const std::pair<l0::Mem, l0::Mem>& sc = scales(cx, kc, w);
  const uint32_t Kq = int8_padded_k(w.K), ns = slab_cols(w.K, w.N, max_k_);
  l0::Mem& m = resident_.try_emplace(w.data, ctx_, l0::MemKind::Device, resident_bytes(w.K, w.N)).first->second;
  const mqb::blocks::RotatedColumns columns{w, sign_bits(Kq).ptr(), sc.second.ptr()};
  for (uint32_t n0 = 0; n0 < w.N; n0 += ns)   // the walk's slabs, each where the walk reads it
    columns.record(block_kernels(kc), block_launches(cx), at(m, size_t(Kq) * n0), n0, std::min(ns, w.N - n0));
}

size_t linear_i8_launches(const blocks::GemvShape& sh, uint32_t max_k) {
  const uint32_t ns = slab_cols(sh.K, sh.N, max_k);
  return 1 + 2 * size_t((sh.N + ns - 1) / ns);
}

void linear_i8(Context& cx, KernelCache& kc, const LinearRows& s, Int8State& q,
               const mqb::blocks::Matrix& w, const uint16_t* x, uint32_t M, float* out, uint16_t* resid,
               bool bf16_out, bool quantised, const float* xf) {
  const bool f32 = xf != nullptr;
  const void* const xa = f32 ? static_cast<const void*>(xf) : x;
  check_walk(w, M, q.max_k(), std::min(q.chunk_cap(), s.rows));
  if (resid) {   // the sums folded into the bf16 residual in the store, `partials` untouched
    require(!out && !bf16_out, "the residual fold replaces partials, not a tensor-parallel or bf16 output");
    return walk(cx, kc, q, w, xa, M, mqb::blocks::Sums::Residual, resid, w.N, quantised, f32);
  }
  require(out != nullptr || s.partial_bytes >= size_t(pad256(M)) * w.N * 4,
          "`partials` is smaller than the [pad256(M)][N] fp32 this linear writes");
  walk(cx, kc, q, w, xa, M, bf16_out ? mqb::blocks::Sums::Bf16 : mqb::blocks::Sums::F32, out ? out : s.partials, w.N,
       quantised, f32);
}

void linear_i8_silu(Context& cx, KernelCache& kc, const LinearRows& s, Int8State& q,
                    const mqb::blocks::Matrix& w, const uint16_t* x, uint32_t M,
                    uint16_t* out, uint32_t ldx, bool quantised, float* out_f32) {
  // partials untouched: the epilogue writes bf16 x straight into `out` (pad256(M) rows of
  // it, inside the scratch's x, which has chunk_cap rows)
  check_walk(w, M, q.max_k(), std::min(q.chunk_cap(), s.rows));
  require(size_t(ldx) * 2 == size_t(w.N),
          "ldx = " + std::to_string(ldx) + " is not N/2 for N = " + std::to_string(w.N));
  // Every slab base is a multiple of 1024 and hence of 32, which keeps the
  // kernel's "atom 0 is gate" true of the global column too.
  static_assert(kNs % 32 == 0, "the slab width must keep the gate||up 32-column phase");
  // out_f32: the epilogue's fp32 rows (fp32_down()), down's quantiser reads them
  walk(cx, kc, q, w, x, M, out_f32 ? mqb::blocks::Sums::SiluF32 : mqb::blocks::Sums::Silu,
       out_f32 ? static_cast<void*>(out_f32) : out, ldx, quantised, false);
}

}  // namespace mqb::prefill
