#include "kernels/media/kernels.h"
#include "mqb/media_tower/image/walk.h"

#include <cmath>
#include <cstring>
#include <utility>

#include "mqb/prefill/gemm_l0.h"

namespace mqb::media_tower::image {

using mqb::prefill::arg_val;
using mqb::prefill::PtrArg;

Scratch scratch(Cut& c, const ScratchAsk& a) {
  Scratch s;
  s.rows = pad_n(a.rows);
  s.chunk = std::min(s.rows, Scratch::kChunk);
  const size_t every = size_t(s.rows) * a.hidden, chunk = s.chunk;
  s.x = c.take(std::max(every, a.x_least) * 2);
  s.xn = c.take(std::max(every, a.xn_least) * 2);
  s.qkv = c.take(size_t(3) * a.heads * s.rows * a.head_dim * 2);
  s.slab = c.take(a.slab * 2);
  s.sums = c.take(chunk * a.sums * 4);
  s.act = c.take(chunk * a.act * 2);
  s.out = c.take(chunk * a.out * 2);
  s.in = c.take(chunk * a.in * 2);
  s.bytes = c.off;
  return s;
}

void Walk::product(const uint16_t* in, uint32_t rows, uint32_t K, const uint16_t* weight, uint32_t N) {
  const uint32_t Np = pad_n(N);
  mqb::prefill::gemm_l0(cx, kernels_, mqb::prefill::GemmBatch{rows, K, Np, 1, K, Np, Np, 0, 0, 0}, in, weight, sums(),
                   /*transB=*/false);
}

void Walk::finish(Epi e, uint32_t rows, uint32_t N, const uint16_t* bias, uint16_t* to, const uint16_t* scale) {
  l0::Kernel& k = kernel(kernels::media::epi_variant(e), "media_epilogue");
  const uint32_t Np = pad_n(kernels::media::epi_sums(e, N));
  if (e == Epi::ResidScaled)
    cx.launch(k, rows, 1, 1,
              {PtrArg(sums()), arg_val(Np), PtrArg(bias), PtrArg(to), arg_val(N), arg_val(N), PtrArg(scale)});
  else
    cx.launch(k, rows, 1, 1, {PtrArg(sums()), arg_val(Np), PtrArg(bias), PtrArg(to), arg_val(N), arg_val(N)});
}

void Walk::norm(const char* build, const uint16_t* from, uint16_t* to, const uint16_t* weight, const uint16_t* bias,
                uint32_t rows) {
  cx.launch(kernel(build, "media_layer_norm"), rows, 1, 1, {PtrArg(from), PtrArg(weight), PtrArg(bias), PtrArg(to)});
}

void Walk::embed(const char* build, uint32_t hidden, const uint16_t* bias, const uint16_t* positions, uint16_t* to,
                 uint32_t r0, uint32_t r, uint32_t h, uint32_t w) {
  cx.launch(kernel(build, "media_embed"), r, 1, 1,
            {PtrArg(sums()), arg_val(pad_n(hidden)), PtrArg(bias), PtrArg(positions), PtrArg(to), arg_val(r0),
             arg_val(h), arg_val(w)});
}

void Walk::rotate(const char* build, uint32_t hidden, const uint16_t* bias, const uint16_t* frequencies, uint32_t r0,
                  uint32_t r, uint32_t h, uint32_t w) {
  cx.launch(kernel(build, "media_qkv"), r, 1, 1,
            {PtrArg(sums()), arg_val(pad_n(3 * hidden)), PtrArg(bias), PtrArg(frequencies), PtrArg(qkv()), arg_val(r0),
             arg_val(at_.rows), arg_val(h), arg_val(w)});
}

void Walk::attend(const Body& b, const Segment& s) {
  // 1 / sqrt(head_dim) in base 2: the kernel's softmax is one of powers of two
  const float scale_log2 = float(1.0 / std::sqrt(double(b.head_dim)) * 1.4426950408889634);
  cx.launch(kernel(b.attention, "media_flash_attn"), (s.rows + b.queries - 1) / b.queries, b.heads, 1,
            {PtrArg(qkv()), PtrArg(xn()), arg_val(s.first), arg_val(s.rows), arg_val(at_.rows), arg_val(scale_log2)});
}

const uint16_t* Walk::padded(const media_tower::Input& in) {
  const size_t K = pad_k(in.dim), n = in.grid.rows();
  if (K == in.dim) return in.values.data();
  host_.resize(n * K);
  for (size_t i = 0; i < n; ++i) {
    std::memcpy(&host_[i * K], &in.values[i * in.dim], in.dim * 2);
    std::memset(&host_[i * K + in.dim], 0, (K - in.dim) * 2);
  }
  return host_.data();
}

void Walk::keep(std::vector<media_tower::Tower::Stage>* stages, std::string name, const uint16_t* from, uint32_t rows,
                uint32_t width, std::span<const Segment> runs) {
  if (!stages) return;
  stages->push_back({std::move(name), std::vector<uint16_t>(size_t(rows) * width)});
  uint16_t* to = stages->back().rows.data();
  const Segment whole{0, rows};
  if (runs.empty()) runs = {&whole, 1};
  for (const Segment& s : runs) {
    cx.copy(to + size_t(s.first) * width, from, size_t(s.rows) * width * 2);
    from += size_t(s.rows) * width;
  }
}

}  // namespace mqb::media_tower::image
