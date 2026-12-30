// delta/prompt_front.cl - the GDN
// front's conv1d + SiLU and q / k l2norm in one launch - against the two-launch walk it replaces in
// gdn_chunk (delta_prompt_seed, delta_prompt_conv, delta_prompt_l2norm vs delta_prompt_seed, delta_prompt_front), every byte of xb and of the
// conv ring, at Qwen3.8's heads (16 / 48: its one-card walk's delta_prompt_front_PL against
// delta_prompt_conv + delta_prompt_l2norm), C = 2048 / 100 / 64 / 37 / 1 at pos 0 and a pos past the ring's wrap.
//
// Then the front that finds the three rows in front of its first in the products' rows (<front>_CH), where the build holds
// it, against that front, every byte of xb and of the ring, on fp32 products and on bf16 words: at the first rows, where it
// reads the seed too, and from row 3 on, with the front's seed lifted from a ring that has rows 0 .. 2 and noise in its own.
// And the front with the gate's work in its launch (<front>_CHG, _CHG_AB256: a || b at pitch 128 and 256): its rows and ring
// as above, its gates and beta against delta_prompt_gate's, every byte.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/delta/kernels.h"
#include "kernels/kernels.h"
#include "pf_harness.h"

namespace {
using pf_harness::Dev;
using pf_harness::download;
using pf_harness::random_bf16;
using pf_harness::random_f32;
using pf_harness::upload;

constexpr uint32_t kRing = 32;

// One shape: the heads and the front binary that runs them.
struct Shape {
  uint32_t hk, hv;
  const char* front;
  uint32_t conv() const { return (2 * hk + hv) * 128; }
  uint32_t qkvz() const { return conv() + hv * 128; }
};

struct Out {
  std::vector<uint16_t> xb, ring;
  std::vector<uint32_t> gates{}, beta{};   // fp32 words, of a launch with the gate's work
};

Out run(Dev& d, const Shape& sh, bool front, uint32_t pos, uint32_t C, const std::vector<float>& qkvz, const std::vector<float>& w,
        const std::vector<uint16_t>& ring0) {
  const uint32_t kHk = sh.hk, kConv = sh.conv();
  l0::Mem qb = upload(d.ctx, d.imm, qkvz), wb = upload(d.ctx, d.imm, w), rb = upload(d.ctx, d.imm, ring0);
  l0::Mem sb(d.ctx, l0::MemKind::Device, size_t(3) * kConv * 2), xb(d.ctx, l0::MemKind::Device, size_t(C) * kConv * 2);
  l0::Module cm(d.ctx, kernels::path(kernels::delta::pf_gdn_conv_variant(sh.hk, sh.hv)));
  l0::Module fm(d.ctx, kernels::path(sh.front));
  l0::Kernel seed = cm.kernel("delta_prompt_seed"), conv = cm.kernel("delta_prompt_conv"), l2 = cm.kernel("delta_prompt_l2norm"),
             fr = fm.kernel("delta_prompt_front");
  seed.group_size(256);
  seed.arg_ptr(0, rb.ptr());
  seed.arg_ptr(1, sb.ptr());
  seed.arg<uint32_t>(2, pos);
  d.run(seed, kConv / 256, 1);
  l0::Kernel& k = front ? fr : conv;
  k.group_size(256);
  k.arg_ptr(0, qb.ptr());
  k.arg_ptr(1, sb.ptr());
  k.arg_ptr(2, wb.ptr());
  k.arg_ptr(3, xb.ptr());
  k.arg_ptr(4, rb.ptr());
  k.arg<uint32_t>(5, pos);
  k.arg<uint32_t>(6, C);
  d.run(k, kConv / 256, front ? (C + 31) / 32 : (C + 127) / 128);
  if (!front) {
    l2.group_size(128);
    l2.arg_ptr(0, xb.ptr());
    l2.arg<uint32_t>(1, C);
    d.run(l2, 2 * kHk, C);
  }
  Out o;
  o.xb.resize(size_t(C) * kConv);
  o.ring.resize(ring0.size());
  download(d.imm, o.xb, xb);
  download(d.imm, o.ring, rb);
  return o;
}

bool built(const std::string& binary) {
  return std::filesystem::exists(kernels::variant_path(kernels::kernel_dir(), binary));
}

// One launch of `binary` over the `C` rows of the products from row `first` on, row 0 at position `pos`; `T`: float, or
// uint16_t for bf16 words. `before`: the front's last argument, the rows it reads in front of the first; -1: it has none.
// `ab`: a || b's rows from row `first` on, for a front that has the gate's work.
template <class T>
Out launch(Dev& d, const Shape& sh, const std::string& binary, int before, uint32_t pos, uint32_t first, uint32_t C,
           const std::vector<T>& qkvz, const std::vector<float>& w, const std::vector<uint16_t>& ring0,
           const std::vector<float>* ab = nullptr) {
  const uint32_t conv = sh.conv(), at = pos + first;
  l0::Mem qb = upload(d.ctx, d.imm, qkvz), wb = upload(d.ctx, d.imm, w), rb = upload(d.ctx, d.imm, ring0);
  l0::Mem sb = upload(d.ctx, d.imm, random_bf16(size_t(3) * conv, 11, -9.0f, 9.0f));
  l0::Mem xb(d.ctx, l0::MemKind::Device, size_t(C) * conv * 2);
  l0::Module cm(d.ctx, kernels::path(kernels::delta::pf_gdn_conv_variant(sh.hk, sh.hv))), fm(d.ctx, kernels::path(binary));
  l0::Kernel seed = cm.kernel("delta_prompt_seed"), k = fm.kernel(ab ? "delta_prompt_front_gate" : "delta_prompt_front");
  if (before <= 0) {
    seed.group_size(256);
    seed.arg_ptr(0, rb.ptr());
    seed.arg_ptr(1, sb.ptr());
    seed.arg<uint32_t>(2, at);
    d.run(seed, conv / 256, 1);
  }
  k.group_size(256);
  k.arg_ptr(0, qb.as<T>() + size_t(first) * sh.qkvz());
  k.arg_ptr(1, sb.ptr());
  k.arg_ptr(2, wb.ptr());
  k.arg_ptr(3, xb.ptr());
  k.arg_ptr(4, rb.ptr());
  k.arg<uint32_t>(5, at);
  k.arg<uint32_t>(6, C);
  if (before >= 0) k.arg<uint32_t>(7, uint32_t(before));
  Out o;
  if (ab) {
    const l0::Mem a = upload(d.ctx, d.imm, *ab);
    const l0::Mem g(d.ctx, l0::MemKind::Device, size_t(C) * sh.hv * 4), b(d.ctx, l0::MemKind::Device, size_t(C) * sh.hv * 4);
    k.arg_ptr(8, a.ptr());
    k.arg_ptr(9, g.ptr());
    k.arg_ptr(10, b.ptr());
    d.run(k, conv / 256 + sh.hv / 8, (C + 63) / 64 * 2);
    o.gates.resize(size_t(C) * sh.hv), o.beta.resize(size_t(C) * sh.hv);
    download(d.imm, o.gates, g);
    download(d.imm, o.beta, b);
  } else {
    d.run(k, conv / 256, (C + 31) / 32);
  }
  o.xb.resize(size_t(C) * conv);
  o.ring.resize(ring0.size());
  download(d.imm, o.xb, xb);
  download(d.imm, o.ring, rb);
  return o;
}

// The gates and beta of `C` rows of a || b at `pitch`, by the gate's own launch.
Out gate(Dev& d, const Shape& sh, uint32_t pitch, uint32_t C, const std::vector<float>& ab, const std::vector<float>& w) {
  const std::string binary = pitch == 128 ? kernels::delta::pf_gdn_conv_variant(sh.hk, sh.hv)
                                          : kernels::delta::pf_gdn_gate_gemm_variant(sh.hk, sh.hv, pitch);
  const l0::Mem a = upload(d.ctx, d.imm, ab), s = upload(d.ctx, d.imm, w);
  const l0::Mem g(d.ctx, l0::MemKind::Device, size_t(C) * sh.hv * 4), b(d.ctx, l0::MemKind::Device, size_t(C) * sh.hv * 4);
  l0::Module m(d.ctx, kernels::path(binary));
  l0::Kernel k = m.kernel("delta_prompt_gate");
  k.group_size(64);
  k.arg_ptr(0, a.ptr());
  k.arg_ptr(1, s.ptr());
  k.arg_ptr(2, g.ptr());
  k.arg_ptr(3, b.ptr());
  k.arg<uint32_t>(4, C);
  d.run(k, sh.hv, (C + 63) / 64);
  Out o;
  o.gates.resize(size_t(C) * sh.hv), o.beta.resize(size_t(C) * sh.hv);
  download(d.imm, o.gates, g);
  download(d.imm, o.beta, b);
  return o;
}

template <class T>
void chained(Dev& d, const Shape& sh, const std::vector<T>& qkvz, uint32_t pos, uint32_t rows, const std::vector<float>& w,
             std::vector<uint16_t> ring0) {
  const std::string front = sh.front;
  for (uint32_t r = 0; r < std::min(rows, 3u); ++r)   // rows 0 .. 2, as the call that ran them left them
    for (uint32_t c = 0; c < sh.conv(); ++c) {
      const T x = qkvz[size_t(r) * sh.qkvz() + c];
      uint16_t& word = ring0[size_t((pos + r) % kRing) * sh.conv() + c];
      if constexpr (sizeof(T) == 2) word = x;
      else word = common::f32_to_bf16(x);
    }
  for (const char* const tail : {"_CH", "_CHG", "_CHG_AB256"}) {
    const std::string chain = front + tail;
    if (!built(chain)) {
      std::printf("%s: not built\n", chain.c_str());
      continue;
    }
    const uint32_t pitch = chain.ends_with("_AB256") ? 256 : 128;
    for (const uint32_t first : {0u, 3u}) {
      if (first >= rows) continue;
      const uint32_t C = rows - first;
      const bool gated = chain.find("_CHG") != std::string::npos;
      const std::vector<float> ab = random_f32(size_t(C) * pitch, 200 + C, 0.0f, 3.0f);
      const Out a = launch(d, sh, front, -1, pos, first, C, qkvz, w, ring0),
                b = launch(d, sh, chain, int(first), pos, first, C, qkvz, w, ring0, gated ? &ab : nullptr),
                g = gated ? gate(d, sh, pitch, C, ab, w) : Out{};
      const bool rows_same = a.xb == b.xb && a.ring == b.ring, gates_same = g.gates == b.gates && g.beta == b.beta;
      std::printf("%s pos %u, rows %u .. %u: rows and ring %s, gates and beta %s\n", chain.c_str(), pos, first, rows,
                  rows_same ? "bitwise" : "DIFFER", !gated ? "-" : gates_same ? "bitwise" : "DIFFER");
      CHECK(rows_same);
      CHECK(gates_same);
    }
  }
}
}  // namespace

int main() {
  Dev d;
  for (const Shape& sh : {Shape{16, 48, "delta_prompt_front_PL"}}) {
    std::vector<float> w = random_f32(size_t(sh.conv()) * 4, 3, 0.0f, 0.5f);
    // behind the taps, as in the layer's small block: a decay of -4 to -1 a value head, then its bias
    for (uint32_t h = 0; h < sh.hv; ++h) w.push_back(-1.0f - 3.0f * float(h) / float(sh.hv));
    for (uint32_t h = 0; h < sh.hv; ++h) w.push_back(-4.0f + 0.1f * float(h));
    const std::vector<uint16_t> ring0 = random_bf16(size_t(kRing) * sh.conv(), 7, -2.0f, 2.0f);
    for (uint32_t pos : {0u, 4093u})
      for (uint32_t C : {2048u, 100u, 64u, 37u, 1u}) {
        const std::vector<float> qkvz = random_f32(size_t(C) * sh.qkvz(), 100 + C + pos, 0.0f, 1.0f);
        const Out a = run(d, sh, false, pos, C, qkvz, w, ring0), b = run(d, sh, true, pos, C, qkvz, w, ring0);
        size_t dx = 0, dr = 0;
        for (size_t i = 0; i < a.xb.size(); ++i) dx += a.xb[i] != b.xb[i];
        for (size_t i = 0; i < a.ring.size(); ++i) dr += a.ring[i] != b.ring[i];
        std::printf("%s pos %u C %u: xb %zu of %zu, ring %zu differing words (front vs conv + l2norm)\n", sh.front, pos,
                    C, dx, a.xb.size(), dr);
        CHECK_EQ(dx, size_t{0});
        CHECK_EQ(dr, size_t{0});
        chained(d, sh, qkvz, pos, C, w, ring0);
        std::vector<uint16_t> words(qkvz.size());
        for (size_t i = 0; i < words.size(); ++i) words[i] = common::f32_to_bf16(qkvz[i]);
        chained(d, Shape{sh.hk, sh.hv, "delta_prompt_front_PB"}, words, pos, C, w, ring0);
      }
  }
  std::puts("gdn_front_test OK");
  return 0;
}
