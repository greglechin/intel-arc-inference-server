// pf_norm_fused.cl's
// pf_res_norm - the residual fold and the RMSNorm in one launch - against the two-launch walk it replaces
// (pf_res_fold + pf_norm_finish), every byte of the residual and of x, at the hidden size given on the command line
// (Qwen4-35B-A3B 2048, Qwen3.8 5120), S_PREV 0 and 1, M = 2048 (a chunk) and M = 37 (a ragged tail), on random rows of a
// residual stream's magnitudes.
//
// with `mtp` after the hidden size (the MTP head's prompt-pass forms, built with the head): the ZERO_RESID
// form (_Z) against pf_res_fold _Z + pf_norm_finish, and pf_mtp_front against the five launches it replaces -
// pf_embed_gather, then pf_res_fold SP0 + pf_norm_finish at X_STRIDE 2K over the embedding rows and over the hidden
// rows (into x's two halves) - every byte of x, and of the residual for _Z.
//
// At 5120 also pf_res_norm_quant (NORM_QUANT, the int8 prompt pass's post-attention norm) against pf_res_norm then
// pf_quant_had over its rows: every byte of the residual, the int8 words and the row scales, S_PREV 0 and 1, M = 4096
// and 37; and pf_norm_finish_quant (the tp unit's form, over pf_res_fold's sums) against pf_norm_finish then
// pf_quant_had. `--time` after the hidden size times the pairs against the fused launches at 4096 rows.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <functional>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "pf_harness.h"
#include "runtime/prefill/int8_signs.h"

namespace {
using pf_harness::Dev;
using pf_harness::download;
using pf_harness::random_bf16;
using pf_harness::random_f32;
using pf_harness::upload;

constexpr uint32_t kG = 20;
uint32_t kK = 2048;   // the hidden size, from argv

struct Out {
  std::vector<uint16_t> resid, x;
};

Out two_launch(Dev& d, uint32_t M, uint32_t SP, const std::vector<float>& partials,
               const std::vector<uint16_t>& resid, const std::vector<float>& w, bool zero = false) {
  l0::Mem pb = upload(d.ctx, d.imm, partials), rb = upload(d.ctx, d.imm, resid), wb = upload(d.ctx, d.imm, w);
  l0::Mem sb(d.ctx, l0::MemKind::Device, size_t(kG) * M * 4), xb(d.ctx, l0::MemKind::Device, size_t(M) * kK * 2);
  l0::Module fm(d.ctx, kernels::path(zero ? kernels::pf_res_fold_zero_variant(kK, kG)
                                           : kernels::pf_res_fold_variant(kK, SP, kG)));
  l0::Module nm(d.ctx, kernels::path(kernels::pf_norm_finish_variant(kK, kG, kG)));
  l0::Kernel fold = fm.kernel("pf_res_fold"), fin = nm.kernel("pf_norm_finish");
  fold.group_size(256);
  fin.group_size(256);
  fold.arg_ptr(0, pb.ptr());
  fold.arg_ptr(1, rb.ptr());
  fold.arg_ptr(2, sb.ptr());
  fold.arg<uint32_t>(3, M);
  fin.arg_ptr(0, sb.ptr());
  fin.arg_ptr(1, rb.ptr());
  fin.arg_ptr(2, wb.ptr());
  fin.arg_ptr(3, xb.ptr());
  fin.arg<uint32_t>(4, M);
  d.run2(fold, kG, M, fin, kG, M);
  Out o;
  o.resid.resize(size_t(M) * kK);
  o.x.resize(o.resid.size());
  download(d.imm, o.resid, rb);
  download(d.imm, o.x, xb);
  return o;
}

Out fused(Dev& d, uint32_t M, uint32_t SP, const std::vector<float>& partials, const std::vector<uint16_t>& resid,
          const std::vector<float>& w, bool zero = false) {
  l0::Mem pb = upload(d.ctx, d.imm, partials), rb = upload(d.ctx, d.imm, resid), wb = upload(d.ctx, d.imm, w);
  l0::Mem xb(d.ctx, l0::MemKind::Device, size_t(M) * kK * 2);
  l0::Module m(d.ctx, kernels::path(zero ? kernels::pf_res_norm_zero_variant(kK, kG)
                                          : kernels::pf_res_norm_variant(kK, SP, kG)));
  l0::Kernel k = m.kernel("pf_res_norm");
  k.group_size(256);
  k.arg_ptr(0, pb.ptr());
  k.arg_ptr(1, rb.ptr());
  k.arg_ptr(2, wb.ptr());
  k.arg_ptr(3, xb.ptr());
  k.arg<uint32_t>(4, M);
  d.run(k, 1, M);
  Out o;
  o.resid.resize(size_t(M) * kK);
  o.x.resize(o.resid.size());
  download(d.imm, o.resid, rb);
  download(d.imm, o.x, xb);
  return o;
}

void check_case(Dev& d, uint32_t M, uint32_t SP, bool zero = false) {
  const std::vector<float> partials = random_f32(size_t(M) * kK, 11 + M + SP, 0.0f, 0.5f);
  const std::vector<uint16_t> resid = random_bf16(size_t(M) * kK, 23 + M + SP, -4.0f, 4.0f);
  const std::vector<float> w = random_f32(kK, 5, 1.0f, 0.2f);
  const Out a = two_launch(d, M, SP, partials, resid, w, zero), b = fused(d, M, SP, partials, resid, w, zero);
  size_t dr = 0, dx = 0;
  for (size_t i = 0; i < a.resid.size(); ++i) {
    dr += a.resid[i] != b.resid[i];
    dx += a.x[i] != b.x[i];
  }
  std::printf("pf_res_norm K%u SP%u%s M=%u: resid %zu, x %zu differing words of %zu (fused vs fold + finish)\n", kK,
              SP, zero ? " _Z" : "", M, dr, dx, a.x.size());
  CHECK_EQ(dr, size_t{0});
  CHECK_EQ(dx, size_t{0});
}
// the head's front, x [M][2K] - the five launches against pf_mtp_front.
std::vector<uint16_t> front_five(Dev& d, uint32_t M, const l0::Mem& ids, const l0::Mem& embed, const l0::Mem& hid,
                                 const l0::Mem& we, const l0::Mem& wh) {
  l0::Mem rb(d.ctx, l0::MemKind::Device, size_t(M) * kK * 2), sb(d.ctx, l0::MemKind::Device, size_t(kG) * M * 4);
  l0::Mem xb(d.ctx, l0::MemKind::Device, size_t(M) * kK * 4);
  l0::Module gm(d.ctx, kernels::path(kernels::pf_embed_gather_variant(kK)));
  l0::Module fm(d.ctx, kernels::path(kernels::pf_res_fold_variant(kK, 0, kG)));
  l0::Module nm(d.ctx, kernels::path(kernels::pf_norm_finish_strided_variant(kK, kG, kG, 2 * kK)));
  l0::Kernel gather = gm.kernel("pf_embed_gather");
  gather.group_size(256);
  gather.arg_ptr(0, ids.ptr());
  gather.arg_ptr(1, embed.ptr());
  gather.arg_ptr(2, rb.ptr());
  gather.arg<uint32_t>(3, M);
  d.run(gather, 1, M);
  auto norm = [&](const void* rows, const void* w, void* out) {
    l0::Kernel fold = fm.kernel("pf_res_fold"), fin = nm.kernel("pf_norm_finish");
    fold.group_size(256);
    fin.group_size(256);
    fold.arg_ptr(0, nullptr);
    fold.arg_ptr(1, rows);
    fold.arg_ptr(2, sb.ptr());
    fold.arg<uint32_t>(3, M);
    fin.arg_ptr(0, sb.ptr());
    fin.arg_ptr(1, rows);
    fin.arg_ptr(2, w);
    fin.arg_ptr(3, out);
    fin.arg<uint32_t>(4, M);
    d.run2(fold, kG, M, fin, kG, M);
  };
  norm(rb.ptr(), we.ptr(), xb.ptr());
  norm(hid.ptr(), wh.ptr(), static_cast<uint16_t*>(xb.ptr()) + kK);
  std::vector<uint16_t> x(size_t(M) * kK * 2);
  download(d.imm, x, xb);
  return x;
}

std::vector<uint16_t> front_one(Dev& d, uint32_t M, const l0::Mem& ids, const l0::Mem& embed, const l0::Mem& hid,
                                const l0::Mem& we, const l0::Mem& wh) {
  l0::Mem xb(d.ctx, l0::MemKind::Device, size_t(M) * kK * 4);
  l0::Module m(d.ctx, kernels::path(kernels::pf_mtp_front_variant(kK, kG)));
  l0::Kernel k = m.kernel("pf_mtp_front");
  k.group_size(256);
  k.arg_ptr(0, ids.ptr());
  k.arg_ptr(1, embed.ptr());
  k.arg_ptr(2, hid.ptr());
  k.arg_ptr(3, we.ptr());
  k.arg_ptr(4, wh.ptr());
  k.arg_ptr(5, xb.ptr());
  k.arg<uint32_t>(6, M);
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  list.launch(k, 1, M, 2);
  list.close();
  d.q.execute(list, &d.fence);
  d.fence.wait();
  std::vector<uint16_t> x(size_t(M) * kK * 2);
  download(d.imm, x, xb);
  return x;
}

void check_front(Dev& d, uint32_t M) {
  constexpr uint32_t kRows = 97;   // a small embedding table: the ids index it, the gather's VOCAB only bounds them
  std::vector<uint32_t> ids(M);
  for (uint32_t i = 0; i < M; ++i) ids[i] = (i * 7919u + 13u) % kRows;
  l0::Mem ib = upload(d.ctx, d.imm, ids);
  l0::Mem eb = upload(d.ctx, d.imm, random_bf16(size_t(kRows) * kK, 31 + M, -0.1f, 0.1f));
  l0::Mem hb = upload(d.ctx, d.imm, random_bf16(size_t(M) * kK, 37 + M, -4.0f, 4.0f));
  l0::Mem web = upload(d.ctx, d.imm, random_f32(kK, 41, 1.0f, 0.2f));
  l0::Mem whb = upload(d.ctx, d.imm, random_f32(kK, 43, 1.0f, 0.2f));
  const std::vector<uint16_t> a = front_five(d, M, ib, eb, hb, web, whb), b = front_one(d, M, ib, eb, hb, web, whb);
  size_t dx = 0;
  for (size_t i = 0; i < a.size(); ++i) dx += a[i] != b[i];
  std::printf("pf_mtp_front K%u M=%u: x %zu differing words of %zu (one launch vs gather + 2 x (fold + finish))\n", kK,
              M, dx, a.size());
  CHECK_EQ(dx, size_t{0});
}
}  // namespace

// pf_res_norm + pf_quant_had (the walk before) against pf_res_norm_quant: the residual, xq and xs.
struct QOut {
  std::vector<uint16_t> resid;
  std::vector<int8_t> xq;
  std::vector<float> xs;
};
// us a repetition of `rec` over 50 repetitions in one list, the mean of two timed runs after a warm one.
double time_us(Dev& d, const std::function<void(l0::CmdList&)>& rec) {
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  for (int i = 0; i < 50; ++i) rec(list);
  list.close();
  double t = 0;
  for (int r = 0; r < 3; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(list, &d.fence);
    d.fence.wait();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50;
    if (r > 0) t += us / 2;
  }
  return t;
}
void check_quant(Dev& d, uint32_t M, uint32_t SP, bool timing) {
  const std::vector<float> partials = random_f32(size_t(M) * kK, 31 + M + SP, 0.0f, 0.5f);
  const std::vector<uint16_t> resid = random_bf16(size_t(M) * kK, 43 + M + SP, -4.0f, 4.0f);
  const std::vector<float> w = random_f32(kK, 7, 1.0f, 0.2f);
  const std::vector<float> sg = runtime::prefill::int8_signs(kK);
  l0::Mem pb = upload(d.ctx, d.imm, partials), wb = upload(d.ctx, d.imm, w), sgb = upload(d.ctx, d.imm, sg);
  l0::Mem rb0 = upload(d.ctx, d.imm, resid), rb1 = upload(d.ctx, d.imm, resid);
  l0::Mem xb(d.ctx, l0::MemKind::Device, size_t(M) * kK * 2);
  l0::Mem q0(d.ctx, l0::MemKind::Device, size_t(M) * kK), q1(d.ctx, l0::MemKind::Device, size_t(M) * kK);
  l0::Mem s0(d.ctx, l0::MemKind::Device, size_t(M) * 4), s1(d.ctx, l0::MemKind::Device, size_t(M) * 4);
  l0::Module nm(d.ctx, kernels::path(kernels::pf_res_norm_variant(kK, SP, kG)));
  l0::Module qm(d.ctx, kernels::path(kernels::pf_quant_had_variant(kK)));
  l0::Module fm(d.ctx, kernels::path(kernels::pf_res_norm_quant_variant(kK, SP, kG)));
  l0::Kernel norm = nm.kernel("pf_res_norm"), quant = qm.kernel("pf_quant_had"), fused = fm.kernel("pf_res_norm_quant");
  const uint32_t lanes = 16 * (kK / 1024);
  norm.group_size(256);
  quant.group_size(lanes);
  fused.group_size(lanes);
  norm.arg_ptr(0, pb.ptr());
  norm.arg_ptr(1, rb0.ptr());
  norm.arg_ptr(2, wb.ptr());
  norm.arg_ptr(3, xb.ptr());
  norm.arg<uint32_t>(4, M);
  quant.arg_ptr(0, xb.ptr());
  quant.arg_ptr(1, sgb.ptr());
  quant.arg_ptr(2, q0.ptr());
  quant.arg_ptr(3, s0.ptr());
  quant.arg<uint32_t>(4, kK);
  fused.arg_ptr(0, pb.ptr());
  fused.arg_ptr(1, rb1.ptr());
  fused.arg_ptr(2, wb.ptr());
  fused.arg_ptr(3, sgb.ptr());
  fused.arg_ptr(4, q1.ptr());
  fused.arg_ptr(5, s1.ptr());
  fused.arg<uint32_t>(6, M);
  d.run2(norm, 1, M, quant, M, 1);
  d.run(fused, 1, M);
  QOut a, b;
  for (QOut* o : {&a, &b}) {
    o->resid.resize(size_t(M) * kK);
    o->xq.resize(size_t(M) * kK);
    o->xs.resize(M);
  }
  download(d.imm, a.resid, rb0);
  download(d.imm, b.resid, rb1);
  download(d.imm, a.xq, q0);
  download(d.imm, b.xq, q1);
  download(d.imm, a.xs, s0);
  download(d.imm, b.xs, s1);
  size_t dr = 0, dq = 0, ds = 0;
  for (size_t i = 0; i < a.resid.size(); ++i) dr += a.resid[i] != b.resid[i];
  for (size_t i = 0; i < a.xq.size(); ++i) dq += a.xq[i] != b.xq[i];
  for (uint32_t i = 0; i < M; ++i) ds += std::memcmp(&a.xs[i], &b.xs[i], 4) != 0;
  std::printf("pf_res_norm_quant K%u SP%u M=%u: resid %zu, int8 %zu of %zu, scales %zu of %u differ "
              "(fused vs pf_res_norm + pf_quant_had)\n", kK, SP, M, dr, dq, a.xq.size(), ds, M);
  CHECK_EQ(dr, size_t{0});
  CHECK_EQ(dq, size_t{0});
  CHECK_EQ(ds, size_t{0});
  if (timing) {
    const double ta = time_us(d, [&](l0::CmdList& l) { l.launch(norm, 1, M); l.launch(quant, M, 1); });
    const double tb = time_us(d, [&](l0::CmdList& l) { l.launch(fused, 1, M); });
    const double ta2 = time_us(d, [&](l0::CmdList& l) { l.launch(norm, 1, M); l.launch(quant, M, 1); });
    const double tb2 = time_us(d, [&](l0::CmdList& l) { l.launch(fused, 1, M); });
    std::printf("  time SP%u M=%u: norm + quant %.1f / %.1f us, fused %.1f / %.1f us\n", SP, M, ta, ta2, tb, tb2);
  }
}

// pf_res_fold (the norm sums) then pf_norm_finish + pf_quant_had (the tp unit's walk before) against
// pf_res_fold then pf_norm_finish_quant: the int8 words and the row scales.
void check_finish_quant(Dev& d, uint32_t M, bool timing) {
  const std::vector<float> partials = random_f32(size_t(M) * kK, 51 + M, 0.0f, 0.5f);
  const std::vector<uint16_t> resid = random_bf16(size_t(M) * kK, 53 + M, -4.0f, 4.0f);
  const std::vector<float> w = random_f32(kK, 9, 1.0f, 0.2f);
  const std::vector<float> sg = runtime::prefill::int8_signs(kK);
  l0::Mem pb = upload(d.ctx, d.imm, partials), wb = upload(d.ctx, d.imm, w), sgb = upload(d.ctx, d.imm, sg);
  l0::Mem rb = upload(d.ctx, d.imm, resid);
  l0::Mem sb(d.ctx, l0::MemKind::Device, size_t(kG) * M * 4), xb(d.ctx, l0::MemKind::Device, size_t(M) * kK * 2);
  l0::Mem q0(d.ctx, l0::MemKind::Device, size_t(M) * kK), q1(d.ctx, l0::MemKind::Device, size_t(M) * kK);
  l0::Mem s0(d.ctx, l0::MemKind::Device, size_t(M) * 4), s1(d.ctx, l0::MemKind::Device, size_t(M) * 4);
  l0::Module fm(d.ctx, kernels::path(kernels::pf_res_fold_variant(kK, 1, kG)));
  l0::Module nm(d.ctx, kernels::path(kernels::pf_norm_finish_variant(kK, kG, kG)));
  l0::Module qm(d.ctx, kernels::path(kernels::pf_quant_had_variant(kK)));
  l0::Module um(d.ctx, kernels::path(kernels::pf_norm_finish_quant_variant(kK, kG)));
  l0::Kernel fold = fm.kernel("pf_res_fold"), fin = nm.kernel("pf_norm_finish"), quant = qm.kernel("pf_quant_had"),
             fused = um.kernel("pf_norm_finish_quant");
  const uint32_t lanes = 16 * (kK / 1024);
  fold.group_size(256);
  fin.group_size(256);
  quant.group_size(lanes);
  fused.group_size(lanes);
  fold.arg_ptr(0, pb.ptr());
  fold.arg_ptr(1, rb.ptr());
  fold.arg_ptr(2, sb.ptr());
  fold.arg<uint32_t>(3, M);
  d.run(fold, kG, M);   // the residual and the sums both forms read
  fin.arg_ptr(0, sb.ptr());
  fin.arg_ptr(1, rb.ptr());
  fin.arg_ptr(2, wb.ptr());
  fin.arg_ptr(3, xb.ptr());
  fin.arg<uint32_t>(4, M);
  quant.arg_ptr(0, xb.ptr());
  quant.arg_ptr(1, sgb.ptr());
  quant.arg_ptr(2, q0.ptr());
  quant.arg_ptr(3, s0.ptr());
  quant.arg<uint32_t>(4, kK);
  fused.arg_ptr(0, sb.ptr());
  fused.arg_ptr(1, rb.ptr());
  fused.arg_ptr(2, wb.ptr());
  fused.arg_ptr(3, sgb.ptr());
  fused.arg_ptr(4, q1.ptr());
  fused.arg_ptr(5, s1.ptr());
  fused.arg<uint32_t>(6, M);
  d.run2(fin, kG, M, quant, M, 1);
  d.run(fused, 1, M);
  QOut a, b;
  for (QOut* o : {&a, &b}) {
    o->xq.resize(size_t(M) * kK);
    o->xs.resize(M);
  }
  download(d.imm, a.xq, q0);
  download(d.imm, b.xq, q1);
  download(d.imm, a.xs, s0);
  download(d.imm, b.xs, s1);
  size_t dq = 0, ds = 0;
  for (size_t i = 0; i < a.xq.size(); ++i) dq += a.xq[i] != b.xq[i];
  for (uint32_t i = 0; i < M; ++i) ds += std::memcmp(&a.xs[i], &b.xs[i], 4) != 0;
  std::printf("pf_norm_finish_quant K%u M=%u: int8 %zu of %zu, scales %zu of %u differ "
              "(fused vs pf_norm_finish + pf_quant_had)\n", kK, M, dq, a.xq.size(), ds, M);
  CHECK_EQ(dq, size_t{0});
  CHECK_EQ(ds, size_t{0});
  if (timing) {
    const double ta = time_us(d, [&](l0::CmdList& l) { l.launch(fin, kG, M); l.launch(quant, M, 1); });
    const double tb = time_us(d, [&](l0::CmdList& l) { l.launch(fused, 1, M); });
    const double ta2 = time_us(d, [&](l0::CmdList& l) { l.launch(fin, kG, M); l.launch(quant, M, 1); });
    const double tb2 = time_us(d, [&](l0::CmdList& l) { l.launch(fused, 1, M); });
    std::printf("  time finish M=%u: finish + quant %.1f / %.1f us, fused %.1f / %.1f us\n", M, ta, ta2, tb, tb2);
  }
}

int main(int argc, char** argv) {
  if (argc > 1) kK = uint32_t(std::atoi(argv[1]));
  const bool mtp = argc > 2 && std::strcmp(argv[2], "mtp") == 0;
  const bool timing = argc > 2 && std::strcmp(argv[2], "--time") == 0;
  Dev d;
  if (kK == 5120)
    for (uint32_t SP : {0u, 1u})
      for (uint32_t M : {4096u, 37u}) check_quant(d, M, SP, timing && M == 4096);
  if (kK == 5120)
    for (uint32_t M : {4096u, 37u}) check_finish_quant(d, M, timing && M == 4096);
  if (timing) return 0;
  for (uint32_t SP : {0u, 1u})
    for (uint32_t M : {2048u, 37u}) check_case(d, M, SP);
  if (mtp)
    for (uint32_t M : {4096u, 37u}) {
      check_case(d, M, 1, /*zero=*/true);
      check_front(d, M);
    }
  std::puts("pf_norm_fused_test OK");
  return 0;
}
