#include "mqb/media_tower/audio/encoder.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/parallel_for.h"
#include "kernels/media/kernels.h"
#include "l0/cmdlist.h"
#include "l0/launches.h"
#include "mqb/blocks/control.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/gemm.h"
#include "mqb/prefill/gemm_l0.h"

namespace mqb::media_tower::audio {

using mqb::prefill::arg_val;
using mqb::prefill::GemmBatch;
using mqb::prefill::PtrArg;

void inputs_by_band(const uint16_t* w, uint32_t N, uint32_t channels, uint32_t bands, std::span<std::byte> to) {
  auto* const out = reinterpret_cast<uint16_t*>(to.data());
  const uint32_t K = channels * bands, ld = pad_n(N);
  common::parallel_for(bands, 0, [&](size_t f) {
    for (uint32_t c = 0; c < channels; ++c) {
      uint16_t* const row = out + (f * channels + c) * ld;
      for (uint32_t n = 0; n < N; ++n) row[n] = w[size_t(n) * K + size_t(c) * bands + f];
      std::fill(row + N, row + ld, uint16_t(0));
    }
  });
}

// A chunk of c output rows reads 4c + 3 rows of the first map at most, with the halo, and 2c + 1 of the second.
Encoder::Room::Room(const Desc& d, const Kernels& kernels, uint32_t rows, uint32_t c) {
  const AudioTower& t = d.tower;
  const size_t R = pad_n(rows), H = t.width, CH = t.channels;
  Cut cut;
  map1 = cut.take(size_t(4 * c + 3) * (t.bands / 2) * CH * 2);
  map2 = cut.take(std::max(size_t(pad_n((2 * c + 1) * (t.bands / 4))) * CH, size_t(pad_n(c)) * d.row_values()) * 2);
  map3 = cut.take(size_t(pad_n(c * (t.bands / 8))) * CH * 2);
  sums = cut.take(std::max({size_t(pad_n((2 * c + 1) * (t.bands / 4))) * CH, size_t(pad_n(c * (t.bands / 8))) * CH,
                            size_t(pad_n(c)) * H}) * 4);
  features = cut.take(R * t.stride * t.bands * 2);
  resid = cut.take(R * H * 2);
  x = cut.take(R * H * 2);
  y = cut.take(R * H * 2);
  part = cut.take(R * std::max<size_t>({pad_n(3 * t.width), pad_n(d.qkv_n()), pad_n(d.out)}) * 4);
  h = cut.take(R * t.mlp * 2);
  q = cut.take(R * d.q_n() * 2);
  k = cut.take(R * d.kv_n() * 2);
  v = cut.take(R * d.kv_n() * 2);
  projected = cut.take(R * d.out * 2);
  out = cut.take(R * d.out * 2);
  sumsq = cut.take(size_t(kernels.norm_groups) * kernels.rows * 4);
  bytes = cut.off;
}

media_tower::Tower::Memory Encoder::plan(const Desc& d, const Kernels& kernels, TableOf table, uint32_t rows, uint32_t chunk_rows) {
  Weights w;
  return {.weights = table(w, d, nullptr).bytes(loader::Place::Card), .scratch = Room(d, kernels, rows, chunk_rows).bytes};
}

Encoder::Encoder(l0::Context& card, const Desc& desc, const Kernels& kernels, TableOf table_of, const std::string& dir,
                 uint32_t rows, uint32_t chunk_rows)
    : card_(card), d_(desc), names_(kernels), kernels_(card), rows_(rows), chunk_rows_(chunk_rows),
      room_(desc, kernels, rows, chunk_rows), scratch_(card, l0::MemKind::Device, room_.bytes),
      control_(card, l0::MemKind::Shared, sizeof(blocks::Control)) {
  if (rows > names_.rows)
    throw std::invalid_argument("audio encoder: a clip of " + std::to_string(rows) + " rows, past the " +
                                std::to_string(names_.rows) + " its kernels are compiled for");
  loader::Table table = table_of(w_, d_, loader::Checkpoint::open(dir));
  fill(table, card, "audio encoder");
  weight_bytes_ = table.bytes(loader::Place::Card);
  std::memset(control_.ptr(), 0, control_.size());
}

void Encoder::record(std::span<const media_tower::Input* const> inputs, std::span<uint16_t* const> outs, l0::CmdList& list,
                     std::vector<Stage>* stages) {
  const AudioTower& s = d_.tower;
  const uint32_t MEL = s.bands, CH = s.channels, H = s.width, I = s.mlp, OUT = d_.out;
  if (inputs.size() != 1 || outs.size() != 1) throw std::logic_error("audio encoder: a run takes one clip");
  const std::vector<uint16_t>& features = inputs[0]->values;
  if (features.empty() || features.size() % MEL != 0)
    throw std::invalid_argument("audio encoder: features are [frames][" + std::to_string(MEL) + "] bf16, at least one frame");
  const uint32_t T = uint32_t(features.size() / MEL), T1 = (T + 1) / 2, T2 = (T1 + 1) / 2, n = (T2 + 1) / 2;
  if (n > rows_)
    throw std::invalid_argument("audio encoder: " + std::to_string(n) + " rows, past the " + std::to_string(rows_) + " a clip holds");
  auto* const control = control_.as<blocks::Control>();
  control->pos = 0;
  control->n_active = n;
  mqb::prefill::Context cx(card_, list);

  const auto go = [&](const Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<mqb::prefill::KernelArg> args) {
    cx.launch(kernels_(k.binary, k.entry), gx, gy, gz, args);
  };
  // out = x W: bf16 x [C][K] -> fp32 [C][pad_n(N)] (linear_prompt_bf16_short up to 2^20 outputs, linear_prompt_bf16 past it)
  const auto linear = [&](const loader::Slot& w, const uint16_t* x, uint32_t C, float* out) {
    const GemmBatch gb{C, w.K, w.N, 1, w.K, w.N, w.N, 0, 0, 0};
    mqb::prefill::gemm_l0(cx, kernels_, gb, x, w.as<uint16_t>(), out, false, false, false,
                     std::min(mqb::prefill::kPfSmallMaxRows, (1u << 20) / w.N));
  };
  const auto epi = [&](kernels::media::Epi form, const float* sums, const loader::Slot& bias, uint16_t* y, uint32_t N, uint32_t rows) {
    go({kernels::media::epi_variant(form), "media_epilogue"}, rows, 1, 1,
       {PtrArg(sums), arg_val(pad_n(N)), PtrArg(bias.ptr()), PtrArg(y), arg_val(N), arg_val(N)});
  };
  // rows [first, first + rows) of a map from the one before, which starts at row `from` and is `whole` rows long
  const auto conv = [&](const Kernel& k, const uint16_t* in, const loader::Slot& taps, const loader::Slot& bias, uint16_t* to,
                        uint32_t bands, uint32_t rows, uint32_t first, uint32_t from, uint32_t whole) {
    go(k, bands / 2, rows, 1,
       {PtrArg(in), PtrArg(taps.ptr()), PtrArg(bias.ptr()), PtrArg(to), arg_val(first), arg_val(from), arg_val(whole),
        arg_val(bands)});
  };
  uint16_t *const map1 = at(room_.map1), *const map2 = at(room_.map2), *const map3 = at(room_.map3), *const resid = at(room_.resid),
           *const x = at(room_.x), *const y = at(room_.y), *const h = at(room_.h), *const q = at(room_.q), *const k = at(room_.k),
           *const v = at(room_.v), *const projected = at(room_.projected), *const out = at(room_.out);
  float *const sums = at<float>(room_.sums), *const part = at<float>(room_.part), *const sumsq = at<float>(room_.sumsq);
  cx.copy(at(room_.features), features.data(), features.size() * 2);

  // the downsampler, chunk by chunk: the last map's rows [a3, e3) read the second's [a2, e2), which read the first's [a1, e1)
  for (uint32_t a3 = 0; a3 < n; a3 += chunk_rows_) {
    const uint32_t e3 = std::min(n, a3 + chunk_rows_), a2 = a3 ? 2 * a3 - 1 : 0, e2 = std::min(T2, 2 * e3),
                   a1 = a2 ? 2 * a2 - 1 : 0, e1 = std::min(T1, 2 * e2);
    const uint32_t r1 = e1 - a1, r2 = e2 - a2, r3 = e3 - a3;
    conv(names_.conv_in, at(room_.features), w_.conv_in, w_.conv_in_bias, map1, MEL, r1, a1, 0, T);
    conv(names_.conv_deep, map1, w_.conv_mid, w_.conv_mid_bias, map2, MEL / 2, r2, a2, a1, T1);
    // its SiLU rows into the first map, which is read
    linear(w_.lin_mid, map2, r2 * (MEL / 4), sums);
    epi(kernels::media::Epi::BiasSilu, sums, w_.lin_mid_bias, map1, CH, r2 * (MEL / 4));
    conv(names_.conv_deep, map1, w_.conv_end, w_.conv_end_bias, map3, MEL / 4, r3, a3, a2, T2);
    // into the second map as the last product's rows, and that into the residual at row a3
    linear(w_.lin_end, map3, r3 * (MEL / 8), sums);
    epi(kernels::media::Epi::BiasSilu, sums, w_.lin_end_bias, map2, CH, r3 * (MEL / 8));
    linear(w_.lin_out, map2, r3, sums);
    epi(kernels::media::Epi::Bias, sums, w_.lin_out_bias, resid + size_t(a3) * H, H, r3);
  }
  if (stages) stages->reserve(stages->size() + w_.layers.size() + 2);   // the list writes into them until it has ended
  const auto keep = [&](const uint16_t* from, std::string name) {
    if (!stages) return;
    stages->push_back({std::move(name), std::vector<uint16_t>(size_t(n) * H)});
    cx.copy(stages->back().rows.data(), from, size_t(n) * H * 2);
  };
  keep(resid, "downsample");

  // the layers: x = norm(resid) before each mixer and MLP, the residual folded in ahead of it
  const auto fold_norm = [&](bool fold, const loader::Slot& w) {
    go(fold ? names_.fold : names_.fold_first, names_.norm_groups, n, 1,
       {PtrArg(part), PtrArg(resid), PtrArg(sumsq), arg_val(names_.rows)});
    go(names_.norm, names_.norm_groups, n, 1, {PtrArg(sumsq), PtrArg(resid), PtrArg(w.ptr()), PtrArg(x)});
  };
  fold_norm(false, w_.layers[0].norm);
  for (size_t l = 0; l < w_.layers.size(); ++l) {
    const Layer& L = w_.layers[l];
    cx.layer(uint32_t(l));
    linear(L.mix_in, x, n, part);
    if (!d_.attends[l]) {
      go(names_.short_conv, H / names_.short_conv_columns, n, 1, {PtrArg(part), PtrArg(L.taps.ptr()), PtrArg(y), arg_val(n)});
    } else {
      go(names_.attn_prep, 1, n, 1,
         {PtrArg(control_.ptr()), PtrArg(part), PtrArg(L.qk_norm.ptr()), PtrArg(w_.rope.ptr()), PtrArg(q), PtrArg(k), PtrArg(v)});
      go(names_.attention, (n + names_.attention_rows - 1) / names_.attention_rows, s.kv_heads,
         s.heads / s.kv_heads / names_.attention_heads, {PtrArg(q), PtrArg(k), PtrArg(v), PtrArg(y), arg_val(0u), arg_val(n)});
    }
    linear(L.mix_out, y, n, part);
    fold_norm(true, L.norm_mlp);
    mqb::prefill::gemm_l0_silu(cx, kernels_, GemmBatch{n, H, L.gate_up.N, 1, H, L.gate_up.N, 0, 0, 0, 0}, x, L.gate_up.as<uint16_t>(),
                          h, I, false, std::min(mqb::prefill::kPfSmallMaxRows, (1u << 20) / L.gate_up.N));
    linear(L.down, h, n, part);
    fold_norm(true, l + 1 == w_.layers.size() ? w_.final_norm : w_.layers[l + 1].norm);
    keep(resid, "layer " + std::to_string(l));
  }
  cx.layer(l0::Launches::kNone);
  keep(x, "norm");

  // the projector, and the clip's rows out
  go(names_.layer_norm, n, 1, 1, {PtrArg(x), PtrArg(w_.norm.ptr()), PtrArg(w_.norm_bias.ptr()), PtrArg(y)});
  linear(w_.project1, y, n, part);
  epi(kernels::media::Epi::GeluErf, part, w_.project1_bias, projected, OUT, n);
  linear(w_.project2, projected, n, part);
  epi(kernels::media::Epi::Bias, part, w_.project2_bias, out, OUT, n);
  cx.copy(outs[0], out, size_t(n) * OUT * 2);
}

}  // namespace mqb::media_tower::audio
