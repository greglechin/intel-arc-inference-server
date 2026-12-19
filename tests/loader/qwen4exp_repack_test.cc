// the Qwen3.8-Flash-Next loader's host half (loader/qwen4exp_repack.h) on a synthetic
// checkpoint in our export's form, host only.
//
// The test WRITES its fixtures: 4-layer checkpoints (layers 0..2 GDN - layer 1 the PLE layer - and the QSA
// layer 3) at the REAL widths (hidden 2560 x 4 HC streams, GDN 16 / 48 heads, QSA 24 / 2 x 256, the indexer,
// experts of 640, the PLE projections) but 8 experts and a 64-row vocabulary (a test copy of the descriptor:
// the widths are what the layouts depend on), every tensor named as the export names it - int4 g64
// dense / shared / experts, with the MTP head (bf16 dense / shared / experts) - into a temporary directory, read back through loader::SafetensorsSet exactly as load_qwen4exp
// does, every layer repacked and decoded back:
//
//   1. q4_forms per group (the GDN projections, the QSA projections and the shared expert each int4 or bf16); a mixed
//      group, a g128 expert, a bf16 or fused routed expert are each refused naming the first odd tensor (a names-only
//      checkpoint);
//   2. q4_expected_names == the file's names both ways (the tower and the PLE shards skipped by design);
//      check_names refuses a missing and an extra tensor, each by name;
//   3. EVERY expert block of every layer: its words are its source's, and its g64 scales
//      dequantise every weight to (q - 8) x scale of the source; block e at q4_gate_up_offset(d, e) /
//      q4_down_offset(d, e);
//   4. gate||up interleave16: an expert whose up is gate's sign flip decodes to +gate at
//      fused column (j / 16) x 32 + j % 16 and -gate 16 columns on;
//   5. the router: rows 0..7 mlp.gate, row 8 the shared gate, rows 9..15 zero;
//   6. the GDN small block at make_small_layout's offsets (conv widened, -exp(A_log), dt_bias, the gated
//      norm's plain w); every (1 + w) norm baked bit for bit (float(1) + float(w));
//   7. the dense rows: int4 layout 0 q||gate||k||v (k at 12288, v at 12800), qkv||z; in a second checkpoint the GDN
//      and QSA projections bf16 (tiles, one slice);
//   8. the MTP head's bf16 experts equal rtn_int4_g64 of the source, block for block;
//   9. skip_layers_from(2) consumes layers 2..3, skip_prefix the tower and the head; 0 unconsumed;
//  10. the derived bytes: every host layer = q4_layer_bytes field by field; the real descriptor's formulas
//      (experts a layer, HC a layer, the final mixer, the int8 head, a GDN / QSA layer, the MTP head) printed;
//  11. rtn_int4_g64 bit for bit against tools/oracle/rtn_int4_golden.py's golden (argv[1]);
//  12. the second checkpoint's switches (loader/qwen4exp_sources.h): check_overlay.
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/repack.h"
#include "loader/lm_head_int8.h"
#include "loader/qwen4exp_layout.h"
#include "loader/qwen4exp_loader.h"
#include "loader/qwen4exp_repack.h"
#include "loader/qwen4exp_sources.h"
#include "loader/qwen4exp_tp_split.h"
#include "loader/quant.h"
#include "loader/rtn.h"
#include "loader/safetensors.h"
#include "model/qwen4exp.h"
#include "safetensors_writer.h"

namespace {

namespace fs = std::filesystem;
using model::Q4Form;
using model::Q4Forms;
using model::Qwen4ExpDesc;

using safetensors_writer::Tensor;
using safetensors_writer::Tensors;
using safetensors_writer::write_checkpoint;

template <class T>
const T* view(const Tensors& ts, const std::string& n) {
  auto it = ts.find(n);
  if (it == ts.end()) {
    std::fprintf(stderr, "fixture has no %s\n", n.c_str());
    std::exit(1);
  }
  return reinterpret_cast<const T*>(it->second.bytes.data());
}

// A fast deterministic generator (the fixture is ~0.6 GB of values).
struct Rng {
  uint64_t s = 0x9E3779B97F4A7C15ull;
  uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return uint32_t(s >> 16);
  }
  float uni(float a) { return (float(next() & 0xFFFFFF) / float(0xFFFFFF) * 2.0f - 1.0f) * a; }
};
Rng rng;

void add_bf16(Tensors& ts, const std::string& name, std::vector<uint64_t> shape, float amp = 1.0f) {
  size_t n = 1;
  for (uint64_t s : shape) n *= size_t(s);
  Tensor t{"BF16", std::move(shape), std::vector<uint8_t>(n * 2)};
  uint16_t* v = reinterpret_cast<uint16_t*>(t.bytes.data());
  for (size_t i = 0; i < n; ++i) v[i] = common::f32_to_bf16(rng.uni(amp));
  ts[name] = std::move(t);
}
// An AutoRound int4 linear [out N][in K] at group g: random words, distinct finite scales, qzeros.
void add_int4(Tensors& ts, const std::string& prefix, uint32_t K, uint32_t N, uint32_t g) {
  Tensor qw{"I32", {K / 8, N}, std::vector<uint8_t>(size_t(K / 8) * N * 4)};
  uint32_t* w = reinterpret_cast<uint32_t*>(qw.bytes.data());
  for (size_t i = 0; i < size_t(K / 8) * N; ++i) w[i] = rng.next() ^ (rng.next() << 16);
  Tensor sc{"F16", {K / g, N}, std::vector<uint8_t>(size_t(K / g) * N * 2)};
  uint16_t* s = reinterpret_cast<uint16_t*>(sc.bytes.data());
  for (size_t i = 0; i < size_t(K / g) * N; ++i) s[i] = common::f32_to_f16(0.01f + 0.04f * (rng.uni(1.0f) + 1.0f));
  Tensor qz{"I32", {K / g, N / 8}, std::vector<uint8_t>(size_t(K / g) * (N / 8) * 4)};
  uint32_t* z = reinterpret_cast<uint32_t*>(qz.bytes.data());
  for (size_t i = 0; i < size_t(K / g) * (N / 8); ++i) z[i] = 0x77777777u;
  ts[prefix + ".qweight"] = std::move(qw);
  ts[prefix + ".scales"] = std::move(sc);
  ts[prefix + ".qzeros"] = std::move(qz);
}
void add_i64(Tensors& ts, const std::string& name, const std::vector<int64_t>& v) {
  Tensor t{"I64", {v.size()}, std::vector<uint8_t>(v.size() * 8)};
  std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
  ts[name] = std::move(t);
}
void lin(Tensors& ts, const std::string& base, uint32_t K, uint32_t N, bool int4, uint32_t g = 64) {
  if (int4)
    add_int4(ts, base, K, N, g);
  else
    add_bf16(ts, base + ".weight", {N, K}, 1.0f / std::sqrt(float(K)));
}
void hc(Tensors& ts, const Qwen4ExpDesc& d, const std::string& base, bool inject) {
  add_bf16(ts, base + ".hc_norm.weight", {d.hc_n()}, 0.1f);
  add_bf16(ts, base + ".input_mix_weight_down.weight", {d.hc_low, d.hc_n()}, 0.01f);
  add_bf16(ts, base + ".input_mix_weight_up.weight", {d.hc_n(), d.hc_low}, 0.05f);
  if (inject) add_bf16(ts, base + ".block_inject_weight.weight", {d.hc, d.hc_n()}, 0.01f);
}
void moe(Tensors& ts, const Qwen4ExpDesc& d, const std::string& b, bool shared_int4, bool experts_int4, uint32_t g) {
  const uint32_t H = d.hidden, I = d.moe_inter, SI = d.shared_inter;
  add_bf16(ts, b + "mlp.gate.weight", {d.experts, H}, 0.06f);
  add_bf16(ts, b + "mlp.shared_expert_gate.weight", {1, H}, 0.02f);
  lin(ts, b + "mlp.shared_expert.gate_proj", H, SI, shared_int4);
  lin(ts, b + "mlp.shared_expert.up_proj", H, SI, shared_int4);
  lin(ts, b + "mlp.shared_expert.down_proj", SI, H, shared_int4);
  for (uint32_t e = 0; e < d.experts; ++e) {
    const std::string ep = b + "mlp.experts." + std::to_string(e) + ".";
    lin(ts, ep + "gate_proj", H, I, experts_int4, g);
    lin(ts, ep + "up_proj", H, I, experts_int4, g);
    lin(ts, ep + "down_proj", I, H, experts_int4, g);
  }
}
void qsa(Tensors& ts, const Qwen4ExpDesc& d, const std::string& b, bool dense_int4) {
  const uint32_t H = d.hidden;
  add_bf16(ts, b + "self_attn.q_norm.weight", {d.head_dim}, 0.1f);
  add_bf16(ts, b + "self_attn.k_norm.weight", {d.head_dim}, 0.1f);
  add_bf16(ts, b + "self_attn.indexer.index_qk_proj.weight", {d.idx_n(), H}, 0.02f);
  add_bf16(ts, b + "self_attn.indexer.q_layernorm.weight", {d.idx_dim}, 0.1f);
  add_bf16(ts, b + "self_attn.indexer.k_layernorm.weight", {d.idx_dim}, 0.1f);
  lin(ts, b + "self_attn.q_proj", H, 2 * d.q_n(), dense_int4);
  lin(ts, b + "self_attn.k_proj", H, d.kv_n(), dense_int4);
  lin(ts, b + "self_attn.v_proj", H, d.kv_n(), dense_int4);
  lin(ts, b + "self_attn.o_proj", d.q_n(), H, dense_int4);
}

Qwen4ExpDesc test_desc(const Q4Forms& f) {
  Qwen4ExpDesc d = model::qwen4exp();
  d.name = "qwen3.8-flash-next-test";
  d.layers = 4;
  d.experts = 8;
  d.top_k = 2;
  d.vocab = d.vocab_used = 64;
  d.ple_base = 1000;
  d.forms = f;
  return d;
}

// The fixture: every name q4_expected_names lists, plus the tower and two PLE shards (skipped by design).
Tensors fixture(const Qwen4ExpDesc& d, bool mtp) {
  Tensors ts;
  const bool gq = d.forms.gdn == Q4Form::Int4, qq = d.forms.qsa == Q4Form::Int4, sq = d.forms.shared == Q4Form::Int4;
  const uint32_t H = d.hidden, g = 64;
  add_bf16(ts, d.prefix + "embed_tokens.weight", {d.vocab, H});
  add_bf16(ts, "lm_head.weight", {d.vocab, H}, 0.02f);
  hc(ts, d, d.prefix + "hyper_connection_mixer", false);
  add_bf16(ts, "model.visual.patch_embed.proj.bias", {1152});
  add_bf16(ts, "model.visual.pos_embed.weight", {16, 1152});
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string b = Qwen4ExpDesc::layer_prefix(l);
    hc(ts, d, b + "attn_hyper_connection", true);
    hc(ts, d, b + "mlp_hyper_connection", true);
    moe(ts, d, b, sq, true, g);
    if (!d.is_qsa(l)) {
      add_bf16(ts, b + "linear_attn.A_log", {d.gdn_v_heads}, 2.0f);
      add_bf16(ts, b + "linear_attn.dt_bias", {d.gdn_v_heads});
      add_bf16(ts, b + "linear_attn.conv1d.weight", {d.conv_rows(), 1, d.conv_taps}, 0.5f);
      add_bf16(ts, b + "linear_attn.norm.weight", {d.gdn_head});
      add_bf16(ts, b + "linear_attn.in_proj_a.weight", {d.gdn_v_heads, H}, 0.02f);
      add_bf16(ts, b + "linear_attn.in_proj_b.weight", {d.gdn_v_heads, H}, 0.02f);
      lin(ts, b + "linear_attn.in_proj_qkv", H, d.conv_rows(), gq);
      lin(ts, b + "linear_attn.in_proj_z", H, d.gdn_z_n(), gq);
      lin(ts, b + "linear_attn.out_proj", d.gdn_z_n(), H, gq);
    } else {
      qsa(ts, d, b, qq);
    }
    if (l == d.ple_layer) {
      const std::string p = b + "ple.";
      add_bf16(ts, p + "conv1d.weight", {d.hc_n(), 1, d.ple_conv_taps}, 0.5f);
      add_bf16(ts, p + "key_proj.weight", {d.hc_n(), d.ple_e()}, 0.02f);
      add_bf16(ts, p + "value_proj.weight", {d.hidden, d.ple_e()}, 0.02f);
      add_bf16(ts, p + "norm_conv.weight", {d.hc_n()}, 0.1f);
      add_bf16(ts, p + "norm_key.weight", {d.hc_n()}, 0.1f);
      add_bf16(ts, p + "norm_query.weight", {d.hc_n()}, 0.1f);
      add_i64(ts, p + "ple_embedding.layer_multipliers", {11, 13, 17});
      std::vector<int64_t> sizes(16), offs(16);
      for (int h = 0; h < 16; ++h) sizes[h] = 1009 + h, offs[h] = h * 1100;
      add_i64(ts, p + "ple_embedding.ngram_heads_vocab_sizes", sizes);
      add_i64(ts, p + "ple_embedding.ngram_heads_offsets", offs);
      add_bf16(ts, p + "ple_embedding.ngram_embedding.shard_0.weight", {10, d.ple_dim});
      add_bf16(ts, p + "ple_embedding.ngram_embedding.shard_1.weight", {10, d.ple_dim});
    }
  }
  if (mtp) {
    add_bf16(ts, "mtp.fc_embedding.weight", {H, H}, 0.02f);
    add_bf16(ts, "mtp.fc_hidden.weight", {H, H}, 0.02f);
    add_bf16(ts, "mtp.pre_fc_norm_embedding.weight", {H}, 0.1f);
    add_bf16(ts, "mtp.pre_fc_norm_hidden.weight", {d.hc_n()}, 0.1f);
    hc(ts, d, "mtp.hyper_connection_mixer", false);
    const std::string b = "mtp.layers.0.";
    hc(ts, d, b + "attn_hyper_connection", true);
    hc(ts, d, b + "mlp_hyper_connection", true);
    moe(ts, d, b, false, false, 64);
    qsa(ts, d, b, false);
  }
  return ts;
}

// Layer 2 expert 5's up_proj := gate_proj's sign flip: nibbles kept in 1..15, up's nibble
// 16 - gate's, the same scales - so up dequantises to exactly -gate.
void plant_sign_flip(Tensors& ts) {
  const std::string b = Qwen4ExpDesc::layer_prefix(2) + "mlp.experts.5.";
  Tensor& g = ts[b + "gate_proj.qweight"];
  Tensor& u = ts[b + "up_proj.qweight"];
  uint32_t* gw = reinterpret_cast<uint32_t*>(g.bytes.data());
  uint32_t* uw = reinterpret_cast<uint32_t*>(u.bytes.data());
  for (size_t i = 0; i < g.bytes.size() / 4; ++i) {
    uint32_t a = 0, c = 0;
    for (int j = 0; j < 8; ++j) {
      uint32_t q = (gw[i] >> (4 * j)) & 0xF;
      if (q == 0) q = 1;
      a |= q << (4 * j);
      c |= (16 - q) << (4 * j);
    }
    gw[i] = a;
    uw[i] = c;
  }
  ts[b + "up_proj.scales"].bytes = ts[b + "gate_proj.scales"].bytes;
}

fs::path tmpdir(const std::string& tag) {
  return fs::temp_directory_path() / ("qwen4exp_repack_test_" + tag + "_" + std::to_string(::getpid()));
}

template <class F>
void throws_naming(const std::string& what, F fn) {
  bool ok = false;
  try {
    fn();
  } catch (const std::exception& e) {
    ok = std::string(e.what()).find(what) != std::string::npos;
    if (!ok) std::fprintf(stderr, "threw, but without '%s': %s\n", what.c_str(), e.what());
  }
  if (!ok) std::fprintf(stderr, "expected a refusal naming '%s'\n", what.c_str());
  CHECK(ok);
}

// A layout-1 block's word / scale at (k-octet r, column c) - common::repack_int4_layout1's layout.
uint32_t l1_word(const uint32_t* blk, uint32_t K, uint32_t r, uint32_t c) {
  return blk[(size_t(c / 16) * (K / 64) + r / 8) * 136 + (r % 8) * 16 + c % 16];
}
uint16_t l1_scale(const uint32_t* blk, uint32_t K, uint32_t g, uint32_t c) {
  const uint32_t w = blk[(size_t(c / 16) * (K / 64) + g) * 136 + 128 + (c % 16) / 2];
  return uint16_t(c % 2 == 0 ? w & 0xFFFFu : w >> 16);
}
// (q - 8) x scale of element (k, c) of a layout-1 block / of a GPTQ source at group g.
float l1_deq(const uint32_t* blk, uint32_t K, uint32_t k, uint32_t c) {
  const uint32_t q = (l1_word(blk, K, k / 8, c) >> (4 * (k % 8))) & 0xF;
  return (float(q) - 8.0f) * common::f16_to_f32(l1_scale(blk, K, k / 64, c));
}
float src_deq(const uint32_t* qw, const uint16_t* sc, uint32_t N, uint32_t g, uint32_t k, uint32_t c) {
  const uint32_t q = (qw[size_t(k / 8) * N + c] >> (4 * (k % 8))) & 0xF;
  return (float(q) - 8.0f) * common::f16_to_f32(sc[size_t(k / g) * N + c]);
}
uint32_t q4_nib(const uint32_t* blk, uint32_t K, uint32_t k, uint32_t c) {
  return (l1_word(blk, K, k / 8, c) >> (4 * (k % 8))) & 0xF;
}
// gemv_bf16's tile element (k, n) of a {K, N} tiled matrix.
uint16_t tiled(const uint16_t* t, uint32_t K, uint32_t k, uint32_t n) {
  return t[((size_t(n / 16) * (K / 8) + k / 8) * 8 + k % 8) * 16 + n % 16];
}
bool same_f32(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }
// (1 + w) baked: float(1) + float(w), bit for bit.
void check_one_plus_w(const uint8_t* dst, const uint16_t* w, uint32_t n) {
  const float* f = reinterpret_cast<const float*>(dst);
  for (uint32_t i = 0; i < n; ++i) CHECK(same_f32(f[i], 1.0f + common::bf16_to_f32(w[i])));
}
// One HC block against its source tensors.
void check_hc(const Qwen4ExpDesc& d, const std::vector<uint8_t>& blk, const Tensors& ts, const std::string& base, bool inject) {
  const loader::Q4HcOffsets o = loader::q4_hc_offsets(d, inject);
  CHECK_EQ(blk.size(), o.total);
  // each linear is quantise_int8_g32_tiled of its rows (down's padded with zero rows), byte for byte, its
  // fp16 scales right after its tiles
  const uint32_t HC = d.hc_n();
  std::vector<uint16_t> rows(size_t(o.down_n) * HC, 0);
  std::memcpy(rows.data(), view<uint16_t>(ts, base + ".input_mix_weight_down.weight"), size_t(d.hc_low) * HC * 2);
  if (inject)
    std::memcpy(rows.data() + size_t(d.hc_low) * HC, view<uint16_t>(ts, base + ".block_inject_weight.weight"),
                size_t(d.hc) * HC * 2);
  const auto same = [&](const uint16_t* w, uint32_t K, uint32_t N, size_t off) {
    std::vector<uint8_t> want(loader::q4_hc_i8_bytes(K, N));
    loader::quantise_int8_g32_tiled(w, K, N, reinterpret_cast<int8_t*>(want.data()),
                                    reinterpret_cast<uint16_t*>(want.data() + size_t(K) * N), 3);
    CHECK(std::memcmp(blk.data() + off, want.data(), want.size()) == 0);
  };
  same(rows.data(), HC, o.down_n, o.down);
  same(view<uint16_t>(ts, base + ".input_mix_weight_up.weight"), d.hc_low, HC, o.up);
  CHECK_EQ(o.up, loader::q4_hc_i8_bytes(HC, o.down_n));
  check_one_plus_w(blk.data() + o.norm, view<uint16_t>(ts, base + ".hc_norm.weight"), HC);
}

// Every routed expert's two blocks against its source (word for word, and every weight
// dequantised through the layout's g64 scales equal to the source's at its own group).
void check_experts(const Qwen4ExpDesc& d, const loader::Q4HostLayer& h, const Tensors& ts, const std::string& lp,
                   uint32_t g) {
  const uint32_t H = d.hidden, I = d.moe_inter;
  const size_t gub = loader::q4_gate_up_block_bytes(d) / 4, dnb = loader::q4_down_block_bytes(d) / 4;
  CHECK_EQ(h.gate_up.size(), gub * d.experts);
  CHECK_EQ(h.down.size(), dnb * d.experts);
  for (uint32_t e = 0; e < d.experts; ++e) {
    CHECK_EQ(loader::q4_gate_up_offset(d, e), size_t(e) * gub * 4);
    const uint32_t* gu = h.gate_up.data() + loader::q4_gate_up_offset(d, e) / 4;
    const uint32_t* dn = h.down.data() + loader::q4_down_offset(d, e) / 4;
    const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
    const uint32_t* gq = view<uint32_t>(ts, ep + "gate_proj.qweight");
    const uint16_t* gs = view<uint16_t>(ts, ep + "gate_proj.scales");
    const uint32_t* uq = view<uint32_t>(ts, ep + "up_proj.qweight");
    const uint16_t* us = view<uint16_t>(ts, ep + "up_proj.scales");
    const uint32_t* dq = view<uint32_t>(ts, ep + "down_proj.qweight");
    const uint16_t* ds = view<uint16_t>(ts, ep + "down_proj.scales");
    for (uint32_t c = 0; c < 2 * I; ++c) {
      const bool is_up = (c % 32) >= 16;
      const uint32_t j = (c / 32) * 16 + c % 16;
      const uint32_t* q = is_up ? uq : gq;
      const uint16_t* s = is_up ? us : gs;
      for (uint32_t r = 0; r < H / 8; ++r) CHECK(l1_word(gu, H, r, c) == q[size_t(r) * I + j]);
      for (uint32_t gg = 0; gg < H / 64; ++gg) CHECK(l1_scale(gu, H, gg, c) == s[size_t(gg * 64 / g) * I + j]);
      if (c % 61 == 0)
        for (uint32_t k = 0; k < H; ++k) CHECK(same_f32(l1_deq(gu, H, k, c), src_deq(q, s, I, g, k, j)));
    }
    for (uint32_t c = 0; c < H; ++c) {
      for (uint32_t r = 0; r < I / 8; ++r) CHECK(l1_word(dn, I, r, c) == dq[size_t(r) * H + c]);
      for (uint32_t gg = 0; gg < I / 64; ++gg) CHECK(l1_scale(dn, I, gg, c) == ds[size_t(gg * 64 / g) * H + c]);
      if (c % 127 == 0)
        for (uint32_t k = 0; k < I; ++k) CHECK(same_f32(l1_deq(dn, I, k, c), src_deq(dq, ds, H, g, k, c)));
    }
  }
}

void check_router(const Qwen4ExpDesc& d, const loader::Q4HostLayer& h, const Tensors& ts, const std::string& lp) {
  const uint32_t H = d.hidden;
  CHECK_EQ(d.router_n(), 16u);
  CHECK(h.router.shape.K == H && h.router.shape.N == 16 && h.router.tiles.size() == size_t(16) * H);
  const uint16_t* gw = view<uint16_t>(ts, lp + "mlp.gate.weight");
  const uint16_t* sg = view<uint16_t>(ts, lp + "mlp.shared_expert_gate.weight");
  for (uint32_t n = 0; n < 16; ++n)
    for (uint32_t k = 0; k < H; k += 3) {
      const uint16_t want = n < d.experts ? gw[size_t(n) * H + k] : n == d.experts ? sg[k] : uint16_t(0);
      CHECK(tiled(h.router.tiles.data(), H, k, n) == want);
    }
}

void check_dense_int4(const loader::Q4HostWeight& w, const Tensors& ts, const std::string& lp,
                      const std::vector<std::pair<std::string, uint32_t>>& parts) {
  CHECK(w.kind == model::WeightKind::Int4 && w.tiles.empty());
  const uint32_t K = w.shape.K, N = w.shape.N;
  CHECK_EQ(w.words.size(), size_t(K / 8) * N);
  CHECK_EQ(w.scales.size(), size_t(K / 64) * N);
  uint32_t off = 0;
  for (const auto& [name, pn] : parts) {
    const uint32_t* q = view<uint32_t>(ts, lp + name + ".qweight");
    const uint16_t* s = view<uint16_t>(ts, lp + name + ".scales");
    std::set<uint32_t> cols = {0, 1, pn / 2, pn - 1};
    for (uint32_t c = 0; c < pn; c += 97) cols.insert(c);
    for (uint32_t c : cols) {
      for (uint32_t r = 0; r < K / 8; ++r) CHECK(w.words[size_t(r) * N + off + c] == q[size_t(r) * pn + c]);
      for (uint32_t g = 0; g < K / 64; ++g) CHECK(w.scales[size_t(g) * N + off + c] == s[size_t(g) * pn + c]);
    }
    off += pn;
  }
  CHECK_EQ(off, N);
}

void check_dense_bf16(const loader::Q4HostWeight& w, const Tensors& ts, const std::string& lp,
                      const std::vector<std::pair<std::string, uint32_t>>& parts) {
  CHECK(w.kind == model::WeightKind::Bf16 && w.words.empty());
  const uint32_t K = w.shape.K, N = w.shape.N;
  CHECK_EQ(w.tiles.size(), size_t(K) * N);
  uint32_t off = 0;
  for (const auto& [name, pn] : parts) {
    const uint16_t* src = view<uint16_t>(ts, lp + name + ".weight");
    for (uint32_t c = 0; c < pn; c += 13)
      for (uint32_t k = 0; k < K; k += 37) CHECK(tiled(w.tiles.data(), K, k, off + c) == src[size_t(c) * K + k]);
    off += pn;
  }
  for (uint32_t c = off; c < N; ++c)   // padding columns (a||b) are zero
    for (uint32_t k = 0; k < K; k += 37) CHECK(tiled(w.tiles.data(), K, k, c) == 0);
}

// Names-only checkpoints for q4_forms' refusals: every tensor 8 bytes, the experts' shapes real.
void check_forms_refusals() {
  const Qwen4ExpDesc d = test_desc({Q4Form::Int4, Q4Form::Int4, Q4Form::Int4, Q4Form::Bf16, {}});
  const auto names_ckpt = [&](const std::string& tag, const std::vector<std::string>& names,
                              const std::map<std::string, std::vector<uint64_t>>& shapes) {
    Tensors ts;
    for (const std::string& n : names) {
      Tensor t{n.size() > 8 && n.compare(n.size() - 7, 7, ".scales") == 0 ? "F16" : "I32", {2}, std::vector<uint8_t>(8)};
      if (n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) t.dtype = "BF16";
      auto it = shapes.find(n);
      if (it != shapes.end()) t.shape = it->second;
      ts[n] = t;
    }
    const fs::path dir = tmpdir("names_" + tag);
    write_checkpoint(dir, ts);
    return dir;
  };
  std::vector<std::string> base = loader::q4_expected_names(d, d.forms, false);
  std::map<std::string, std::vector<uint64_t>> shapes;
  for (const std::string& n : base)
    if (n.find(".mlp.experts.") != std::string::npos) {
      const bool down = n.find("down_proj") != std::string::npos;
      const uint64_t K = down ? d.moe_inter : d.hidden, N = down ? d.hidden : d.moe_inter;
      if (n.find(".qweight") != std::string::npos) shapes[n] = {K / 8, N};
      if (n.find(".scales") != std::string::npos) shapes[n] = {K / 64, N};
    }
  {   // the base passes
    const fs::path dir = names_ckpt("ok", base, shapes);
    loader::SafetensorsSet set(dir.string() + "/");
    const Q4Forms f = loader::q4_forms(set, d);
    CHECK(f.gdn == Q4Form::Int4 && f.qsa == Q4Form::Int4 && f.shared == Q4Form::Int4 && f.mtp_experts == Q4Form::Bf16);
    fs::remove_all(dir);
  }
  {   // each projection group bf16 on its own: read per group
    const Q4Forms want[] = {{Q4Form::Bf16, Q4Form::Int4, Q4Form::Int4, Q4Form::Bf16, {}},
                            {Q4Form::Int4, Q4Form::Bf16, Q4Form::Int4, Q4Form::Bf16, {}}};
    for (const Q4Forms& w : want) {
      const fs::path dir = names_ckpt("group", loader::q4_expected_names(d, w, false), shapes);
      loader::SafetensorsSet set(dir.string() + "/");
      const Q4Forms f = loader::q4_forms(set, d);
      CHECK(f.gdn == w.gdn && f.qsa == w.qsa && f.shared == Q4Form::Int4);
      fs::remove_all(dir);
    }
  }
  const auto variant = [&](const std::string& tag, const std::string& drop, const std::vector<std::string>& add,
                           const std::map<std::string, std::vector<uint64_t>>& sh2, const std::string& naming) {
    std::vector<std::string> v;
    for (const std::string& n : base)
      if (n.compare(0, drop.size(), drop) != 0) v.push_back(n);
    v.insert(v.end(), add.begin(), add.end());
    auto sh = shapes;
    for (const auto& [k, s] : sh2) sh[k] = s;
    const fs::path dir = names_ckpt(tag, v, sh);
    loader::SafetensorsSet set(dir.string() + "/");
    throws_naming(naming, [&] { loader::q4_forms(set, d); });
    fs::remove_all(dir);
  };
  const std::string l3o = Qwen4ExpDesc::layer_prefix(3) + "self_attn.o_proj";
  variant("mixed_qsa", l3o + ".", {l3o + ".weight"}, {}, l3o + ".weight");
  const std::string l2s = Qwen4ExpDesc::layer_prefix(2) + "mlp.shared_expert.down_proj";
  variant("mixed_shared", l2s + ".", {l2s + ".weight"}, {}, l2s + ".weight");
  // layer 0's in_proj_qkv bf16 (the GDN group's leader), its in_proj_z int4: a mixed GDN group, named at in_proj_z
  const std::string l0d = Qwen4ExpDesc::layer_prefix(0) + "linear_attn.in_proj_qkv";
  variant("mixed_gdn", l0d + ".", {l0d + ".weight"}, {},
          Qwen4ExpDesc::layer_prefix(0) + "linear_attn.in_proj_z.qweight");
  // a bf16 shared group is served; layer 0's gate alone bf16 mixes the group, named by its first int4 member
  const std::string l0s = Qwen4ExpDesc::layer_prefix(0) + "mlp.shared_expert.";
  variant("lone_bf16_shared", l0s + "gate_proj.", {l0s + "gate_proj.weight"}, {}, l0s + "up_proj.qweight");
  const std::string e = Qwen4ExpDesc::layer_prefix(1) + "mlp.experts.6.up_proj";
  variant("g128_expert", "@none", {}, {{e + ".scales", {d.hidden / 128, d.moe_inter}}}, e + ".scales");
  variant("bf16_expert", e + ".", {e + ".weight"}, {}, e + ".weight");
  const std::string fused = Qwen4ExpDesc::layer_prefix(2) + "mlp.experts.gate_up_proj";
  variant("fused", "@none", {fused}, {}, fused);
}

// The bf16 shared expert: gate||up gemv_bf16 tiles in interleave16's column order (fused column c is gate row
// (c / 32) x 16 + c % 16, up 16 columns on), down's tiles in place; each tensor-parallel card's cut is its width's
// interleaved columns [I r, + I) and down's K rows [I r, + I) (I the card's width), element for element.
void check_shared_bf16(const Qwen4ExpDesc& d, uint32_t l, const loader::Q4HostLayer& h, const Tensors& ts,
                       const std::string& lp) {
  const uint32_t H = d.hidden, SI = d.shared_inter;
  const uint16_t* gu = reinterpret_cast<const uint16_t*>(h.shared.data());
  const uint16_t* dn = reinterpret_cast<const uint16_t*>(h.shared.data() + h.shared_gate_up);
  const uint16_t* g = view<uint16_t>(ts, lp + "mlp.shared_expert.gate_proj.weight");
  const uint16_t* u = view<uint16_t>(ts, lp + "mlp.shared_expert.up_proj.weight");
  const uint16_t* w = view<uint16_t>(ts, lp + "mlp.shared_expert.down_proj.weight");
  CHECK_EQ(h.shared_gate_up, loader::q4_bf16_bytes(H, 2 * SI));
  for (uint32_t c = 0; c < 2 * SI; c += 7)
    for (uint32_t k = 0; k < H; k += 29) {
      const uint32_t r = (c / 32) * 16 + c % 16;
      CHECK(tiled(gu, H, k, c) == (c % 32 < 16 ? g : u)[size_t(r) * H + k]);
    }
  for (uint32_t n = 0; n < H; n += 13)
    for (uint32_t k = 0; k < SI; k += 3) CHECK(tiled(dn, SI, k, n) == w[size_t(n) * SI + k]);
  for (uint32_t r = 0; r < 2; ++r) {
    const loader::Q4HostLayer c = loader::q4_tp_layer(d, l, h, r);
    const uint32_t I = model::q4_tp_card(d, r).shared_inter;
    const uint16_t* cgu = reinterpret_cast<const uint16_t*>(c.shared.data());
    const uint16_t* cdn = reinterpret_cast<const uint16_t*>(c.shared.data() + c.shared_gate_up);
    CHECK_EQ(2 * c.shared_gate_up, h.shared_gate_up);
    for (uint32_t j = 0; j < 2 * I; j += 5)
      for (uint32_t k = 0; k < H; k += 31) CHECK(tiled(cgu, H, k, j) == tiled(gu, H, k, r * 2 * I + j));
    for (uint32_t n = 0; n < H; n += 11)
      for (uint32_t k = 0; k < I; k += 3) CHECK(tiled(cdn, I, k, n) == tiled(dn, SI, r * I + k, n));
  }
}

void check_form(const Q4Forms& want, bool mtp) {
  const Qwen4ExpDesc d = test_desc(want);
  Tensors ts = fixture(d, mtp);
  plant_sign_flip(ts);
  const fs::path dir = tmpdir("ours");
  write_checkpoint(dir, ts);
  const uint32_t H = d.hidden, I = d.moe_inter;
  {
    loader::SafetensorsSet set(dir.string() + "/");
    (void)loader::assert_quant_invariants(set);
    // 1. the forms from the names
    const Q4Forms f = loader::q4_forms(set, d);
    CHECK(f.gdn == want.gdn && f.qsa == want.qsa && f.shared == want.shared);
    CHECK(f.mtp_experts == Q4Form::Bf16);
    // 2. the names both ways (the tower and the PLE shards skipped by design)
    const std::vector<std::string> exp = loader::q4_expected_names(d, f, mtp);
    const std::set<std::string> es(exp.begin(), exp.end());
    CHECK_EQ(es.size(), exp.size());
    size_t skipped = 0;
    for (const auto& [n, t] : ts) {
      (void)t;
      if (n.rfind("model.visual.", 0) == 0 || n.find("ngram_embedding.shard_") != std::string::npos) {
        ++skipped;
        continue;
      }
      if (!es.count(n)) std::fprintf(stderr, "not expected: %s\n", n.c_str());
      CHECK(es.count(n) == 1);
    }
    for (const std::string& n : exp) CHECK(ts.count(n) == 1);
    CHECK_EQ(skipped, size_t(4));
    loader::Q4Checkpoint ck(d, set);
    ck.check_names(mtp);
    if (mtp) ck.check_names(false);   // the head not loaded: mtp.* skipped by design
    {
      Qwen4ExpDesc more = d, fewer = d;
      more.experts = 9;
      fewer.experts = 7;
      throws_naming("mlp.experts.8.gate_proj", [&] { loader::Q4Checkpoint(more, set).check_names(mtp); });
      throws_naming("mlp.experts.7.", [&] { loader::Q4Checkpoint(fewer, set).check_names(mtp); });
    }

    // 3 - 7 and 10, layer by layer
    for (uint32_t l = 0; l < d.layers; ++l) {
      const std::string lp = Qwen4ExpDesc::layer_prefix(l);
      loader::Q4HostLayer h;
      ck.repack_layer(l, h);
      const loader::Q4LayerBytes hb = h.bytes(), want_b = loader::q4_layer_bytes(d, l);
      CHECK(hb.hc_attn == want_b.hc_attn && hb.hc_mlp == want_b.hc_mlp && hb.gdn_qkvz == want_b.gdn_qkvz &&
            hb.gdn_ab == want_b.gdn_ab && hb.gdn_out == want_b.gdn_out && hb.gdn_small == want_b.gdn_small &&
            hb.qsa_qkvg == want_b.qsa_qkvg && hb.qsa_idx == want_b.qsa_idx && hb.qsa_o == want_b.qsa_o &&
            hb.qsa_small == want_b.qsa_small && hb.router == want_b.router && hb.gate_up == want_b.gate_up &&
            hb.down == want_b.down && hb.shared_gate_up == want_b.shared_gate_up &&
            hb.shared_down == want_b.shared_down && hb.ple == want_b.ple);
      CHECK_EQ(hb.total(), want_b.total());
      check_hc(d, h.hc_attn, ts, lp + "attn_hyper_connection", true);
      check_hc(d, h.hc_mlp, ts, lp + "mlp_hyper_connection", true);
      check_experts(d, h, ts, lp, 64);
      check_router(d, h, ts, lp);
      // 4. the planted sign flip
      if (l == 2) {
        const uint32_t* gu = h.gate_up.data() + loader::q4_gate_up_offset(d, 5) / 4;
        for (uint32_t j = 0; j < I; j += 7)
          for (uint32_t k = 0; k < H; k += 11) {
            const uint32_t cg = (j / 16) * 32 + j % 16;
            const float a = l1_deq(gu, H, k, cg), b = l1_deq(gu, H, k, cg + 16);
            CHECK(a == -b && (a != 0.0f || q4_nib(gu, H, k, cg) == 8));
          }
      }
      // the shared expert
      if (d.forms.shared == Q4Form::Bf16) {
        check_shared_bf16(d, l, h, ts, lp);
      } else {
        const uint32_t* gu = reinterpret_cast<const uint32_t*>(h.shared.data());
        const uint32_t* q = view<uint32_t>(ts, lp + "mlp.shared_expert.up_proj.qweight");
        for (uint32_t r = 0; r < H / 8; r += 5) CHECK(l1_word(gu, H, r, 16) == q[size_t(r) * I + 0]);
        const uint32_t* dn = reinterpret_cast<const uint32_t*>(h.shared.data() + h.shared_gate_up);
        const uint32_t* dq = view<uint32_t>(ts, lp + "mlp.shared_expert.down_proj.qweight");
        for (uint32_t r = 0; r < I / 8; ++r) CHECK(l1_word(dn, I, r, H - 1) == dq[size_t(r) * H + H - 1]);
      }
      if (!d.is_qsa(l)) {
        // 6. the GDN small block
        const loader::SmallLayout sl = loader::q4_gdn_small(d);
        CHECK_EQ(h.gdn_small.size(), sl.gdn_block_bytes);
        const float* conv = reinterpret_cast<const float*>(h.gdn_small.data() + sl.gdn_off_conv);
        const uint16_t* cw = view<uint16_t>(ts, lp + "linear_attn.conv1d.weight");
        for (uint32_t i = 0; i < d.conv_rows() * d.conv_taps; ++i) CHECK(same_f32(conv[i], common::bf16_to_f32(cw[i])));
        const float* nega = reinterpret_cast<const float*>(h.gdn_small.data() + sl.gdn_off_nega);
        const float* dtb = reinterpret_cast<const float*>(h.gdn_small.data() + sl.gdn_off_dtbias);
        const uint16_t* al = view<uint16_t>(ts, lp + "linear_attn.A_log");
        const uint16_t* db = view<uint16_t>(ts, lp + "linear_attn.dt_bias");
        for (uint32_t i = 0; i < d.gdn_v_heads; ++i) {
          CHECK(same_f32(nega[i], -std::exp(common::bf16_to_f32(al[i]))));
          CHECK(same_f32(dtb[i], common::bf16_to_f32(db[i])));
        }
        CHECK(std::memcmp(h.gdn_small.data() + sl.gdn_off_gated_norm, view<uint8_t>(ts, lp + "linear_attn.norm.weight"),
                          size_t(d.gdn_head) * 2) == 0);
        // 7. the dense rows
        const std::vector<std::pair<std::string, uint32_t>> qkvz = {{"linear_attn.in_proj_qkv", d.conv_rows()},
                                                                     {"linear_attn.in_proj_z", d.gdn_z_n()}};
        const std::vector<std::pair<std::string, uint32_t>> out = {{"linear_attn.out_proj", H}};
        if (d.forms.gdn == Q4Form::Int4) {
          check_dense_int4(h.gdn_qkvz, ts, lp, qkvz);
          check_dense_int4(h.gdn_out, ts, lp, out);
        } else {   // bf16 tiles, one slice
          check_dense_bf16(h.gdn_qkvz, ts, lp, qkvz);
          check_dense_bf16(h.gdn_out, ts, lp, out);
          CHECK(h.gdn_out.shape.S == 1);
        }
        CHECK(h.gdn_qkvz.shape.N == 16384 && h.gdn_qkvz.shape.S == 1);
        check_dense_bf16(h.gdn_ab, ts, lp, {{"linear_attn.in_proj_a", 48}, {"linear_attn.in_proj_b", 48}});
        CHECK(h.qsa_qkvg.bytes() == 0 && h.qsa_small.empty());
      } else {
        const loader::Q4QsaSmall s = loader::q4_qsa_small(d);
        CHECK_EQ(h.qsa_small.size(), s.total);
        check_one_plus_w(h.qsa_small.data() + s.q_norm, view<uint16_t>(ts, lp + "self_attn.q_norm.weight"), d.head_dim);
        check_one_plus_w(h.qsa_small.data() + s.k_norm, view<uint16_t>(ts, lp + "self_attn.k_norm.weight"), d.head_dim);
        check_one_plus_w(h.qsa_small.data() + s.idx_q_norm, view<uint16_t>(ts, lp + "self_attn.indexer.q_layernorm.weight"),
                         d.idx_dim);
        check_one_plus_w(h.qsa_small.data() + s.idx_k_norm, view<uint16_t>(ts, lp + "self_attn.indexer.k_layernorm.weight"),
                         d.idx_dim);
        const std::vector<std::pair<std::string, uint32_t>> qkvg = {
            {"self_attn.q_proj", 2 * d.q_n()}, {"self_attn.k_proj", d.kv_n()}, {"self_attn.v_proj", d.kv_n()}};
        if (d.forms.qsa == Q4Form::Int4) {
          check_dense_int4(h.qsa_qkvg, ts, lp, qkvg);   // k at 12288, v at 12800
          check_dense_int4(h.qsa_o, ts, lp, {{"self_attn.o_proj", H}});
          CHECK(h.qsa_qkvg.shape.S == d.qkvg_s && h.qsa_o.shape.S == d.o_s);
        } else {   // bf16 tiles, one slice
          check_dense_bf16(h.qsa_qkvg, ts, lp, qkvg);
          check_dense_bf16(h.qsa_o, ts, lp, {{"self_attn.o_proj", H}});
          CHECK(h.qsa_qkvg.shape.S == 1 && h.qsa_o.shape.S == 1);
        }
        check_dense_bf16(h.qsa_idx, ts, lp, {{"self_attn.indexer.index_qk_proj", d.idx_n()}});
        CHECK(h.gdn_qkvz.bytes() == 0 && h.gdn_small.empty());
      }
      if (l == d.ple_layer) {
        const loader::Q4PleOffsets o = loader::q4_ple_offsets(d);
        CHECK_EQ(h.ple.size(), o.total);
        const uint16_t* kt = reinterpret_cast<const uint16_t*>(h.ple.data() + o.kv);
        const uint16_t* kw = view<uint16_t>(ts, lp + "ple.key_proj.weight");
        const uint16_t* vw = view<uint16_t>(ts, lp + "ple.value_proj.weight");
        for (uint32_t k = 0; k < d.ple_e(); k += 41) {
          CHECK(tiled(kt, d.ple_e(), k, 10239) == kw[size_t(10239) * d.ple_e() + k]);
          CHECK(tiled(kt, d.ple_e(), k, 10240) == vw[k]);
        }
        check_one_plus_w(h.ple.data() + o.norm_key, view<uint16_t>(ts, lp + "ple.norm_key.weight"), d.hc_n());
        check_one_plus_w(h.ple.data() + o.norm_query, view<uint16_t>(ts, lp + "ple.norm_query.weight"), d.hc_n());
        check_one_plus_w(h.ple.data() + o.norm_conv, view<uint16_t>(ts, lp + "ple.norm_conv.weight"), d.hc_n());
        const float* pc = reinterpret_cast<const float*>(h.ple.data() + o.conv);
        const uint16_t* pw = view<uint16_t>(ts, lp + "ple.conv1d.weight");
        for (uint32_t i = 0; i < d.hc_n() * d.ple_conv_taps; ++i) CHECK(same_f32(pc[i], common::bf16_to_f32(pw[i])));
      } else {
        CHECK(h.ple.empty());
      }
    }
    // the top level
    CHECK(std::memcmp(ck.embed(), view<uint16_t>(ts, d.prefix + "embed_tokens.weight"), loader::q4_embed_bytes(d)) == 0);
    CHECK(std::memcmp(ck.lm_head(), view<uint16_t>(ts, "lm_head.weight"), size_t(d.vocab) * H * 2) == 0);
    check_hc(d, ck.final_mixer(), ts, d.prefix + "hyper_connection_mixer", false);
    const loader::Q4PleConstants pc = ck.ple_constants();
    CHECK(pc.multipliers[0] == 11 && pc.multipliers[2] == 17 && pc.sizes[15] == 1024 && pc.offsets[3] == 3300);
    CHECK_EQ(ck.skip_ple_shards(), size_t(2));
    CHECK_EQ(ck.skip_prefix("model.visual."), size_t(2));
    if (mtp) {
      // 8. the MTP head: bf16 experts -> rtn_int4_g64, block for block; the bf16 dense and shared arms
      loader::Q4HostLayer h;
      ck.repack_mtp(h);
      const Qwen4ExpDesc m = loader::q4_mtp_desc(d);
      const loader::Q4LayerBytes hb = h.bytes(), want_b = loader::q4_mtp_layer_bytes(d);
      CHECK_EQ(hb.total(), want_b.total());
      CHECK(h.qsa_qkvg.kind == model::WeightKind::Bf16 && hb.shared() == loader::q4_shared_gate_up_bytes(m) +
                                                                            loader::q4_shared_down_bytes(m));
      check_hc(d, h.hc_attn, ts, "mtp.layers.0.attn_hyper_connection", true);
      check_router(d, h, ts, "mtp.layers.0.");
      std::vector<uint32_t> qg(size_t(H / 8) * I), qu(qg.size()), qd(size_t(I / 8) * H);
      std::vector<uint16_t> sg(size_t(H / 64) * I), su(sg.size()), sd(size_t(I / 64) * H);
      std::vector<uint32_t> gu(loader::q4_gate_up_block_bytes(d) / 4), dn(loader::q4_down_block_bytes(d) / 4);
      for (uint32_t e = 0; e < d.experts; ++e) {
        const std::string ep = "mtp.layers.0.mlp.experts." + std::to_string(e) + ".";
        loader::rtn_int4_g64(view<uint16_t>(ts, ep + "gate_proj.weight"), H, I, qg.data(), sg.data());
        loader::rtn_int4_g64(view<uint16_t>(ts, ep + "up_proj.weight"), H, I, qu.data(), su.data());
        loader::rtn_int4_g64(view<uint16_t>(ts, ep + "down_proj.weight"), I, H, qd.data(), sd.data());
        common::repack_int4_layout1_cols(H, 2 * I, common::cols_interleave16({qg.data(), sg.data(), I}, {qu.data(), su.data(), I}),
                                         gu.data());
        common::repack_int4_layout1_cols(I, H, common::cols_concat({{qd.data(), sd.data(), H}}), dn.data());
        CHECK(std::memcmp(gu.data(), h.gate_up.data() + loader::q4_gate_up_offset(d, e) / 4, gu.size() * 4) == 0);
        CHECK(std::memcmp(dn.data(), h.down.data() + loader::q4_down_offset(d, e) / 4, dn.size() * 4) == 0);
      }
      const std::vector<uint8_t> fc = ck.mtp_fc();
      const loader::Q4MtpFcOffsets fo = loader::q4_mtp_fc_offsets(d);
      CHECK_EQ(fc.size(), fo.total);
      check_one_plus_w(fc.data() + fo.norm_hidden, view<uint16_t>(ts, "mtp.pre_fc_norm_hidden.weight"), d.hc_n());
      const uint16_t* fh = view<uint16_t>(ts, "mtp.fc_hidden.weight");
      for (uint32_t k = 0; k < H; k += 17)
        CHECK(tiled(reinterpret_cast<const uint16_t*>(fc.data() + fo.fc_hidden), H, k, 7) == fh[size_t(7) * H + k]);
      check_hc(d, ck.mtp_mixer(), ts, "mtp.hyper_connection_mixer", false);
      CHECK_EQ(loader::q4_mtp_bytes(d), want_b.total() + fo.total + loader::q4_final_mixer_bytes(d));
    }
    // 9. everything accounted for
    std::string names;
    const size_t left = ck.unconsumed(&names);
    if (left) std::fprintf(stderr, "unconsumed: %s\n", names.c_str());
    CHECK_EQ(left, size_t(0));
    {
      loader::Q4Checkpoint part(d, set);
      for (uint32_t l = 0; l < 2; ++l) {
        loader::Q4HostLayer h;
        part.repack_layer(l, h);
      }
      (void)part.embed();
      (void)part.lm_head();
      (void)part.final_mixer();
      (void)part.ple_constants();
      part.skip_ple_shards();
      part.skip_prefix("model.visual.");
      CHECK(part.unconsumed() > 0);
      const size_t skipped_layers = part.skip_layers_from(2);
      CHECK(skipped_layers > 0);
      if (mtp) CHECK(part.skip_prefix("mtp.") > 0);
      CHECK_EQ(part.unconsumed(), size_t(0));
    }
  }
  fs::remove_all(dir);
  std::printf("  ours form%s: forms read, names both ways, %u layers x %u expert blocks word for word (g64), the "
              "router, the small blocks, every (1 + w), the dense rows%s; 0 unconsumed\n",
              mtp ? " + MTP" : "", d.layers, d.experts,
              mtp ? ", the MTP head = rtn_int4_g64 of its bf16 experts" : "");
}


// loader::rtn_int4_g64 against tools/oracle/rtn_int4_golden.py's torch statement of its rule (`golden`: w BF16 [N][K],
// qweight I32 [K/8][N], scales F16 [K/64][N]), bit for bit.
void check_rtn_golden(const std::string& golden) {
  const loader::MappedFile f(golden);
  std::map<std::string, loader::TensorInfo> t;
  for (auto& [n, info] : loader::SafetensorsSet::parse_header(f.data(), f.size())) t[n] = info;
  uint64_t hlen = 0;
  std::memcpy(&hlen, f.data(), 8);
  const auto at = [&](const char* n) { return f.data() + 8 + hlen + t.at(n).begin; };
  const uint32_t N = uint32_t(t.at("w").shape[0]), K = uint32_t(t.at("w").shape[1]);
  CHECK(t.at("qweight").shape == (std::vector<uint64_t>{K / 8, N}));
  CHECK(t.at("scales").shape == (std::vector<uint64_t>{K / 64, N}));
  std::vector<uint16_t> w(size_t(N) * K);
  std::memcpy(w.data(), at("w"), w.size() * 2);
  std::vector<uint32_t> q(size_t(K / 8) * N);
  std::vector<uint16_t> sc(size_t(K / 64) * N);
  loader::rtn_int4_g64(w.data(), K, N, q.data(), sc.data());
  CHECK(std::memcmp(q.data(), at("qweight"), q.size() * 4) == 0);
  CHECK(std::memcmp(sc.data(), at("scales"), sc.size() * 2) == 0);
  std::printf("  rtn_int4_g64 = tools/oracle/rtn_int4_golden.py's rule on [%u][%u], bit for bit\n", N, K);
}

// The second checkpoint's switches (loader/qwen4exp_sources.h) over the fixture: a dense source (bf16 `.weight` of
// every GDN, QSA and shared linear, and a tensor in a shard that is not on the disk: only the files holding a needed
// tensor are opened) and an experts source (GPTQ int4 g128 with identity g_idx). --dense-form int4: each linear is
// rtn_int4_g64 of its source, the experts' blocks are the g128 source's words with each scale on both of its g64
// groups, the MTP head stays the export's, every name consumed. --dense-form bf16: the set shows the `.weight` tensors
// in place of the triplets (the forms read them). The refusals each name their tensor.
void check_overlay() {
  using loader::Q4Sources;
  const Qwen4ExpDesc d = test_desc({Q4Form::Int4, Q4Form::Int4, Q4Form::Int4, Q4Form::Bf16, {}});
  const uint32_t H = d.hidden, I = d.moe_inter, SI = d.shared_inter;
  const Tensors ts = fixture(d, true);
  const fs::path exp_dir = tmpdir("overlay_export"), dense_dir = tmpdir("overlay_dense"), ex_dir = tmpdir("overlay_ex");
  write_checkpoint(exp_dir, ts);
  Tensors dn;
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string b = Qwen4ExpDesc::layer_prefix(l);
    if (!d.is_qsa(l)) {
      lin(dn, b + "linear_attn.in_proj_qkv", H, d.conv_rows(), false);
      lin(dn, b + "linear_attn.in_proj_z", H, d.gdn_z_n(), false);
      lin(dn, b + "linear_attn.out_proj", d.gdn_z_n(), H, false);
    } else {
      lin(dn, b + "self_attn.q_proj", H, 2 * d.q_n(), false);
      lin(dn, b + "self_attn.k_proj", H, d.kv_n(), false);
      lin(dn, b + "self_attn.v_proj", H, d.kv_n(), false);
      lin(dn, b + "self_attn.o_proj", d.q_n(), H, false);
    }
    lin(dn, b + "mlp.shared_expert.gate_proj", H, SI, false);
    lin(dn, b + "mlp.shared_expert.up_proj", H, SI, false);
    lin(dn, b + "mlp.shared_expert.down_proj", SI, H, false);
  }
  write_checkpoint(dense_dir, dn);
  {   // lm_head.weight in a second shard that was never written: opening it would throw
    std::ifstream in(dense_dir / "model.safetensors.index.json");
    std::string ix((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string head = "\"weight_map\":{";
    ix.insert(ix.find(head) + head.size(), "\"lm_head.weight\":\"model-00002-of-00002.safetensors\",");
    std::ofstream(dense_dir / "model.safetensors.index.json") << ix;
  }
  // the experts' source: g128, identity g_idx; `bad` plants one refusal
  const auto write_experts = [&](const std::string& bad) {
    fs::remove_all(ex_dir);
    Tensors ex;
    for (uint32_t l = 0; l < d.layers; ++l)
      for (uint32_t e = 0; e < d.experts; ++e)
        for (const auto& [m, K, N] : {std::tuple{"gate_proj", H, I}, std::tuple{"up_proj", H, I},
                                      std::tuple{"down_proj", I, H}}) {
          const std::string b = Qwen4ExpDesc::layer_prefix(l) + "mlp.experts." + std::to_string(e) + "." + m;
          lin(ex, b, K, N, true, 128);
          Tensor gi{"I32", {K}, std::vector<uint8_t>(size_t(K) * 4)};
          for (uint32_t k = 0; k < K; ++k) reinterpret_cast<int32_t*>(gi.bytes.data())[k] = int32_t(k / 128);
          ex[b + ".g_idx"] = std::move(gi);
        }
    const std::string b1 = Qwen4ExpDesc::layer_prefix(1) + "mlp.experts.3.down_proj";
    if (bad == "qzeros") reinterpret_cast<uint32_t*>(ex[b1 + ".qzeros"].bytes.data())[5] = 0x77777778u;
    if (bad == "g_idx") std::swap(reinterpret_cast<int32_t*>(ex[b1 + ".g_idx"].bytes.data())[0],
                                  reinterpret_cast<int32_t*>(ex[b1 + ".g_idx"].bytes.data())[200]);
    if (bad == "scales") ex[b1 + ".scales"].shape = {I / 32, H};
    if (bad == "missing") ex.erase(b1 + ".qzeros");
    write_checkpoint(ex_dir, ex);
    std::ofstream(ex_dir / "config.json") << "{\"quantization_config\":{\"bits\":4,\"group_size\":128,\"sym\":true,"
                                             "\"quant_method\":\"auto-round\","
                                             "\"packing_format\":\"auto_round:auto_gptq\"}}";
    return ex;
  };
  const Tensors ex = write_experts("");
  Q4Sources all;
  all.dense_from = dense_dir.string() + "/";
  all.gdn = all.qsa = all.shared = true;
  all.dense_form = Q4Form::Int4;
  all.experts_from = ex_dir.string() + "/";
  CHECK(all.text() == " dense-from " + all.dense_from + " groups gdn,qsa,shared form int4 experts-from " +
                          all.experts_from);
  CHECK(Q4Sources{}.text().empty());
  {   // each switch's weights-cache layout text and disk-tier namespace text (b70-serve appends " lm-head bf16" and
      // Q4Sources::text() to prefix_disk.model) differ from the default's and from each other's; the default's are
      // the texts before the switches (the namespace adds nothing, the layout reads as it did)
    const Qwen4ExpDesc& fn = model::qwen4exp();
    CHECK(loader::q4_cache_layout(fn, "whole layers,", {}) ==
          "whole layers, 48 layers, dense int4, shared int4, routed experts int4 g64");
    CHECK(loader::q4_cache_layout(fn, "tp halves,", {}) ==
          "tp halves, 48 layers, dense int4, shared int4, routed experts int4 g64");
    struct Arm {
      const char* name;
      bool lm_bf16;
      Q4Sources s;
      Q4Forms forms;
    };
    const auto src = [&](bool g, bool q, bool sh, Q4Form form, bool experts) {
      Q4Sources s;
      if (g || q || sh) {
        s.dense_from = "/src/dense/";
        s.gdn = g;
        s.qsa = q;
        s.shared = sh;
        s.dense_form = form;
      }
      if (experts) s.experts_from = "/src/experts/";
      return s;
    };
    const Q4Form I4 = Q4Form::Int4, B = Q4Form::Bf16;
    const std::vector<Arm> arms = {
        {"default", false, {}, {I4, I4, I4, B, {}}},
        {"lm-head bf16", true, {}, {I4, I4, I4, B, {}}},
        {"dense int4 gdn", false, src(true, false, false, I4, false), {I4, I4, I4, B, {}}},
        {"dense bf16 gdn", false, src(true, false, false, B, false), {B, I4, I4, B, {}}},
        {"dense bf16 qsa,shared", false, src(false, true, true, B, false), {I4, B, B, B, {}}},
        {"dense bf16 gdn,qsa,shared", false, src(true, true, true, B, false), {B, B, B, B, {}}},
        {"experts-from", false, src(false, false, false, B, true), {I4, I4, I4, B, {}}},
        {"everything", true, src(true, true, true, B, true), {B, B, B, B, {}}},
    };
    std::set<std::string> layouts, spaces;
    for (const Arm& a : arms) {
      Qwen4ExpDesc d = fn;
      d.forms = a.forms;
      const std::string layout = loader::q4_cache_layout(d, "whole layers,", a.s);
      const std::string space = (a.lm_bf16 ? std::string(" lm-head bf16") : "") + a.s.text();
      std::printf("  %-26s layout '%s', namespace '%s'\n", a.name, layout.c_str(), space.c_str());
      CHECK(space.empty() == (std::string(a.name) == "default"));
      spaces.insert(space);
      if (!a.lm_bf16 || a.s.on()) layouts.insert(layout);   // the head's form is not the cache's (read every load)
    }
    CHECK_EQ(spaces.size(), arms.size());
    CHECK_EQ(layouts.size(), arms.size() - 1);
  }
  {
    loader::SafetensorsSet set(exp_dir.string() + "/");
    const loader::Q4Overlay ov = loader::q4_overlay(set, d, all);
    CHECK(ov.forms.gdn == Q4Form::Int4 && ov.forms.qsa == Q4Form::Int4 && ov.forms.shared == Q4Form::Int4 &&
          ov.forms.mtp_experts == Q4Form::Bf16);
    CHECK_EQ(ov.rerounded.size(), size_t(3 * 3 + 4 + 4 * 3));
    CHECK_EQ(ov.g_idx, size_t(d.layers) * d.experts * 3);
    std::printf("%s", ov.lines.c_str());
    for (const char* w : {"  gdn         9 linears", "  qsa         4 linears", "  shared      12 linears", "g128"})
      CHECK(ov.lines.find(w) != std::string::npos);
    const loader::QuantScan scan = loader::assert_quant_invariants(set);
    CHECK_EQ(scan.g_idx_tensors, ov.g_idx);
    loader::Q4Checkpoint ck(d, set, ov.rerounded);
    ck.check_names(true);
    // the expected int4 of a re-rounded linear: rtn_int4_g64 of its source, as triplet tensors
    Tensors rt;
    const auto rtn = [&](const std::string& base, uint32_t K, uint32_t N) {
      Tensor q{"I32", {K / 8, N}, std::vector<uint8_t>(size_t(K / 8) * N * 4)};
      Tensor sc{"F16", {K / 64, N}, std::vector<uint8_t>(size_t(K / 64) * N * 2)};
      loader::rtn_int4_g64(view<uint16_t>(dn, base + ".weight"), K, N, reinterpret_cast<uint32_t*>(q.bytes.data()),
                           reinterpret_cast<uint16_t*>(sc.bytes.data()));
      rt[base + ".qweight"] = std::move(q);
      rt[base + ".scales"] = std::move(sc);
    };
    for (uint32_t l = 0; l < d.layers; ++l) {
      const std::string lp = Qwen4ExpDesc::layer_prefix(l);
      loader::Q4HostLayer h;
      ck.repack_layer(l, h);
      CHECK_EQ(h.bytes().total(), loader::q4_layer_bytes(d, l).total());
      if (!d.is_qsa(l)) {
        rtn(lp + "linear_attn.in_proj_qkv", H, d.conv_rows());
        rtn(lp + "linear_attn.in_proj_z", H, d.gdn_z_n());
        rtn(lp + "linear_attn.out_proj", d.gdn_z_n(), H);
        check_dense_int4(h.gdn_qkvz, rt, lp,
                         {{"linear_attn.in_proj_qkv", d.conv_rows()}, {"linear_attn.in_proj_z", d.gdn_z_n()}});
        check_dense_int4(h.gdn_out, rt, lp, {{"linear_attn.out_proj", H}});
      } else {
        rtn(lp + "self_attn.q_proj", H, 2 * d.q_n());
        rtn(lp + "self_attn.k_proj", H, d.kv_n());
        rtn(lp + "self_attn.v_proj", H, d.kv_n());
        rtn(lp + "self_attn.o_proj", d.q_n(), H);
        check_dense_int4(h.qsa_qkvg, rt, lp,
                         {{"self_attn.q_proj", 2 * d.q_n()}, {"self_attn.k_proj", d.kv_n()},
                          {"self_attn.v_proj", d.kv_n()}});
        check_dense_int4(h.qsa_o, rt, lp, {{"self_attn.o_proj", H}});
      }
      {   // the shared expert: the layout-1 blocks of the re-rounded gate||up and down, byte for byte
        const std::string sp = lp + "mlp.shared_expert.";
        rtn(sp + "gate_proj", H, SI);
        rtn(sp + "up_proj", H, SI);
        rtn(sp + "down_proj", SI, H);
        const auto part = [&](const std::string& b, uint32_t N) {
          return common::Part{view<uint32_t>(rt, b + ".qweight"), view<uint16_t>(rt, b + ".scales"), N};
        };
        std::vector<uint8_t> want(h.shared.size(), 0);
        const common::Part g = part(sp + "gate_proj", SI), u = part(sp + "up_proj", SI);
        common::repack_int4_layout1_cols(H, 2 * SI, common::cols_interleave16(g, u),
                                         reinterpret_cast<uint32_t*>(want.data()));
        common::repack_int4_layout1_cols(SI, H, common::cols_concat({part(sp + "down_proj", H)}),
                                         reinterpret_cast<uint32_t*>(want.data() + h.shared_gate_up));
        CHECK(want == h.shared);
      }
      check_experts(d, h, ex, lp, 128);
      rt.clear();
    }
    {   // the MTP head's experts: the export's bf16, re-rounded as before
      loader::Q4HostLayer h;
      ck.repack_mtp(h);
      std::vector<uint32_t> q(size_t(H / 8) * I);
      std::vector<uint16_t> sc(size_t(H / 64) * I);
      loader::rtn_int4_g64(view<uint16_t>(ts, "mtp.layers.0.mlp.experts.0.gate_proj.weight"), H, I, q.data(),
                           sc.data());
      CHECK(l1_word(h.gate_up.data(), H, 7, 3) == q[size_t(7) * I + 3]);
    }
    (void)ck.embed();
    (void)ck.lm_head();
    (void)ck.final_mixer();
    (void)ck.ple_constants();
    (void)ck.mtp_fc();
    (void)ck.mtp_mixer();
    ck.skip_ple_shards();
    ck.skip_prefix("model.visual.");
    std::string names;
    const size_t left = ck.unconsumed(&names);
    if (left) std::fprintf(stderr, "unconsumed: %s\n", names.c_str());
    CHECK_EQ(left, size_t(0));
  }
  {   // --dense-form bf16 (gdn): the set shows the source's `.weight`, no triplet, and the forms read them: the GDN
      // group bf16, the others the export's
    loader::SafetensorsSet set(exp_dir.string() + "/");
    Q4Sources b;
    b.dense_from = all.dense_from;
    const loader::Q4Overlay ov = loader::q4_overlay(set, d, b);
    CHECK(ov.forms.gdn == Q4Form::Bf16 && ov.forms.qsa == Q4Form::Int4 && ov.forms.shared == Q4Form::Int4);
    CHECK(ov.rerounded.empty());
    const std::string l0 = Qwen4ExpDesc::layer_prefix(0) + "linear_attn.in_proj_qkv";
    const std::string l3 = Qwen4ExpDesc::layer_prefix(3) + "self_attn.q_proj";
    CHECK(set.tensors().contains(l0 + ".weight") && !set.tensors().contains(l0 + ".qweight") &&
          !set.tensors().contains(l0 + ".scales") && !set.tensors().contains(l0 + ".qzeros"));
    CHECK(set.tensors().contains(l3 + ".qweight") && !set.tensors().contains(l3 + ".weight"));
    CHECK(std::memcmp(set.data(set.tensors().at(l0 + ".weight")), view<uint8_t>(dn, l0 + ".weight"),
                      size_t(d.conv_rows()) * H * 2) == 0);
  }
  {   // refusals, each naming its tensor
    const auto refused = [&](const Q4Sources& s, const std::string& naming, bool scan = false) {
      loader::SafetensorsSet set(exp_dir.string() + "/");
      throws_naming(naming, [&] {
        (void)loader::q4_overlay(set, d, s);
        if (scan) (void)loader::assert_quant_invariants(set);
      });
    };
    const std::string b1 = Qwen4ExpDesc::layer_prefix(1) + "mlp.experts.3.down_proj";
    Q4Sources e;
    e.experts_from = all.experts_from;
    write_experts("qzeros");
    refused(e, b1 + ".qzeros", true);
    write_experts("g_idx");
    refused(e, b1 + ".g_idx", true);
    write_experts("scales");
    refused(e, b1 + ".scales");
    write_experts("missing");
    refused(e, b1 + ".qzeros");
    // a dense source with a linear missing, and one of another shape
    Tensors dn2;
    const std::string o3 = Qwen4ExpDesc::layer_prefix(3) + "self_attn.o_proj";
    for (const auto& [n, t] : dn)
      if (n.find(".self_attn.") != std::string::npos && n != o3 + ".weight") dn2[n] = t;
    const fs::path d2 = tmpdir("overlay_dense2");
    write_checkpoint(d2, dn2);
    Q4Sources q;
    q.dense_from = d2.string() + "/";
    q.gdn = false;
    q.qsa = true;
    q.dense_form = Q4Form::Int4;
    refused(q, o3 + ".weight");
    dn2[o3 + ".weight"] = dn.at(o3 + ".weight");
    dn2[o3 + ".weight"].shape = {d.q_n(), H};
    fs::remove_all(d2);
    write_checkpoint(d2, dn2);
    refused(q, o3 + ".weight");
    fs::remove_all(d2);
    Q4Sources g;
    throws_naming("'attn'", [&] { loader::parse_dense_groups("gdn,attn", g); });
    throws_naming("'qsa' is named twice", [&] { loader::parse_dense_groups("qsa,gdn,qsa", g); });
    loader::parse_dense_groups("shared,gdn", g);
    CHECK(g.gdn && !g.qsa && g.shared && g.groups() == "gdn,shared");
  }
  fs::remove_all(exp_dir);
  fs::remove_all(dense_dir);
  fs::remove_all(ex_dir);
  std::printf("  the second checkpoint's switches: re-rounded dense = rtn_int4_g64 of the source, g128 experts word "
              "for word with each scale on both g64 groups, the MTP head the export's, 0 unconsumed; bf16 form shown "
              "as `.weight`; only the needed shard opened; every refusal names its tensor\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: qwen4exp_repack_test <tests/loader/rtn_int4_g64_golden.safetensors>\n");
    return 2;
  }
  check_rtn_golden(argv[1]);
  check_overlay();
  check_forms_refusals();
  check_form({Q4Form::Int4, Q4Form::Int4, Q4Form::Int4, Q4Form::Bf16, {}}, true);   // ours, with the MTP head
  check_form({Q4Form::Bf16, Q4Form::Bf16, Q4Form::Int4, Q4Form::Bf16, {}}, true);   // the GDN and QSA projections bf16
  check_form({Q4Form::Int4, Q4Form::Int4, Q4Form::Bf16, Q4Form::Bf16, {}}, true);   // the shared expert bf16

  // 10. the real descriptor's derived bytes (the formulas the planner and the loader share).
  const Qwen4ExpDesc& d = model::qwen4exp();
  const loader::Q4LayerBytes g = loader::q4_layer_bytes(d, 0), q = loader::q4_layer_bytes(d, 3);
  const loader::Q4LayerBytes p = loader::q4_layer_bytes(d, 1);
  CHECK_EQ(g.experts(), size_t(d.experts) * (loader::q4_layout1_bytes(2560, 1280) + loader::q4_layout1_bytes(640, 2560)));
  // the int8 hyper-connection blocks (qwen4exp_layout.h's numbers)
  CHECK_EQ(g.hc_attn + g.hc_mlp, size_t(2) * 7178240);
  CHECK_EQ(loader::q4_hc_offsets(d, true).total, size_t(7178240));
  CHECK_EQ(loader::q4_final_mixer_bytes(d), size_t(7004160));
  CHECK_EQ(loader::q4_lm_head_bytes(d, true), size_t(248320) * 2560 + size_t(248320) * 4);
  CHECK_EQ(g.router, loader::q4_bf16_bytes(2560, 528));
  CHECK_EQ(g.gdn_qkvz, loader::q4_layout0_bytes(2560, 16384));
  CHECK_EQ(p.ple, loader::q4_bf16_bytes(2560, 12800) + size_t(3) * 10240 * 4 + size_t(10240) * 4 * 4);
  CHECK_EQ(p.total(), g.total() + p.ple);
  CHECK(g.shared() == loader::q4_layout1_bytes(2560, 1280) + loader::q4_layout1_bytes(640, 2560));
  const model::Q4Placement one = model::Q4Placement::one(d);
  size_t sum = 0;
  for (uint32_t l = 0; l < d.layers; ++l) sum += loader::q4_layer_bytes(d, l).total();
  CHECK_EQ(loader::q4_device_weight_bytes(d, one, 0, true, true),
           sum + loader::q4_final_mixer_bytes(d) + loader::q4_lm_head_bytes(d, true) +
               loader::q4_mtp_bytes(d));
  CHECK(loader::q4_device_has_qsa(d, one, 0, false));
  const std::vector<float> rope = loader::q4_rope_table(d, 4);
  CHECK(rope.size() == size_t(4) * 2 * 32 && rope[0] == 1.0f && rope[32] == 0.0f);
  std::printf("qwen4exp_repack_test OK (derived, the real descriptor): experts %zu B a layer, HC %zu B a layer, "
              "final mixer %zu B, int8 head %zu B; a GDN layer %zu B (%.3f GB), a QSA layer %zu B (%.3f GB), the PLE "
              "layer %zu B, the MTP head %zu B; read per token (a GDN layer) %zu B\n",
              g.experts(), g.hc_attn + g.hc_mlp, loader::q4_final_mixer_bytes(d), loader::q4_lm_head_bytes(d, true),
              g.total(), g.total() / 1e9, q.total(), q.total() / 1e9, p.total(), loader::q4_mtp_bytes(d),
              loader::q4_layer_read_per_token(d, 0));
  return 0;
}
