// the second checkpoint's switches (loader/qwen4exp_sources.h: b70-serve --dense-from / --dense-groups /
// --dense-form, --experts-from) over make_synth.py's synthetic checkpoints, host only (SKIP 77 without the data):
//   qwen4exp_overlay_synth_test <oracle-out/flash-next/synth>   (<dir>/dense: --dense-bf16 gdn,qsa; <dir>/shb:
//   --shared-bf16 - the same seed, so the same draws: each holds the other's bf16 groups as int4)
// Every layer repacked through the overlaid set (q4_overlay, then the forms read from it, then Q4Checkpoint), compared
// field by field with each checkpoint's own repack:
//   1. shb + --dense-from dense gdn,qsa bf16 and dense + --dense-from shb shared bf16: every group bf16, the forms read
//      from the overlaid names; both repack to the same bytes in every field, the GDN / QSA ones dense's own, the
//      shared expert shb's own, the rest each base's own; the 4-layer model's plan fits one card;
//   2. the same with --dense-form int4: the forms stay int4 and each overlaid linear is loader::rtn_int4_g64 of the
//      source's bf16 word for word (the shared expert in its layout-1 blocks); make_synth.py packs with another scale
//      (f16(amax / 8), the loader's RTN f16(2 amax / 15)), so the base's own int4 bytes are not those (the share of
//      words that still agree is printed);
//   3. shb + --experts-from dense: the routed experts the same draws packed the same way - every field shb's own.
// Every name consumed in each.
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "common/repack.h"
#include "loader/qwen4exp_layout.h"
#include "loader/qwen4exp_repack.h"
#include "loader/qwen4exp_sources.h"
#include "loader/quant.h"
#include "loader/rtn.h"
#include "loader/safetensors.h"
#include "model/qwen4exp.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace {

using loader::Q4HostLayer;
using loader::Q4HostWeight;
using loader::Q4Sources;
using model::Q4Form;

common::json::Value config(const std::string& snap) {
  std::ifstream f(snap + "config.json");
  std::stringstream s;
  s << f.rdbuf();
  return common::json::parse(s.str());
}

// A checkpoint opened through the switches `s`: the overlaid set, its forms, its repack.
struct Opened {
  std::unique_ptr<loader::SafetensorsSet> set;
  model::Qwen4ExpDesc d;
  std::unique_ptr<loader::Q4Checkpoint> ck;
  Opened(const std::string& snap, const Q4Sources& s) {
    const common::json::Value cfg = config(snap);
    const loader::QuantConfig qc = loader::check_qwen4exp_checkpoint_config(cfg);
    set = std::make_unique<loader::SafetensorsSet>(snap);
    const model::Qwen4ExpDesc pre = model::qwen4exp_desc(cfg, model::Q4Forms{});
    const loader::Q4Overlay ov = loader::q4_overlay(*set, pre, s);
    d = model::qwen4exp_desc(cfg, ov.forms);
    loader::check_quant_scan(qc, loader::assert_quant_invariants(*set));
    ck = std::make_unique<loader::Q4Checkpoint>(d, *set, ov.rerounded);
    ck->check_names(true);
    std::printf("%s", ov.lines.c_str());
  }
  Q4HostLayer layer(uint32_t l) const {
    Q4HostLayer h;
    ck->repack_layer(l, h);
    CHECK_EQ(h.bytes().total(), loader::q4_layer_bytes(d, l).total());
    return h;
  }
  // everything else read, nothing left over
  void finish() const {
    Q4HostLayer h;
    ck->repack_mtp(h);
    (void)ck->embed();
    (void)ck->lm_head();
    (void)ck->final_mixer();
    (void)ck->mtp_fc();
    (void)ck->mtp_mixer();
    (void)ck->ple_constants();
    ck->skip_ple_shards();
    ck->skip_prefix("model.visual.");
    std::string names;
    const size_t left = ck->unconsumed(&names);
    if (left) std::fprintf(stderr, "unconsumed: %s\n", names.c_str());
    CHECK_EQ(left, size_t(0));
  }
};

bool same(const Q4HostWeight& a, const Q4HostWeight& b) {
  return a.kind == b.kind && a.shape.K == b.shape.K && a.shape.N == b.shape.N && a.words == b.words &&
         a.scales == b.scales && a.tiles == b.tiles;
}

enum Part { kGdn, kQsa, kShared, kRest };
// The layer's fields by group: the GDN projections, the QSA projections, the shared expert, everything else.
bool same(const Q4HostLayer& a, const Q4HostLayer& b, Part p) {
  switch (p) {
    case kGdn:
      return same(a.gdn_qkvz, b.gdn_qkvz) && same(a.gdn_out, b.gdn_out);
    case kQsa:
      return same(a.qsa_qkvg, b.qsa_qkvg) && same(a.qsa_o, b.qsa_o);
    case kShared:
      return a.shared == b.shared && a.shared_gate_up == b.shared_gate_up;
    case kRest:
      return a.hc_attn == b.hc_attn && a.hc_mlp == b.hc_mlp && same(a.gdn_ab, b.gdn_ab) &&
             a.gdn_small == b.gdn_small && same(a.qsa_idx, b.qsa_idx) && a.qsa_small == b.qsa_small &&
             same(a.router, b.router) && a.gate_up == b.gate_up && a.down == b.down && a.ple == b.ple;
  }
  return false;
}

// rtn_int4_g64 of `src`'s bf16 `<base>.weight` [N][K]: its words [K/8][N] and scales [K/64][N]
struct Rtn {
  std::vector<uint32_t> q;
  std::vector<uint16_t> s;
  uint32_t N;
};
Rtn rtn(const loader::SafetensorsSet& src, const std::string& base, uint32_t K, uint32_t N) {
  const loader::TensorInfo& t = src.tensors().at(base + ".weight");
  CHECK(t.dtype == "BF16" && t.shape.size() == 2 && t.shape[0] == N && t.shape[1] == K);
  Rtn r{std::vector<uint32_t>(size_t(K / 8) * N), std::vector<uint16_t>(size_t(K / 64) * N), N};
  loader::rtn_int4_g64(reinterpret_cast<const uint16_t*>(src.data(t)), K, N, r.q.data(), r.s.data());
  return r;
}

// A layout-0 int4 linear (the GDN / QSA projections' form) whose column blocks are `parts`, in order.
bool equals_rtn(const Q4HostWeight& w, const std::vector<Rtn>& parts) {
  if (w.kind != model::WeightKind::Int4) return false;
  const uint32_t K = w.shape.K, N = w.shape.N;
  uint32_t off = 0;
  for (const Rtn& p : parts) {
    for (uint32_t r = 0; r < K / 8; ++r)
      for (uint32_t c = 0; c < p.N; ++c)
        if (w.words[size_t(r) * N + off + c] != p.q[size_t(r) * p.N + c]) return false;
    for (uint32_t g = 0; g < K / 64; ++g)
      for (uint32_t c = 0; c < p.N; ++c)
        if (w.scales[size_t(g) * N + off + c] != p.s[size_t(g) * p.N + c]) return false;
    off += p.N;
  }
  return off == N;
}

size_t same_words(const Q4HostWeight& a, const Q4HostWeight& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.words.size() && i < b.words.size(); ++i) n += a.words[i] == b.words[i];
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  namespace fs = std::filesystem;
  const std::string root = argc > 1 ? argv[1] : "oracle-out/flash-next/synth";
  for (const char* form : {"dense", "shb"})
    if (!fs::exists(fs::path(root) / form / "ckpt" / "config.json")) {
      std::printf("SKIP: no %s/%s/ckpt (make_synth.py --dense-bf16 gdn,qsa and --shared-bf16, the same seed)\n",
                  root.c_str(), form);
      return 77;
    }
  const std::string dense = root + "/dense/ckpt/", shb = root + "/shb/ckpt/";
  const auto sources = [](const std::string& from, bool gdn_qsa, Q4Form form) {
    Q4Sources s;
    s.dense_from = from;
    s.gdn = s.qsa = gdn_qsa;
    s.shared = !gdn_qsa;
    s.dense_form = form;
    return s;
  };
  const Opened own_dense(dense, {}), own_shb(shb, {});
  CHECK(own_dense.d.forms.gdn == Q4Form::Bf16 && own_dense.d.forms.qsa == Q4Form::Bf16 &&
        own_dense.d.forms.shared == Q4Form::Int4);
  CHECK(own_shb.d.forms.gdn == Q4Form::Int4 && own_shb.d.forms.qsa == Q4Form::Int4 &&
        own_shb.d.forms.shared == Q4Form::Bf16);
  const model::Qwen4ExpDesc& d = own_shb.d;
  // 1. every group bf16, from either side
  {
    const Opened a(shb, sources(dense, true, Q4Form::Bf16)), c(dense, sources(shb, false, Q4Form::Bf16));
    for (const Opened* o : {&a, &c})
      CHECK(o->d.forms.gdn == Q4Form::Bf16 && o->d.forms.qsa == Q4Form::Bf16 && o->d.forms.shared == Q4Form::Bf16);
    for (uint32_t l = 0; l < d.layers; ++l) {   // two layers held at a time (~1.3 GB each: 512 experts)
      const Q4HostLayer ha = a.layer(l);
      {
        const Q4HostLayer hc = c.layer(l);
        for (const Part p : {kGdn, kQsa, kShared, kRest}) CHECK(same(ha, hc, p));
      }
      {
        const Q4HostLayer hd = own_dense.layer(l);
        CHECK(same(ha, hd, kGdn) && same(ha, hd, kQsa));
      }
      const Q4HostLayer hs = own_shb.layer(l);
      CHECK(same(ha, hs, kShared) && same(ha, hs, kRest));
    }
    a.finish();
    c.finish();
    const std::array<size_t, model::kQ4TpCards> caps = {32530000000ull, 32530000000ull};
    runtime::qwen4exp::require_fits(runtime::qwen4exp::plan(a.d, model::Q4Placement::one(a.d), 32768, true, true),
                                    caps, 1500000000ull);
    std::printf("  shb + dense's GDN / QSA bf16 = dense + shb's shared bf16, every layer bitwise (forms %s / shared "
                "%s); each group its source's own repack\n",
                model::q4_dense_name(a.d.forms).c_str(), model::q4_form_name(a.d.forms.shared));
  }
  // 2. re-rounded to int4 g64 at load
  {
    const Opened b(shb, sources(dense, true, Q4Form::Int4)), e(dense, sources(shb, false, Q4Form::Int4));
    CHECK(b.d.forms.gdn == Q4Form::Int4 && b.d.forms.qsa == Q4Form::Int4 && b.d.forms.shared == Q4Form::Bf16);
    CHECK(e.d.forms.gdn == Q4Form::Bf16 && e.d.forms.qsa == Q4Form::Bf16 && e.d.forms.shared == Q4Form::Int4);
    const loader::SafetensorsSet& ds = *own_dense.set;
    const loader::SafetensorsSet& ss = *own_shb.set;
    size_t agree = 0, words = 0;
    for (uint32_t l = 0; l < d.layers; ++l) {
      const std::string lp = model::Qwen4ExpDesc::layer_prefix(l);
      const uint32_t H = d.hidden, SI = d.shared_inter;
      {
        const Q4HostLayer he = e.layer(l), hd = own_dense.layer(l);
        CHECK(same(he, hd, kGdn) && same(he, hd, kQsa) && same(he, hd, kRest));
        // the shared expert: the layout-1 blocks of the re-rounded gate||up (interleaved by 16) and down
        const std::string sp = lp + "mlp.shared_expert.";
        const Rtn g = rtn(ss, sp + "gate_proj", H, SI), u = rtn(ss, sp + "up_proj", H, SI);
        const Rtn dn = rtn(ss, sp + "down_proj", SI, H);
        std::vector<uint8_t> want(he.shared.size(), 0);
        common::repack_int4_layout1_cols(H, 2 * SI,
                                         common::cols_interleave16(common::Part{g.q.data(), g.s.data(), SI},
                                                                   common::Part{u.q.data(), u.s.data(), SI}),
                                         reinterpret_cast<uint32_t*>(want.data()));
        common::repack_int4_layout1_cols(SI, H, common::cols_concat({common::Part{dn.q.data(), dn.s.data(), H}}),
                                         reinterpret_cast<uint32_t*>(want.data() + he.shared_gate_up));
        CHECK(want == he.shared);
      }
      const Q4HostLayer hb = b.layer(l), hs = own_shb.layer(l);
      CHECK(same(hb, hs, kShared) && same(hb, hs, kRest));
      if (!d.is_qsa(l)) {
        CHECK(equals_rtn(hb.gdn_qkvz, {rtn(ds, lp + "linear_attn.in_proj_qkv", H, d.conv_rows()),
                                       rtn(ds, lp + "linear_attn.in_proj_z", H, d.gdn_z_n())}));
        CHECK(equals_rtn(hb.gdn_out, {rtn(ds, lp + "linear_attn.out_proj", d.gdn_z_n(), H)}));
        agree += same_words(hb.gdn_qkvz, hs.gdn_qkvz) + same_words(hb.gdn_out, hs.gdn_out);
        words += hb.gdn_qkvz.words.size() + hb.gdn_out.words.size();
      } else {
        CHECK(equals_rtn(hb.qsa_qkvg, {rtn(ds, lp + "self_attn.q_proj", H, 2 * d.q_n()),
                                       rtn(ds, lp + "self_attn.k_proj", H, d.kv_n()),
                                       rtn(ds, lp + "self_attn.v_proj", H, d.kv_n())}));
        CHECK(equals_rtn(hb.qsa_o, {rtn(ds, lp + "self_attn.o_proj", d.q_n(), H)}));
        agree += same_words(hb.qsa_qkvg, hs.qsa_qkvg) + same_words(hb.qsa_o, hs.qsa_o);
        words += hb.qsa_qkvg.words.size() + hb.qsa_o.words.size();
      }
    }
    b.finish();
    e.finish();
    std::printf("  --dense-form int4: each overlaid linear = rtn_int4_g64 of its source word for word, the rest each "
                "base's own; make_synth.py's int4 (scale f16(amax / 8), not f16(2 amax / 15)) agrees on %.1f%% of "
                "the GDN / QSA words\n",
                100.0 * double(agree) / double(words));
  }
  // 3. the routed experts from another checkpoint (the same draws packed by the same rule here)
  {
    Q4Sources s;
    s.experts_from = dense;
    const Opened x(shb, s);
    CHECK(x.d.forms.gdn == Q4Form::Int4 && x.d.forms.shared == Q4Form::Bf16);
    for (uint32_t l = 0; l < d.layers; ++l) {
      const Q4HostLayer hx = x.layer(l), hs = own_shb.layer(l);   // the experts: the same draws, the same packer
      for (const Part p : {kGdn, kQsa, kShared, kRest}) CHECK(same(hx, hs, p));
    }
    x.finish();
    std::printf("  --experts-from: the main layers' experts read from the second checkpoint, every layer bitwise "
                "the base's own\n");
  }
  std::printf("qwen4exp_overlay_synth_test OK\n");
  return 0;
}
