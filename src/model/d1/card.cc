#include "model/d1/card.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "common/bf16.h"
#include "common/json.h"
#include "kernels/attention/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "model/d1/int8_export.h"
#include "model/d1/tensors.h"
#include "model/settings.h"
#include "mqb/loader/load.h"
#include "mqb/loader/snapshot.h"
#include "l0/cmdlist.h"
#include "l0/launches.h"
#include "mqb/blocks/control.h"
#include "mqb/prefill/gemm.h"
#include "mqb/prefill/gemm_l0.h"

namespace model::d1 {

using mqb::prefill::arg_val;
using mqb::prefill::GemmBatch;
using mqb::prefill::PtrArg;

namespace {
uint32_t pad256(uint32_t n) { return (n + 255) / 256 * 256; }
// W8A8 split-K's int32 slices: at most a 128 x 256 tile a core
constexpr size_t kSplitKBytes = size_t(kernels::kBuiltXeCores) * 128 * 256 * 4;
// The rows one launch of the head takes: a request that asks more has further launches.
constexpr uint32_t kHeadRows = 256;
}  // namespace

// A layer linear as its launches read it: bf16 [K][ld] (ld = pad256(N)), or the int8 pass's VNNI-4 [Kq / 4][ld] u32 (ld = Np,
// a multiple of 1024) with its column scales.
struct Card::Lin {
  uint32_t K = 0, N = 0, ld = 0;
  const void *w = nullptr, *ws = nullptr;
};
struct Card::Layer {
  Lin mix_in, mix_out, w13, w2;
};

// The logits of a run's head rows as they come off the card, and as they are handed back.
struct Card::Head {
  struct Batch {
    uint32_t rows = 0, ldc = 0;
    const float* sums = nullptr;   // [rows][ldc], host memory
  };
  std::vector<Batch> batches;
  std::vector<uint32_t> column;       // of each logit handed back, in its row
  std::vector<uint32_t> per_row;      // the logits a head row hands back
  std::vector<uint16_t> logits;
};

std::vector<uint32_t> set_spans(std::span<const int32_t> sets, uint32_t rows) {
  std::vector<uint32_t> span(size_t(rows) * 2, 0);
  for (uint32_t r = 0; r < rows;) {
    uint32_t e = r + 1;
    if (sets.empty() || sets[r] < 0) {   // a state row sees every row
      span[2 * r + 1] = rows;
      r = e;
      continue;
    }
    while (e < rows && sets[e] == sets[r]) ++e;
    for (uint32_t t = r; t < e; ++t) {
      span[2 * t] = r;
      span[2 * t + 1] = e;
    }
    r = e;
  }
  return span;
}

Card::Card(l0::Context& ctx, const std::string& snapshot, bool int8_pass, uint32_t rows, uint32_t requests)
    : ctx_(ctx),
      d_(model::lfm3_desc(mqb::loader::read_json(mqb::loader::resolve_snapshot(snapshot) + "config.json"))),
      w8a8_(int8_pass),
      rows_(pad256(rows)),
      kc_(ctx),
      files_(requests) {
  static_assert(kRunRows == kernels::window_text::kRows);
  if (d_.hidden != kernels::window_text::kHidden || d_.qkvg_n() != kernels::window_text::kQkvN || d_.window !=
      kernels::window_text::kWindow)
    throw std::runtime_error("d1: the kernels are built for d1-Omni-2B's widths");
  const uint32_t H = d_.hidden, I = d_.inter;
  const std::string dir = mqb::loader::resolve_snapshot(snapshot);
  const Sizes sizes{.d = d_, .int8 = w8a8_};
  const auto fill = [&](mqb::loader::Table table, const char* name) {
    mqb::loader::Table* const tables[] = {&table};
    l0::Context* const cards[] = {&ctx_};
    mqb::loader::load(tables, cards, {.name = name, .cache = {}});
    weight_bytes_ += table.bytes(mqb::loader::Place::Card);
  };
  fill(table_of(w_, sizes, mqb::loader::Checkpoint::open(dir)), "d1");
  if (w8a8_) {
    const std::string folder = mqb::loader::resolve_snapshot(int8_source(d_).export_repo, kInt8File);
    check_int8_export(folder + kInt8File, d_);
    fill(int8_table_of(w_, sizes, mqb::loader::Checkpoint::open(folder)), "d1's int8 linears");
  }
  const auto lin = [&](const mqb::loader::Slot& s, uint32_t K, uint32_t N) {
    if (!w8a8_) return Lin{.K = K, .N = N, .ld = pad256(N), .w = s.ptr()};
    return Lin{.K = K, .N = N, .ld = up1024(N), .w = s.ptr(), .ws = s.as<uint8_t>() + size_t(up1024(K)) * up1024(N)};
  };
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const Linears& s = w_.layers[l].linears;
    const bool conv = d_.kinds[l] == model::Lfm3Layer::Conv;
    layers_.push_back({.mix_in = lin(s.mix_in, H, conv ? 3 * H : d_.qkvg_n()), .mix_out = lin(s.mix_out, conv ? H : d_.q_n(), H),
                       .w13 = lin(s.w13, H, 2 * I), .w2 = lin(s.w2, I, H)});
  }
  ctrl_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Shared, sizeof(mqb::blocks::Control));
  std::memset(ctrl_->ptr(), 0, ctrl_->size());

  const size_t R = rows_;
  auto dev = [&](size_t bytes) {
    scratch_bytes_ += bytes;
    return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes);
  };
  ids_ = dev(R * 4);
  resid_ = dev(R * H * 2);
  x_ = dev(R * H * 2);
  part_ = dev(R * 3 * H * 4);   // in_proj's 6144 columns, the widest fp32 output
  y_ = dev(R * H * 2);
  h_ = dev(R * I * 2);
  aq_ = dev(R * d_.q_n() * 2);
  k_ = dev(R * d_.kv_n() * 2);
  v_ = dev(R * d_.kv_n() * 2);
  gate_ = dev(R * d_.q_heads * 4);
  span_ = dev(R * 8);
  seg_ = dev(R * 16);
  sumsq_r_ = dev(size_t(kernels::window_text::kG) * kRunRows * 4);
  if (w8a8_) {
    xq_ = dev(R * 8192);   // the widest rotated K: w2's 7680 zero-extended
    xs_ = dev(R * 4);
    sk_ = dev(kSplitKBytes);
  }
  head_idx_ = dev((size_t(kHeadRows) + d_.vocab) * 4);
  head_x_ = dev(size_t(kHeadRows) * H * 2);
  head_w_ = dev(size_t(pad256(d_.vocab)) * H * 2);
  logits_ = dev(size_t(kHeadRows) * pad256(d_.vocab) * 4);
}

Card::~Card() = default;

// R_K's signs for a K rotated and rounded up to 1024.
const void* Card::signs(uint32_t Kq) const { return (Kq == up1024(d_.hidden) ? w_.signs_hidden : w_.signs_inter).ptr(); }

// out = x W: bf16 x [C][K] -> fp32 [C][w.ld] (silu: bf16 [C][N / 2], gate||up's SiLU epilogue). W8A8: x null when
// the norm or the conv before wrote the rows rotated and quantised (xq_, xs_); b16: out bf16 [C][N] (linear_prompt_int8_B16's store,
// rne of the fp32 sums: the words its readers round them to).
void Card::linear(const Lin& w, const l0::Mem* x, uint32_t C, l0::Mem& out, bool silu, bool b16) {
  if (!w8a8_) {
    const GemmBatch gb{C, w.K, w.ld, 1, w.K, w.ld, silu ? 0 : w.ld, 0, 0, 0};
    // linear_prompt_bf16_short up to C x ld = 2^20 outputs, linear_prompt_bf16 past it: over the whole N with no dequant linear_prompt_bf16 wins far
    // below kPfSmallMaxRows (lfm3_kernels_test --bench-linears, card 0, us small / linear_prompt_bf16: gate||up 125 / 139 at 64
    // rows, 246 / 140 at 128, 1706 / 484 at 1024; conv in_proj 41 / 70 at 128, 82 / 65 at 200; out_proj and down
    // (ld 2048) small to 512 rows, 34 / 62 and 134 / 220, linear_prompt_bf16 from 768, 115 / 58 and 506 / 207;
    // q||k||v||gate alone turns at 200, 73 / 52, and keeps the small tile to 315 rows). Bitwise the same either way.
    const uint32_t small_max = std::min(mqb::prefill::kPfSmallMaxRows, (1u << 20) / w.ld);
    if (silu)
      mqb::prefill::gemm_l0_silu(*cx_, kc_, gb, x->as<uint16_t>(), static_cast<const uint16_t*>(w.w), out.as<uint16_t>(), w.N / 2, false,
                            small_max);
    else
      mqb::prefill::gemm_l0(*cx_, kc_, gb, x->as<uint16_t>(), static_cast<const uint16_t*>(w.w), out.as<float>(), false, false, false,
                       small_max);
    return;
  }
  const uint32_t Mp = pad256(C), Kq = (w.K + 1023) / 1024 * 1024;
  // the columns computed: N rounded to the GEMM's 256 (q||k||v||gate: 3328 of the file's 4096)
  const uint32_t N = pad256(w.N), ldc = silu ? w.N / 2 : N;
  if (x)
    cx_->launch(kc_(kernels::linear::quant_fma_variant(w.K), "linear_prompt_int8_quant"), Mp, 1, 1,
               {PtrArg(x->ptr()), PtrArg(signs(Kq)), PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), arg_val(w.K)});
  const std::string gv = b16 ? "linear_prompt_int8_B16" : kernels::linear::pf_gemm_i8_variant(silu);
  // in_proj, q||k||v||gate and gate||up (more than 8 column blocks): 128-row work-groups in groups of 8 row blocks,
  // so a wave reads a weight column block once for 8 row blocks; out / o_proj and w2 (8) by the table
  const bool wide = N / kernels::linear::kPfGemmI8WgN > 8;
  const uint32_t wgm = wide ? 128 : kernels::linear::pf_gemm_i8_wg_m(Kq, N, Mp);
  l0::Kernel& gemm = kc_(wide         ? kernels::linear::pf_gemm_i8_m128_rg8_variant(gv)
                         : wgm == 128 ? kernels::linear::pf_gemm_i8_m128_variant(gv)
                                      : gv,
                         "linear_prompt_int8");
  // w2 at 256 rows (K 8192, 16 work-groups on 32 cores): K split over the cores in int32 slices, their sum scaled by
  // linear_prompt_int8_skred - the same bytes, faster
  const uint32_t wgs = Mp / wgm * (N / kernels::linear::kPfGemmI8WgN);
  if (wgm == 128 && Kq >= 8192 && wgs < kernels::kBuiltXeCores) {
    const uint32_t splits = kernels::kBuiltXeCores / wgs;
    cx_->launch(kc_("linear_prompt_int8_M128_SK", "linear_prompt_int8"), Mp / wgm, N / kernels::linear::kPfGemmI8WgN, splits,
               {PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.w), PtrArg(w.ws), PtrArg(sk_->ptr()),
                arg_val(Mp), arg_val(Kq), arg_val(N), arg_val(Kq / 2), arg_val(w.ld), arg_val(N)});
    cx_->launch(kc_(b16 ? "linear_prompt_int8_skred_B16" : "linear_prompt_int8_skred", "linear_prompt_int8_skred"), N / 256, Mp, 1,
               {PtrArg(sk_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.ws), PtrArg(out.ptr()), arg_val(Mp),
                arg_val(N), arg_val(ldc), arg_val(splits)});
    return;
  }
  if (silu)
    cx_->launch(gemm, Mp / wgm, N / kernels::linear::kPfGemmI8WgN, 1,
               {PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.w), PtrArg(w.ws), PtrArg(out.ptr()),
                arg_val(Mp), arg_val(Kq), arg_val(N), arg_val(Kq / 2), arg_val(w.ld), arg_val(ldc),
                PtrArg(kc_.silu_table(*cx_))});
  else
    cx_->launch(gemm, Mp / wgm, N / kernels::linear::kPfGemmI8WgN, 1,
               {PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.w), PtrArg(w.ws), PtrArg(out.ptr()),
                arg_val(Mp), arg_val(Kq), arg_val(N), arg_val(Kq / 2), arg_val(w.ld), arg_val(ldc)});
}

FamilyCard::Memory Card::plan(const model::Lfm3Desc& d, bool int8_pass, uint32_t rows) {
  const size_t R = pad256(rows), H = d.hidden, V = pad256(d.vocab);
  const size_t q8 = int8_pass ? R * 8192 + R * 4 + kSplitKBytes : 0;
  Weights w;
  const Sizes sizes{.d = d, .int8 = int8_pass};
  size_t weights = table_of(w, sizes, nullptr).bytes(mqb::loader::Place::Card);
  if (int8_pass) weights += int8_table_of(w, sizes, nullptr).bytes(mqb::loader::Place::Card);
  return {.weights = weights,
          .scratch = R * 4 + R * H * 2 * 3 /* resid, x, y */ + R * 3 * H * 4 + R * d.inter * 2 + R * d.q_n() * 2 +
                     R * d.kv_n() * 2 * 2 + R * d.q_heads * 4 + R * 8 + R * 16 /* seg */ +
                     size_t(kernels::window_text::kG) * kRunRows * 4 + q8 +
                     (size_t(kHeadRows) + d.vocab) * 4 + size_t(kHeadRows) * H * 2 + V * H * 2 + size_t(kHeadRows) * V * 4,
          .int8 = int8_of(int8_pass)};
}

// ---- the prompt units -------------------------------------------------------------------------------------------------

mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  cx_.emplace(ctx_, *prompt.compute);
  return *this;
}
mqb::prefill::Room Card::room(mqb::prefill::Pass) const { return {.rows = rows_, .requests = kD1.requests_a_card, .sets = true, .reads = true}; }

template <class T>
T* Card::stage(size_t n) {
  host_.push_back(std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, std::max<size_t>(n, 1) * sizeof(T)));
  return host_.back()->as<T>();
}

void Card::begin(const mqb::prefill::Plan&, std::span<const mqb::prefill::Run> runs) {
  dropped();
  runs_ = runs;
}
void Card::dropped() {
  runs_ = {};
  heads_.clear();
  host_.clear();
}
void Card::head(uint32_t) { throw std::logic_error("d1: it writes no ids, so a prompt of it has no next one"); }

// A chunk is one unit: its rows staged, then every layer.
bool Card::unit(const mqb::prefill::Chunk& chunk, uint32_t, At&) {
  const uint32_t H = d_.hidden, M = kRunRows, G = kernels::window_text::kG, C = chunk.rows;
  const bool segs = chunk.parts.size() > 1;
  uint32_t* const ids = stage<uint32_t>(C);
  uint32_t* const span = stage<uint32_t>(size_t(C) * 2);
  uint32_t* const seg = segs ? stage<uint32_t>(size_t(C) * 4) : nullptr;
  uint32_t state = 0;   // of a lone run
  for (const mqb::prefill::Part& p : chunk.parts) {
    const mqb::prefill::Run& run = runs_[p.run];
    if (p.pos != 0 || p.rows != run.ids.size()) throw std::logic_error("d1: a run lies in one chunk, from its first row on");
    std::ranges::copy(run.ids, ids + p.row0);
    const std::vector<uint32_t> sees = set_spans(run.sets, p.rows);
    for (size_t i = 0; i < sees.size(); ++i) span[size_t(p.row0) * 2 + i] = sees[i] + p.row0;
    state = run.sets.empty() ? p.rows : uint32_t(std::ranges::find_if(run.sets, [](int32_t n) { return n >= 0; }) - run.sets.begin());
    for (uint32_t r = p.row0; segs && r < p.row0 + p.rows; ++r) {
      const uint32_t row[4] = {p.row0, p.row0 + p.rows, p.row0 + state, 0};
      std::ranges::copy(row, seg + size_t(r) * 4);
    }
  }
  cx_->copy(ids_->ptr(), ids, size_t(C) * 4);
  cx_->copy(span_->ptr(), span, size_t(C) * 8);
  if (segs) cx_->copy(seg_->ptr(), seg, size_t(C) * 16);
  auto* ctrl = ctrl_->as<mqb::blocks::Control>();   // one chunk is in flight at a time
  ctrl->pos = 0;
  ctrl->n_active = C;

  auto go = [&](const std::string& v, const char* e, uint32_t gx, uint32_t gy, uint32_t gz,
                std::initializer_list<mqb::prefill::KernelArg> args) { cx_->launch(kc_(v, e), gx, gy, gz, args); };
  // a SEGS build's launch: `args`, then the row table
  auto go_seg = [&](const std::string& v, const char* e, uint32_t gx, uint32_t gy, uint32_t gz,
                    std::initializer_list<mqb::prefill::KernelArg> args) {
    std::vector<mqb::prefill::KernelArg> a(args);
    if (segs) a.push_back(PtrArg(seg_->ptr()));
    cx_->launch(kc_(v, e), gx, gy, gz, std::span<const mqb::prefill::KernelArg>(a));
  };
  auto norm = [&](const mqb::loader::Slot& w) {
    go(kernels::residual::window_norm_variant(), "residual_step_window_norm", kernels::window_text::kNormW, C, 1,
       {PtrArg(sumsq_r_->ptr()), PtrArg(resid_->ptr()), PtrArg(w.ptr()), PtrArg(x_->ptr())});
  };
  // the fused norms below 1024 rows with 4 sub-groups a 1024-block (more lanes a row), from 1024 rows 1
  const unsigned hsg = C < 1024 ? 4 : 1;
  // W8A8: in_proj, q||k||v||gate, out / o_proj and w2 stored as bf16 for the conv, the attention prep and the sandwich
  // (half the bytes written and read; the same words those readers made of the fp32 sums)
  const bool b16 = w8a8_;
  // part [C][H] -> a, Σa²; resid += post_norm(a); x = next(resid) in one launch - W8A8 with a linear after: x's rows
  // rotated and quantised into xq_ / xs_
  auto sandwich = [&](const mqb::loader::Slot& post, const mqb::loader::Slot& next, bool quant) {
    if (quant)
      go(kernels::residual::window_norm_quant_variant(true, hsg), "residual_prompt_sandwich_norm_quant", 1, C, 1,
         {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(post.ptr()), PtrArg(next.ptr()),
          PtrArg(signs(H)), PtrArg(xq_->ptr()), PtrArg(xs_->ptr())});
    else
      go(kernels::residual::sandwich_norm_variant(hsg, b16), "residual_prompt_sandwich_norm", 1, C, 1,
         {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(post.ptr()), PtrArg(next.ptr()), PtrArg(x_->ptr())});
  };
  const l0::Mem* xin = w8a8_ ? nullptr : x_.get();   // a norm's output as a linear reads it

  go(kernels::embedding::window_embed_variant(), "embedding_prompt", 1, C, 1,
     {PtrArg(ids_->ptr()), PtrArg(w_.embed.ptr()), PtrArg(resid_->ptr()), arg_val(C)});
  for (const mqb::prefill::Part& p : chunk.parts)   // a file's rows over the embedding of theirs
    mqb::media_tower::rows_in(files_.at(p.request).get(), p.pos, p.rows, H,
                   [&](uint32_t at, uint32_t rows, std::span<const uint16_t> bf16) {
                     uint16_t* const from = stage<uint16_t>(bf16.size());
                     std::ranges::copy(bf16, from);
                     cx_->copy(resid_->as<uint16_t>() + size_t(p.row0 + at) * H, from, size_t(rows) * H * 2);
                   });
  if (w8a8_) {
    go(kernels::residual::window_norm_quant_variant(false, hsg), "residual_prompt_fold_norm_quant", 1, C, 1,
       {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(w_.layers[0].norm_op.ptr()), PtrArg(signs(H)),
        PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), arg_val(M)});
  } else {
    go(kernels::residual::window_fold_variant(false), "residual_prompt_fold", G, C, 1,
       {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(sumsq_r_->ptr()), arg_val(M)});
    norm(w_.layers[0].norm_op);
  }
  for (size_t l = 0; l < layers_.size(); ++l) {
    const Layer& L = layers_[l];
    const LayerWeights& W = w_.layers[l];
    const model::Lfm3Layer kind = d_.kinds[l];
    cx_->layer(uint32_t(l));
    if (kind == model::Lfm3Layer::Conv) {
      linear(L.mix_in, xin, C, *part_, false, b16);
      // W8A8: out_proj's operand rotated and quantised by the conv itself, 4 sub-groups a block below 8k rows (the taps
      // tap-major and the hardware bf16 convert)
      if (w8a8_)
        go_seg(kernels::residual::short_conv_quant_variant(C < 8192 ? 4 : 1, segs), "residual_short_conv_quant", 1, C, 1,
           {PtrArg(part_->ptr()), PtrArg(W.conv_taps.ptr()), PtrArg(signs(H)), PtrArg(xq_->ptr()),
            PtrArg(xs_->ptr())});
      else
        go_seg(kernels::residual::short_conv_variant(b16, segs), "residual_short_conv",
            H / kernels::window_text::kConvWg, C, 1,
           {PtrArg(part_->ptr()), PtrArg(W.conv_taps.ptr()), PtrArg(y_->ptr()), arg_val(C)});
    } else {
      const bool sliding = kind == model::Lfm3Layer::Sliding;
      linear(L.mix_in, xin, C, *part_, false, b16);
      // one sub-group a head, q out as bf16
      go_seg(kernels::residual::window_prep_variant(b16, segs), "residual_step_window_prep", 1, C, 1,
         {PtrArg(ctrl_->ptr()), PtrArg(part_->ptr()), PtrArg(W.qk_norm.ptr()),
          PtrArg((sliding ? w_.rope_sliding : w_.rope_full).ptr()), PtrArg(aq_->ptr()), PtrArg(k_->ptr()),
          PtrArg(v_->ptr()), PtrArg(gate_->ptr())});
      // the query in the lane, 16 rows a sub-group, faster than the 8-row form; bf16's window keeps the 8-row
      // form, whose sum order is closer to fp32 there
      const bool qlane = !sliding || w8a8_;
      const uint32_t rpw = qlane ? kernels::window_text::kSetRpw : kernels::window_text::kRpw;
      go_seg(!sliding ? kernels::attention::window_flash_set_variant(false, segs)
             : w8a8_  ? kernels::attention::window_flash_rows_variant(segs)
                      : kernels::attention::window_flash_variant(true, segs),
             "attention_prompt_window", (C + rpw - 1) / rpw,
         d_.kv_heads, d_.q_heads / d_.kv_heads / kernels::window_text::kHpw,
         {PtrArg(aq_->ptr()), PtrArg(k_->ptr()), PtrArg(v_->ptr()), PtrArg(y_->ptr()), arg_val(0u), arg_val(C),
          arg_val(segs ? 0u : state), PtrArg(span_->ptr()), PtrArg(gate_->ptr())});
    }
    linear(L.mix_out, w8a8_ && kind == model::Lfm3Layer::Conv ? nullptr : y_.get(), C, *part_, false, b16);
    sandwich(W.norm_post_op, W.norm_ffn, w8a8_);
    linear(L.w13, xin, C, *h_, true);
    linear(L.w2, h_.get(), C, *part_, false, b16);
    const bool last = l + 1 == layers_.size();
    sandwich(W.norm_post_ffn, last ? w_.final_norm : w_.layers[l + 1].norm_op, w8a8_ && !last);   // the head: bf16
  }
  return false;
}

// Behind the chunk's layers: the hidden rows as they lie in x, and the head over the rows asked, kHeadRows a launch -
// their rows gathered (the embedding's gather over x: a row index is below kRunRows, inside its bound of the
// vocabulary), the ids asked likewise with their embedding rows, and the GEMM over those alone: each logit is the whole
// head's, its column's sums in the same order.
mqb::prefill::PromptUnits::ReadOut Card::read(const mqb::prefill::Chunk&, const mqb::prefill::Part& part, const mqb::prefill::Reads& reads) {
  const uint32_t H = d_.hidden;
  cx_->layer(l0::Launches::kNone);
  ReadOut out;
  if (!reads.hidden.empty()) {
    uint16_t* const to = stage<uint16_t>(reads.hidden.size() * H);
    for (size_t j = 0; j < reads.hidden.size(); ++j)
      cx_->copy(to + j * H, x_->as<uint16_t>() + size_t(part.row0 + reads.hidden[j]) * H, size_t(H) * 2);
    out.hidden = to;
  }
  if (reads.prefix != 0) {
    uint16_t* const to = stage<uint16_t>(size_t(reads.prefix) * H);
    cx_->copy(to, x_->as<uint16_t>() + size_t(part.row0) * H, size_t(reads.prefix) * H * 2);
    out.prefix = to;
  }
  if (reads.head.empty()) return out;
  heads_.push_back(std::make_unique<Head>());
  Head& head = *heads_.back();
  for (size_t j0 = 0; j0 < reads.head.size(); j0 += kHeadRows) {
    const uint32_t nh = uint32_t(std::min<size_t>(kHeadRows, reads.head.size() - j0));
    const auto asks = [&](size_t j) {
      return reads.head_ids.empty() ? std::span<const uint32_t>() : reads.head_ids[j0 + j];
    };
    bool whole = false;   // a row asks the whole vocabulary: the others read their columns of it
    std::vector<uint32_t> cols;
    for (uint32_t j = 0; j < nh; ++j) {
      whole = whole || asks(j).empty();
      cols.insert(cols.end(), asks(j).begin(), asks(j).end());
    }
    std::ranges::sort(cols);
    cols.erase(std::ranges::unique(cols).begin(), cols.end());
    const uint32_t N = whole ? d_.vocab : uint32_t(cols.size()), ldc = pad256(N);
    uint32_t* const idx = stage<uint32_t>(nh + (whole ? 0 : N));
    for (uint32_t j = 0; j < nh; ++j) idx[j] = part.row0 + reads.head[j0 + j];
    if (!whole) std::ranges::copy(cols, idx + nh);
    cx_->copy(head_idx_->ptr(), idx, (size_t(nh) + (whole ? 0 : N)) * 4);
    const auto gather = [&](const uint32_t* rows, const void* from, const l0::Mem& to, uint32_t n) {
      cx_->launch(kc_(kernels::embedding::window_embed_variant(), "embedding_prompt"), 1, n, 1,
                  {PtrArg(rows), PtrArg(from), PtrArg(to.ptr()), arg_val(n)});
    };
    gather(head_idx_->as<uint32_t>(), x_->ptr(), *head_x_, nh);
    if (!whole) gather(head_idx_->as<uint32_t>() + nh, w_.embed.ptr(), *head_w_, N);
    const GemmBatch gb{nh, H, N, 1, H, H, ldc, 0, 0, 0};
    mqb::prefill::gemm_l0(*cx_, kc_, gb, head_x_->as<uint16_t>(), whole ? w_.embed.as<uint16_t>() : head_w_->as<uint16_t>(),
                     logits_->as<float>(), true);
    float* const sums = stage<float>(size_t(nh) * ldc);
    cx_->copy(sums, logits_->ptr(), size_t(nh) * ldc * 4);
    head.batches.push_back({nh, ldc, sums});
    for (uint32_t j = 0; j < nh; ++j) {
      const std::span<const uint32_t> ids = asks(j);
      head.per_row.push_back(ids.empty() ? d_.vocab : uint32_t(ids.size()));
      for (const uint32_t id : ids)
        head.column.push_back(whole ? id : uint32_t(std::ranges::lower_bound(cols, id) - cols.begin()));
      for (uint32_t id = 0; ids.empty() && id < d_.vocab; ++id) head.column.push_back(id);
    }
  }
  head.logits.resize(head.column.size());
  out.logits = head.logits.data();
  return out;
}

// The walk has ended: the logits it left in host memory, rounded to bf16 in the order asked.
void Card::end(const mqb::prefill::Plan&, std::span<const uint32_t>) {
  for (const auto& head : heads_) {
    size_t at = 0, row = 0;
    for (const Head::Batch& b : head->batches)
      for (uint32_t j = 0; j < b.rows; ++j, ++row)
        for (uint32_t k = 0; k < head->per_row[row]; ++k, ++at)
          head->logits[at] = common::f32_to_bf16(b.sums[size_t(j) * b.ldc + head->column[at]]);
  }
}

}  // namespace model::d1
