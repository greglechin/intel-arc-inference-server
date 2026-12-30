#include "model/qwen4/record.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/experts/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/lists.h"
#include "kernels/residual/kernels.h"
#include "kernels/shapes.h"
#include "kernels/sparse_attention/kernels.h"
#include "l0/launches.h"
#include "model/qwen4/card.h"
#include "model/qwen4/expert_forms.h"
#include "model/qwen4/layout.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/blocks/control.h"
#include "mqb/blocks/embedding.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/sparse_attention.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/experts/host.h"
#include "mqb/fiber/tp_protocol.h"

namespace model::qwen4 {
namespace {

namespace tp = mqb::fiber::tp;
using kernels::residual::HcSrc;
using mqb::blocks::ArgList;
using mqb::blocks::Binding;
using mqb::blocks::Control;
using mqb::blocks::Matrix;
using mqb::blocks::StepLinear;
using Landing = CardSeat::Landing;

static_assert(kRouteWords == kernels::experts::route::kWords, "the route row's width moved");
static_assert(kListMax == kernels::sparse_attention::kListMax && kListRow == kernels::sparse_attention::kListRow &&
    kCountWord == kernels::sparse_attention::kCountWord,
              "the selection row moved (model/qwen4/sizes.h and kernels/sparse_attention/kernels.h)");
static_assert(kAttnTgt == kernels::sparse_attention::kAttnTgt && kAttnPart == kernels::sparse_attention::kAttnPart &&
    kIdxTail == kernels::sparse_attention::kTailSlots &&
                  kPleRing == kernels::embedding::kPleRing && kPleConsts == kernels::embedding::kPleConsts,
              "the attention's slices, the indexer's or the n-gram layer's rings moved");
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4 &&
                  offsetof(Control, out_token) == kernels::ctrl_index::kOutToken * 4 &&
                  offsetof(Control, gdn_pend) == kernels::ctrl_index::kGdnPend * 4,
              "Control and the kernels' indices into it disagree");
static_assert(kVerifyRows == kernels::kMtpVerifyRows, "the verify rows moved (sizes and kernels)");


// The rows a launch runs over: the list's, one request's among them, or every request's in one launch.
struct Rows {
  Qwen4ExpBuffers* b = nullptr;   // whose scratch it works on
  Card::Request* q = nullptr;         // the request; null: a row stage's own rows, which are several requests'
  uint32_t build = 0;                 // the rows its binary is built for
  uint32_t n = 0;                     // ... it runs over
  uint32_t r0 = 0;                    // the first one's place in the list
  bool wide = false;                  // in the form that writes no ring slot
  bool runs = false;                  // every request's: the launch takes the further requests' buffers as well
};

class Walk {
 public:
  // `width`: the rows whose landings the list crosses through.
  Walk(Card& card, l0::CmdList& into, const Rows& all, uint32_t width)
      : card_(card), part_(card.part()), d_(card.one()), c_(card.desc()), sh_(kernels::shapes(d_)), split_(card.cards() > 1),
        list_(into), all_(all), M_(all.build), reach_(card.model().max_len) {
    if (!split_) return;
    const uint32_t i = card.crossings().at(width);
    mixers_ = &card.landing(2 * i);
    experts_ = &card.landing(2 * i + 1);
  }
  Walk& requests(std::vector<Rows> runs) {
    runs_ = std::move(runs);
    several_ = all_;
    several_.runs = true;
    several_.q = runs_[0].q;
    several_.n = runs_.back().r0 + runs_.back().n;
    several_.wide = false;
    return *this;
  }
  void tree() { tree_ = true; }
  void taps() { taps_ = card_.has_taps(); }
  void host_experts(const mqb::experts::Host& h) { host_ = &h; }
  void reach(uint32_t positions) { reach_ = std::min(positions, card_.model().max_len); }

  // `head`: the drafting layer's keys and values of the rows behind the step.
  uint32_t step(bool head) {
    mqb::blocks::Embedding::step(binary(), launch(), kernels::embedding::embed_variant(M_, sh_), words(all_), table(),
        all_.b->x.ptr(), M_);
    pending_ = HcSrc::Embed;
    for (uint32_t l = part_.first; l < part_.end; ++l) {
      layer_ = l;
      list_.layer(l);
      layer(part_.layer(l));
      made_ = int(l);
    }
    list_.layer(l0::Launches::kNone);
    residual(part_.final_mixer, false);
    logits(all_.b->logits.ptr());
    best(all_.b->logits.ptr());
    if (head) head_keys();
    return reach_ >= card_.model().max_len ? UINT32_MAX : reach_;
  }

  // The rows a request kept of its last step into the delta nets' states: their step over no row of its own.
  void settle() {
    for (layer_ = part_.first; layer_ < part_.end; ++layer_)
      if (!d_.is_qsa(layer_)) delta_step(part_.layer(layer_));
  }

  // The slots of the kept rows in the rings a wide form does not write: the indexer's tails from its rows, the n-gram
  // layer's, and the drafting layer's tail from its keys' pass.
  void rings() {
    Qwen4ExpBuffers& b = *all_.b;
    Card::Request& q = *all_.q;
    const std::string qsa = kernels::sparse_attention::wide_qsa_variant(b.rows, sh_), ple =
        kernels::embedding::wide_ple_variant(b.rows, sh_);
    const auto tail = [&](const void* words, const void* idx, void* ring) {
      go({qsa, "sparse_attention_select_ring", d_.idx_dim, 1, kernels::sparse_attention::kTailSlots}, words, idx, ring);
    };
    void* const words = q.ring_control.card;
    side_by_side([&] {   // each launch writes a ring of its own
      for (uint32_t l = part_.first; l < part_.end; ++l) {
        if (d_.is_qsa(l)) tail(words, b.wide_idx_layer(l), b.tail_layer(l));
        if (l == d_.ple_layer)
          go({ple, "embedding_ngram_prompt_ring", kernels::embedding::kPfPleWg,
              d_.hc_n() / kernels::embedding::kPfPleWg, kPleRing}, words, b.ple_gn->ptr(),
             static_cast<uint8_t*>(words) + offsetof(Control, wide_cur), b.ple_conv_ring(), b.ple_ids_ring());
      }
      if (q.head) tail(q.head_ring_control->card, b.idx_f32.ptr(), q.head->idx_tail.ptr());
    });
  }

  // Step `i` of a draft. Its input is the hidden row before the id's: the last verify's, then what the step before left in
  // H. The first step selects the blocks its layer attends, the others attend the same. Over several requests the products
  // take all rows at once, and each request's attention runs on its own buffers, the same launch of all requests side by
  // side. Each request's H goes there and back, since one may leave the draft between two steps.
  void draft(uint32_t i) {
    head_ = draft_ = true;
    Qwen4ExpBuffers& b = *all_.b;
    const bool one = runs_.empty();
    const size_t vocab = size_t(c_.vocab) * 4;
    void* const room = one ? at(part_.mtp ? all_.q->head->logits : b.logits, i * vocab) : b.logits.ptr();
    if (!part_.mtp) {   // the layer lies on another card: its rows, then this card's share of the vocabulary
      list_.wait_event(drafted());
      list_.copy(b.x.ptr(), card_.landing(card_.crossings().head_at()).in.back(), size_t(M_) * d_.hidden * 2);
      logits(room);
      return draft_ids(room);
    }
    const Q4Layer& L = *part_.mtp;
    const size_t hb = size_t(d_.hc_n()) * 2, qb = size_t(L.qsa_qkvg.N) * 4, ib = size_t(d_.idx_n()) * 4,
                 ob = size_t(d_.q_n()) * 2;
    const auto before = [&](const Rows& p) -> void* { return i == 0 ? p.q->head->hh_row(0) : p.b->H.ptr(); };
    if (!one) side_by_side([&] { each_request([&](const Rows& p) { list_.copy(at(b.H, p.r0 * hb), before(p), hb); }); });
    fuse(one ? before(all_) : b.H.ptr());
    residual(L.hc_attn, true);
    const uint32_t slices = attention_products(L, b.idx_f32.ptr());
    const auto beside = [&](auto fn) { side_by_side([&] { each_request(fn); }); };
    beside([&](const Rows& p) {
      write_cache(L, p, slices, at(b.partials, p.r0 * qb));
      index(L, p, at(b.idx_f32, p.r0 * ib));
    });
    if (i == 0) {
      const auto to = [&](const Rows& p) { return room_of(p, p.q->head->list.ptr(), p.q->head->diag.ptr()); };
      beside([&](const Rows& p) {
        const mqb::blocks::SparseRoom r = to(p);
        sparse(p, r.stride).score(binary(), launch(), words(p), {cache(p).keys}, r, behind_sparse(p));
      });
      beside([&](const Rows& p) {
        const mqb::blocks::SparseRoom r = to(p);
        sparse(p, r.stride).candidates(binary(), launch(), words(p), r, behind_sparse(p));
      });
      beside([&](const Rows& p) {
        const mqb::blocks::SparseRoom r = to(p);
        sparse(p, r.stride).chosen(binary(), launch(), words(p), r, behind_sparse(p));
      });
    }
    beside([&](const Rows& p) {
      sparse(p, 0).sums(binary(), launch(), words(p), p.b->attn_q.ptr(), cache(p).rows, p.q->head->list.ptr(),
                        p.b->attn_part.ptr(), behind_sparse(p));
    });
    beside([&](const Rows& p) {
      sparse(p, 0).folded(binary(), launch(), words(p), p.b->attn_gate.ptr(), p.q->head->list.ptr(), p.b->attn_part.ptr(),
                          at(b.attn_out, p.r0 * ob), behind_sparse(p));
    });
    side_by_side([&] {   // the output product is built for up to 4 rows
      StepLinear{.w = weight(L.qsa_o, Q4LinearId::QsaO), .at_once = kVerifyRows}
          .record(binary(), launch(), M_, b.attn_out.ptr(), b.partials.ptr());
    });
    pending_ = HcSrc::Slices;
    slices_ = 1;
    residual(L.hc_mlp, true);
    if (d_.dense()) dense(L);
    else experts(L, one ? at(all_.q->head->routes, size_t(i) * kRouteWords * 4) : b.routes.ptr());
    residual(part_.mtp_mixer, false);
    if (split_) {   // x is the step's normed rows: the other cards' shares of the head read them
      for (void* to : card_.landing(card_.crossings().head_at()).out) list_.copy(to, b.x.ptr(), size_t(M_) * d_.hidden * 2);
      list_.barrier_signal(drafted());
    }
    if (!one) side_by_side([&] { each_request([&](const Rows& p) { list_.copy(p.b->H.ptr(), at(b.H, p.r0 * hb), hb); }); });
    logits(room);
    draft_ids(room);
  }

 private:
  // --- the launches ------------------------------------------------------------------------------------------------
  // The int8 experts' binaries are the int4 names' _X8 builds.
  l0::Kernel& kernel(const std::string& name, const char* entry) {
    flush();
    return card_.kernels()(d_.forms.int8() ? kernels::experts::x8_variant(name) : name, entry);
  }
  struct Binaries {
    Walk& walk;
    l0::Kernel& operator()(const std::string& name, const char* entry) const { return walk.kernel(name, entry); }
  };
  Binaries binary() { return {*this}; }
  mqb::blocks::Launch launch() const { return {list_}; }
  template <class... Args>
  void go(const Binding& b, const Args&... args) {
    mqb::blocks::run(binary(), launch(), b, args...);
  }
  void go(const Binding& b, const ArgList& args) { mqb::blocks::run_list(binary(), launch(), b, args.all()); }

  // Launches that read nothing the others write and write nothing the others touch.
  template <class F>
  void side_by_side(F fn) {
    flush();
    list_.group(fn);
  }
  // `fn` for each request's rows, a request after the other or (`each_beside`) side by side.
  template <class F>
  void each_request(F fn) {
    if (runs_.empty()) return fn(all_);
    for (const Rows& p : runs_) fn(p);
  }
  template <class F>
  void each_beside(F fn) {
    if (runs_.empty()) return fn(all_);
    side_by_side([&] { each_request(fn); });
  }

  // The launch that leaves what is pending, held back at the rows where its build with the next combine in it is faster
  // (kernels/residual/hyper_tail.h: one launch fewer, the same bits): called with that combine's norm weights it binds
  // that build, with null its own. Whatever else is launched first sends it on as it is.
  void hold(std::function<void(const void*)> last) {
    held_ = std::move(last);
    if (M_ != sh_.hc_tail_rows) flush();
  }
  void flush() {
    if (held_) std::exchange(held_, nullptr)(nullptr);
  }
  void combine_behind(ArgList& a, const void* norm) const {
    a.ptr(words(all_)).ptr(all_.b->H.ptr()).ptr(all_.b->inj.ptr()).ptr(norm).ptr(all_.b->xn.ptr());
  }

  // --- the rows ----------------------------------------------------------------------------------------------------
  // The words a launch over `p` reads: the request's, in the drafting layer that layer's own.
  void* words(const Rows& p) const {
    if (head_ && p.q) return p.q->head ? p.q->head->hctl.ptr() : p.q->draft_control->card;
    return p.q ? p.q->buffers.control.ptr() : p.b->control.ptr();
  }
  const void* table() const { return card_.copy().loaded.parts[0].embed.ptr(); }   // in host memory, for every card
  ze_event_handle_t drafted() const { return static_cast<ze_event_handle_t>(card_.event(0)); }
  std::string tree_form(const std::string& v) const { return tree_ ? v + kTree : v; }
  const void* tree_rows(const Rows& p) const { return card_.tree()->as<mqb::draft_tree::TreeRow>() + p.r0; }
  void* tree_keys(const Rows& p) const {
    return static_cast<uint8_t*>(card_.pool().tree_keys_layer(layer_)) + size_t(p.r0) * idx_key_slot_bytes(d_);
  }

  // What the launches over every request take behind their own arguments, which are the first request's: the further
  // ones', then where each one's rows lie (kernels/runs_table.h: byte z of two words, request z's first row and
  // its rows). The builds are for 4, 8 and 16; the places past the last request repeat the first one's.
  uint32_t places() const { return kernels::runs_build(uint32_t(runs_.size())); }
  template <class F>
  void further(ArgList& a, F of) const {
    for (uint32_t z = 1; z < places(); ++z) of(a, runs_[z < runs_.size() ? z : 0]);
  }
  void segments(ArgList& a) const {
    std::array<uint64_t, 2> first{}, rows{};
    for (uint32_t z = 0; z < runs_.size(); ++z) {
      first[z / 8] |= uint64_t(runs_[z].r0) << (8 * (z % 8));
      rows[z / 8] |= uint64_t(runs_[z].n) << (8 * (z % 8));
    }
    for (const std::array<uint64_t, 2>& w : {first, rows}) {
      if (places() == 16) a.num128(w);
      else if (places() == 8) a.num64(w[0]);
      else a.num(uint32_t(w[0]));
    }
  }
  std::string runs_form(const Rows& p, const std::string& v) const {
    return p.runs ? kernels::runs_variant(v, uint32_t(runs_.size())) : v;
  }

  // --- the products ------------------------------------------------------------------------------------------------
  // The card's halves for the model's layers; the drafting layer runs whole on its card.
  bool half() const { return split_ && !head_; }
  const Qwen4ExpDesc& heads() const { return half() ? c_ : d_; }
  Matrix weight(const Slot& s, Q4LinearId id) const { return mqb::blocks::matrix(s, heads().linear(id).shape.S); }
  // A card's halves take the row lists' kernel at every row count and the whole model's wherever they are built for the
  // rows, so that a row keeps its bits in every list; a draft step is a row a request and takes the one-row kernel, which
  // is built for up to 4.
  StepLinear integer(const Matrix& w, bool half) const {
    using Rule = StepLinear::Rule;
    const bool few = draft_ && M_ <= kVerifyRows;
    return {.w = w, .rule = half && (!draft_ || M_ > 1) ? Rule::Rows : split_ || few ? Rule::OneRow : Rule::Same};
  }
  // From 16 rows on, and where `grouped`, a bf16 product's rows run in groups on the grid's first dimension: every row's
  // bits are the ungrouped build's.
  static StepLinear bf16_rows(const Matrix& w, uint32_t rows, bool grouped = false) {
    StepLinear l{.w = w};
    if (grouped || rows == kWideRows || kernels::tp_deep_rows(rows)) l.groups = {kernels::linear::bf16_rowg_rows(w.N), "_RGS"};
    return l;
  }
  void bf16(const void* w, uint32_t K, uint32_t N, const void* x, void* out, uint32_t rows) {
    bf16_rows({.form = Matrix::Form::Bf16, .K = K, .N = N, .data = w}, rows).record(binary(), launch(), rows, x, out);
  }
  // Into the partial sums; returns their slices.
  uint32_t product(const Matrix& w, const void* x, const l0::Mem& out) {
    const StepLinear l = w.form == Matrix::Form::Bf16 ? bf16_rows(w, M_) : integer(w, half());
    l.record(binary(), launch(), M_, x, out.ptr());
    return l.slices(M_);
  }
  // A mixer's last product, or a dense model's: what the next combine folds. Among several cards the product sends its
  // partial sums into the other card's landing itself, and the sum of both, card 0's first, is one slice.
  void mixed(const Matrix& w, const void* x, const Landing* to) {
    l0::Mem& sums = all_.b->partials;
    pending_ = HcSrc::Slices;
    if (!to) {
      slices_ = product(w, x, sums);
      return;
    }
    slices_ = 1;
    const StepLinear l = integer(w, true);
    Binding b = l.bind(M_);
    b.binary = kernels::linear::tp_wide_out_variant(w.K, M_, sh_, w.layout);
    l.as(binary(), launch(), b, x, sums.ptr(), to->out[0], to->send_ctr);
    hold([this, to, buf = sums.ptr()](const void* norm) {
      const uint32_t rank = card_.rank(), chunks = kernels::cards::tp_fold_g(sh_);
      ArgList a;
      a.ptr(buf).ptr(to->in[0]);
      if (!norm) a.ptr(buf);
      a.ptr(to->take_ctr).ptr(to->state).num(tp::spin_rounds(norm ? tp::tail_wait(chunks) : tp::flag_wait(M_), to->limit));
      if (norm) combine_behind(a, norm);
      go(norm ? Binding{kernels::cards::tp_wide_sum_tail_variant(rank, M_, sh_), "cards_step_sum", kernels::residual::kHcTailWg, 1, M_}
              : Binding{kernels::cards::tp_wide_sum_variant(rank, M_, sh_), "cards_step_sum", kernels::cards::kTpWg, chunks, M_}, a);
    });
  }

  // --- the residual ------------------------------------------------------------------------------------------------
  // What is pending into H and, with `norm`, the normed rows of H into xn.
  void combine(const void* norm) {
    Qwen4ExpBuffers& b = *all_.b;
    const HcSrc from = std::exchange(pending_, HcSrc::None);
    if (held_ && norm) {
      std::exchange(held_, nullptr)(norm);
      return combined(from);
    }
    const void* const src = from == HcSrc::Embed    ? b.x.ptr()
                            : from == HcSrc::Slices ? b.partials.ptr()
                            : from == HcSrc::Y      ? b.y.ptr()
                                                    : b.H.ptr();
    // without a norm its weights are not read
    go({kernels::residual::hc_combine_norm_variant(M_, from, slices_, norm != nullptr, sh_), "residual_hyper_combine_norm", kernels::residual::kHcWg, d_.hc, M_},
       words(all_), b.H.ptr(), src, b.inj.ptr(), norm ? norm : b.partials.ptr(), b.xn.ptr());
    combined(from);
  }
  // H holds the last layer's output where its feed-forward part was pending: a drafter's tap of it.
  void combined(HcSrc from) {
    if (made_ < 0 || from != (d_.dense() ? HcSrc::Slices : HcSrc::Y)) return;
    if (taps_ && !kernels::drafter::taps_at_read(sh_)) tap(uint32_t(made_));
    made_ = -1;
  }
  // Layer l's row of the tapped layers: the mean of the four streams or, where the drafter reads the next layer's mixed
  // input, a copy of that.
  void tap(uint32_t l) {
    const std::vector<uint32_t>& layers = card_.model().tap_layers;
    const auto it = std::ranges::find(layers, l);
    if (it == layers.end()) return;
    const bool read = kernels::drafter::taps_at_read(sh_);
    go({kernels::drafter::tap_mean_variant(sh_, read ? 1 : 0), "drafter_tap_mean", kernels::drafter::kTapMeanWg, d_.hidden / kernels::drafter::kTapMeanWg, M_},
       read ? all_.b->x.ptr() : all_.b->H.ptr(), card_.step_taps().at(0, uint32_t(it - layers.begin())), M_,
       uint32_t(layers.size()) * d_.hidden);
  }
  // A gated residual's read: x and, with `inject`, the weights its block's output goes back with. At some row counts the
  // down product applies the up product's activation.
  void residual(const Slot& block, bool inject) {
    Qwen4ExpBuffers& b = *all_.b;
    const Q4HcOffsets o = q4_hc_offsets(d_, inject);
    const bool act = kernels::residual::up_mix_act(M_, inject, sh_);
    const uint32_t group = kernels::residual::hc_down_i8_mr(M_);
    combine(at(block, o.norm));
    go({kernels::residual::hc_down_i8_variant(M_, inject, act, sh_, group), "residual_hyper_down_i8", kernels::residual::hc_down_i8_wg(), o.down_n / 16,
        group ? M_ / group : 1}, at(block, o.down), b.xn.ptr(), b.down_f32.ptr());
    go({kernels::residual::hc_up_mix_variant(M_, inject, true, sh_, act), "residual_hyper_up_mix", kernels::residual::up_mix_wg(M_, sh_), d_.hidden / 16,
        kernels::residual::up_mix_groups(M_)}, words(all_), b.down_f32.ptr(), at(block, o.up), b.xn.ptr(), b.x.ptr(), b.inj.ptr());
  }

  void layer(const Q4Layer& L) {
    if (layer_ == d_.ple_layer) ngram(L);
    residual(L.hc_attn, true);
    if (taps_ && layer_ > 0 && kernels::drafter::taps_at_read(sh_)) tap(layer_ - 1);
    if (d_.is_qsa(layer_)) attention(L);
    else delta(L);
    residual(L.hc_mlp, true);
    if (d_.dense()) dense(L);
    else experts(L, at(all_.b->routes, all_.b->route_off(layer_)));
  }

  // A dense model's feed-forward part. Its crossing takes the experts' landing: a layer's two alternate.
  void dense(const Q4Layer& L) {
    Qwen4ExpBuffers& b = *all_.b;
    const Matrix gu = weight(L.mlp_gate_up, Q4LinearId::MlpGateUp);
    const uint32_t slices = product(gu, b.x.ptr(), b.partials);
    mqb::blocks::StepSilu{kernels::residual::dense_silu_variant(M_, gu.N / 2, slices), gu.N / 2}.record(binary(), launch(), b.partials.ptr(),
                                                                                       b.moe_h.ptr(), M_);
    mixed(weight(L.mlp_down, Q4LinearId::MlpDown), b.moe_h.ptr(), half() ? experts_ : nullptr);
  }

  // --- the n-gram layer --------------------------------------------------------------------------------------------
  // H, then each request's rows of the table, their key and value product, and each request's block on its rings: the
  // gate, the convolution into H and the rings' slots. One row has a block of one launch.
  void ngram(const Q4Layer& L) {
    Qwen4ExpBuffers& b = *all_.b;
    const Q4PleOffsets o = q4_ple_offsets(d_);
    const size_t er = size_t(d_.ple_e()) * 2, kr = size_t(d_.ple_kv_n()) * 4, hr = size_t(d_.hc_n()) * 2;
    combine(nullptr);
    each_beside([&](const Rows& p) { ngram_rows(p, at(b.ple_e, p.r0 * er)); });
    bf16(at(L.ple, o.kv), d_.ple_e(), d_.ple_kv_n(), b.ple_e.ptr(), b.ple_kv.ptr(), M_);
    const void* const w = at(L.ple, o.norm_key);
    const uint32_t groups = d_.hc_n() / kernels::embedding::kPfPleWg;
    const auto v = [&](const Rows& p) { return p.wide ? kernels::embedding::wide_ple_variant(p.build,
        sh_) : kernels::embedding::pf_ple_verify_variant(sh_); };
    each_beside([&](const Rows& p) {
      void *const kv = at(b.ple_kv, p.r0 * kr), *const H = at(b.H, p.r0 * hr);
      if (p.build == 1)
        return go({kernels::embedding::ple_block_variant(1, sh_), "embedding_ngram_step_block",
            kernels::embedding::kPleBlockWg, d_.hc}, words(p), H, kv, w,
                  p.b->ple_conv_ring());
      go({v(p), "embedding_ngram_prompt_gate", kernels::embedding::kPfPleWg, d_.hc, p.n}, words(p), kv, H, w,
          p.b->ple_gated->ptr(), p.b->ple_gn->ptr());
    });
    each_beside([&](const Rows& p) {
      if (p.build == 1) return;
      ArgList a;
      a.ptr(words(p)).ptr(p.b->ple_gated->ptr()).ptr(p.b->ple_gn->ptr()).ptr(p.b->ple_conv_ring()).ptr(w).ptr(at(b.H, p.r0 * hr));
      if (tree_) a.ptr(tree_rows(p));
      go({tree_form(v(p)), "embedding_ngram_prompt_conv", kernels::embedding::kPfPleWg, groups, p.n}, a);
    });
    each_beside([&](const Rows& p) {
      if (p.build == 1 || p.wide) return;
      go({v(p), "embedding_ngram_prompt_ring", kernels::embedding::kPfPleWg, groups, kPleRing}, words(p), p.b->ple_gn->ptr(),
         at(p.b->control, offsetof(Control, cur_token)), p.b->ple_conv_ring(), p.b->ple_ids_ring());
    });
  }
  // The table lies in host memory; where it stays on the drive the host reads the rows before the launch may run.
  void ngram_rows(const Rows& p, void* e) {
    const Q4LoadedModel& m = card_.copy().loaded;
    const Qwen4ExpBuffers& b = *p.b;
    const bool bf16_scales = m.ple.scale == Q4PleScale::Bf16, staged = b.ple_stage != nullptr;
    ArgList a;
    a.ptr(words(p)).ptr(b.ple_ids_ring()).ptr(card_.rank() == 1 ? m.ple_ptrs1->ptr() : m.ple.ptrs->ptr());
    a.ptr(b.ple_consts.ptr()).ptr(e).ptr(b.ple_ids.ptr());
    if (p.wide) a.ptr(at(b.control, offsetof(Control, wide_cur)));
    if (staged) a.ptr(b.ple_stage);
    if (tree_) a.ptr(tree_rows(p));
    if (staged && b.ple_ready) list_.wait_event(b.ple_ready);
    go({.binary = tree_form(p.wide ? kernels::embedding::pf_ple_gather_variant(bf16_scales, p.build, staged, sh_)
                                   : kernels::embedding::ple_gather_variant(p.build, bf16_scales, staged, sh_)),
        .entry = "embedding_ngram_step_gather", .lanes = d_.ple_dim, .x = d_.ple_heads, .y = p.n, .host = true}, a);
  }

  // --- the delta net -----------------------------------------------------------------------------------------------
  void delta(const Q4Layer& L) {
    Qwen4ExpBuffers& b = *all_.b;
    side_by_side([&] {
      product(weight(L.gdn_qkvz, Q4LinearId::GdnQkvz), b.x.ptr(), b.partials);
      // a||b's rows are padded: the tiles of the model's own columns alone
      const Matrix ab = mqb::blocks::matrix(L.gdn_ab);
      StepLinear l = bf16_rows(ab, M_, !split_ && ab.N == kernels::kAbN && kernels::linear::ab_rowg(M_));
      l.columns = 2 * d_.gdn_v_heads;
      l.record(binary(), launch(), M_, b.x.ptr(), b.ab.ptr());
    });
    delta_step(L);
    mqb::blocks::StepDeltaGate{split_ ? kernels::residual::tp_gated_head_shape_variant(M_, d_.gate_silu,
        sh_) : kernels::residual::gated_head_shape_variant(M_, sh_),
                               c_.gdn_v_heads}
        .record(binary(), launch(), b.partials.ptr(), b.gdn_o.ptr(), at(L.gdn_small, q4_gdn_small(c_).norm),
                b.attn_out.ptr(), M_);
    mixed(weight(L.gdn_out, Q4LinearId::GdnOut), b.attn_out.ptr(), mixers_);
  }
  // First the rows the request kept of its last step go into the state, then the list's rows run from it and leave their
  // inputs as pending: the state holds no row that may be dropped. Every request's step is one launch, by a build of at
  // least 4 rows, which steps a request's own rows only.
  void delta_step(const Q4Layer& L) {
    const Rows& p = runs_.empty() ? all_ : runs_[0];
    const uint32_t l = layer_, n = std::max(1u, uint32_t(runs_.size()));
    const uint32_t rows = runs_.empty() ? M_ : std::max(kVerifyRows, std::ranges::max(runs_, {}, &Rows::build).build);
    ArgList a;
    a.ptr(p.b->gdn_pend_layer(l));
    if (!runs_.empty()) {
      further(a, [&](ArgList& to, const Rows& r) {
        to.ptr(words(r)).ptr(r.b->conv_ring_layer(l)).ptr(r.b->gdn_state_layer(l)).ptr(r.b->gdn_pend_layer(l));
      });
      segments(a);
    }
    if (tree_) a.ptr(card_.tree_states()->ptr()).ptr(tree_rows(all_));
    const std::string build = runs_.empty() ? split_ ? kernels::delta::tp_gdn_defer_variant(rows, sh_) : kernels::delta::gdn_defer_variant(rows, sh_)
                              : split_      ? kernels::delta::tp_gdn_defer_runs_variant(rows, n, sh_)
                                            : kernels::delta::gdn_defer_runs_variant(rows, n, sh_);
    // each card's columns of a||b behind those of the cards before it
    const float* const ab = all_.b->ab.as<float>() + (split_ ? tp_ab_col(c_, card_.rank()) : 0);
    mqb::blocks::StepDelta{tree_form(build), c_.gdn_v_heads,
                           runs_.empty() ? kernels::delta::kGdnDeferChunks : kernels::kGdnHd / kernels::delta::gdn_runs_cols(rows, n)}
        .record_runs(binary(), launch(), words(p), all_.b->partials.ptr(), ab, L.gdn_small.ptr(), p.b->conv_ring_layer(l),
                     p.b->gdn_state_layer(l), all_.b->gdn_o.ptr(), a.all(), n);
  }

  // --- the sparse attention ----------------------------------------------------------------------------------------
  // Where a layer's rows of `p`'s request lie: the keys and values and the blocks' keys are the pool's whole rows, which
  // several requests read through a table of pages each.
  struct Cache {
    mqb::blocks::CacheRows rows;
    void *tail, *keys;
  };
  Cache cache(const Rows& p) const {
    const bool int8 = d_.kv8;
    if (head_) {
      const Qwen4ExpMtpBuffers& h = *p.q->head;
      return {{h.k(), h.v(), int8 ? h.k_scale() : nullptr, int8 ? h.v_scale() : nullptr}, h.idx_tail.ptr(), h.keys()};
    }
    const Qwen4ExpBuffers& b = p.q->buffers;
    return {{b.k_layer(layer_), b.v_layer(layer_), int8 ? b.k_scale_layer(layer_) : nullptr,
             int8 ? b.v_scale_layer(layer_) : nullptr}, b.tail_layer(layer_), b.idx_keys_layer(layer_)};
  }
  const uint32_t* pages(const Rows& p) const { return p.q->buffers.pages; }
  // A binary that reads or writes through the table of pages.
  std::string paged(const Rows& p, const std::string& v) const { return pages(p) ? kernels::kv_paged(v) : v; }
  // What a launch over `p` takes of its requests behind its own arguments: every further one's words, with Pages the
  // tables of pages too, with Tails the indexer's tails as well.
  enum class Reads : uint8_t { Rows, Pages, Tails };
  void behind(ArgList& a, const Rows& p, Reads what) const {
    if (what != Reads::Rows && pages(p)) a.ptr(pages(p));
    if (!p.runs) return;
    further(a, [&](ArgList& to, const Rows& r) { to.ptr(words(r)); });
    if (what == Reads::Tails) further(a, [&](ArgList& to, const Rows& r) { to.ptr(cache(r).tail); });
    if (what != Reads::Rows) further(a, [&](ArgList& to, const Rows& r) { to.ptr(pages(r)); });
    segments(a);
  }

  // A request's rows of a verify over several are 1 to 4, so that one launch takes every request's, or 5 to 8, whose
  // indexer and selection run a request after the other. The indexer's rows of a wide form stay for its rings.
  void attention(const Q4Layer& L) {
    Qwen4ExpBuffers& b = *all_.b;
    const uint32_t i = d_.qsa_before(layer_);
    void* const idx = runs_.empty() && all_.wide ? b.wide_idx_layer(layer_) : b.idx_f32.ptr();
    void *const list = at(b.list, b.list_off(i)), *const diag = at(b.diag, b.diag_off(i));
    const uint32_t slices = attention_products(L, idx);
    const Rows& p = runs_.empty() ? all_ : several_;
    if (std::ranges::none_of(runs_, &Rows::wide)) {
      keys(L, p, slices, idx);
      select(p, list, diag);
    } else {
      write_cache(L, p, slices, b.partials.ptr());
      const size_t row = size_t(d_.idx_n()) * 4;
      for (const Rows& r : runs_) {
        void* own = at(b.idx_f32, r.r0 * row);
        if (r.wide) {
          void* const kept = r.b->wide_idx_layer(layer_);
          list_.copy(kept, std::exchange(own, kept), r.n * row);
        }
        index(L, r, own);
        select(r, static_cast<uint8_t*>(list) + size_t(r.r0) * kListRow * 4, static_cast<uint8_t*>(diag) + size_t(r.r0) * 8);
      }
    }
    attend(p, list);
    mixed(weight(L.qsa_o, Q4LinearId::QsaO), b.attn_out.ptr(), mixers_);
  }
  // q||gate||k||v into the partial sums and the indexer's rows into `idx`; returns the sums' slices.
  uint32_t attention_products(const Q4Layer& L, void* idx) {
    Qwen4ExpBuffers& b = *all_.b;
    uint32_t slices = 0;
    side_by_side([&] {
      slices = product(weight(L.qsa_qkvg, Q4LinearId::QsaQkvg), b.x.ptr(), b.partials);
      bf16(L.qsa_idx.ptr(), L.qsa_idx.K, L.qsa_idx.N, b.x.ptr(), idx, M_);
    });
    return slices;
  }
  void keys(const Q4Layer& L, const Rows& p, uint32_t slices, const void* idx) {
    side_by_side([&] {
      write_cache(L, p, slices, p.b->partials.ptr());
      index(L, p, idx);
    });
  }
  const void* rope() const { return all_.b->rope(part_.rope); }
  // The binary of the queries, the gate and the cache's rows over `p`, from products in `slices`.
  std::string writer(const Rows& p, uint32_t slices) const {
    const std::string v = half() ? kernels::attention::tp_attn_prep_variant(p.build,
        sh_) : kernels::attention::attn_prep_shape_variant(p.build, slices, sh_);
    return tree_form(paged(p, runs_form(p, d_.kv8 ? kernels::kv8_variant(v) : v)));
  }
  // The queries normed and rotated, the gate, the keys and values into the cache; `products`: the rows' sums.
  void write_cache(const Q4Layer& L, const Rows& p, uint32_t slices, const void* products) {
    ArgList a;
    behind(a, p, Reads::Pages);
    if (tree_) a.ptr(tree_rows(p));
    mqb::blocks::AttentionWriter{.binary = writer(p, slices),
                                 .groups = heads().q_heads + heads().kv_heads, .lanes = 256}
        .record(binary(), launch(), words(p), products, L.qsa_small.ptr(), rope(), p.b->attn_q.ptr(),
                p.b->attn_gate.ptr(), cache(p).rows, nullptr, a.all(), p.n);
  }
  std::string indexer(const Rows& p) const {
    return tree_form(paged(p, runs_form(p, p.wide ? kernels::sparse_attention::wide_qsa_variant(p.build,
        sh_) : kernels::sparse_attention::qsa_variant(p.build, false, sh_))));
  }
  // The index's launches and the read's over `p`; the scores cover the blocks of the positions the list holds for.
  mqb::blocks::SparseAttention sparse(const Rows& p, uint32_t stride) const {
    const std::string v = indexer(p), one = half() ? kernels::sparse_attention::tp_qsa_attn_variant(p.build,
        sh_) : kernels::sparse_attention::qsa_attn_variant(p.build, sh_),
                      read = paged(p, runs_form(p, d_.kv8 ? kernels::list_kv8_variant(one) : one));
    const uint32_t groups = reach_ < card_.model().max_len ?
        kernels::sparse_attention::score_groups(reach_) : (stride +
            kernels::sparse_attention::kScoreWg - 1) / kernels::sparse_attention::kScoreWg;
    return {.select = {.prep = {v, "sparse_attention_select_prep", d_.idx_dim, d_.idx_heads + 1, p.n},
                       .score = {v, "sparse_attention_select_score", kernels::sparse_attention::kScoreWg, groups,
                           p.wide ? kernels::sparse_attention::pf_score_groups(p.build) : p.n},
                       .cand = {v, "sparse_attention_select_cand", kernels::sparse_attention::kSelectWg,
                           kernels::sparse_attention::kSelG, p.n},
                       .pick = {v, "sparse_attention_select_from_cand", kernels::sparse_attention::kSelectWg, 1, p.n}},
            .read = {read, "sparse_attention_step", kernels::sparse_attention::kAttnWg, heads().kv_heads,
                kernels::sparse_attention::kAttnTgt, p.n},
            .fold = {read, "sparse_attention_step_reduce", kernels::sparse_attention::kAttnWg, heads().q_heads, p.n}};
  }
  // The rows of scores: a request that may outgrow its first pages takes the pool's, in a draft step, whose requests score
  // side by side, its own row of them.
  mqb::blocks::SparseRoom room_of(const Rows& p, void* list = nullptr, void* diag = nullptr) const {
    const uint32_t max_len = card_.model().max_len, held = first_len(c_, max_len), blocks = max_len / d_.idx_compress;
    const bool own = c_.pool_long == 0;
    mqb::blocks::SparseRoom r{.q = p.b->idx_q.ptr(), .scores = own ? p.b->scores.ptr() : card_.pool().scores.ptr(),
                              .stride = (reach_ <= held ? held : max_len) / d_.idx_compress, .list = list, .diag = diag};
    auto* const scores = static_cast<uint8_t*>(r.scores);
    const size_t row = own || !draft_ ? 0 : p.r0;
    r.scores = scores + row * r.stride * 4;
    r.best = scores + ((own ? size_t(p.b->rows) * r.stride : size_t(c_.pool_long) * blocks) +
                       row * kernels::sparse_attention::kSelCandRow) * 4;
    return r;
  }
  mqb::blocks::SparseMore behind_sparse(const Rows& p) const {
    return [this, &p](mqb::blocks::SparsePart part, ArgList& a) {
      using Part = mqb::blocks::SparsePart;
      const bool select = part == Part::Select;
      behind(a, p, part == Part::Prep ? Reads::Tails : select || part == Part::Fold ? Reads::Rows : Reads::Pages);
      if (!tree_ || part == Part::Read || part == Part::Fold) return;
      if (!select) a.ptr(tree_keys(p));
      a.ptr(tree_rows(p));
    };
  }
  // The index's queries, the rows' raw keys into the tail and the key of each block they complete.
  void index(const Q4Layer& L, const Rows& p, const void* idx) {
    const Cache c = cache(p);
    const mqb::blocks::SparseRoom to = room_of(p);
    sparse(p, to.stride).prep(binary(), launch(), words(p), idx, L.qsa_small.ptr(), rope(), {c.keys, c.tail}, to, behind_sparse(p));
  }
  void select(const Rows& p, void* list, void* diag) {
    const mqb::blocks::SparseRoom r = room_of(p, list, diag);
    const mqb::blocks::SparseAttention s = sparse(p, r.stride);
    s.score(binary(), launch(), words(p), {cache(p).keys}, r, behind_sparse(p));
    s.choose(binary(), launch(), words(p), r, behind_sparse(p));
  }
  // The attention over each row's list, in slices and their fold with the gate.
  void attend(const Rows& p, const void* list) {
    sparse(p, 0).attend(binary(), launch(), words(p), p.b->attn_q.ptr(), p.b->attn_gate.ptr(), cache(p).rows, list,
                        p.b->attn_part.ptr(), p.b->attn_out.ptr(), behind_sparse(p));
  }

  // --- the experts -------------------------------------------------------------------------------------------------
  // A layer's experts over its rows, each row's routed ones and the shared one. The drafting layer's, whose shared expert
  // is bf16, are built for up to 4 rows: a draft over more requests takes them in parts, of its requests' rows alone.
  void experts(const Q4Layer& L, void* route) {
    product(weight(L.router, Q4LinearId::Router), all_.b->x.ptr(), all_.b->logits_r);
    const uint32_t rows = draft_ && !runs_.empty() ? several_.n : M_, most = draft_ ? kVerifyRows : M_;
    for (uint32_t r = 0; r < rows; r += most) experts(L, route, r, std::min(most, rows - r));
  }
  // ... over the `M` rows from row `r0` on.
  void experts(const Q4Layer& L, void* routes, uint32_t r0, uint32_t M) {
    using mqb::blocks::ExpertRows;
    Qwen4ExpBuffers& b = *all_.b;
    const size_t x_row = size_t(r0) * d_.hidden * 2;
    void* const route = static_cast<uint8_t*>(routes) + size_t(r0) * kRouteWords * 4;
    mqb::blocks::ExpertStep s;
    s.widths = expert_widths(heads(), half());
    s.weights = {.up = L.gate_up.ptr(), .down = L.down.ptr(), .shared_up = L.shared.ptr(),
                 .shared_down = at(L.shared, L.shared_down_offset), .table = L.expert_row,
                 .format = &expert_format(d_, head_ ? kQ4MtpLayer : layer_), .shared_format = head_ ? &bf16_expert() : nullptr};
    // Each distinct expert once for every row that chose it, from a plan at more rows or several requests'; one row too
    // where the lists' product sums as the rows' does. Not the drafting layer's, whose shared expert is bf16.
    const bool planned = !draft_ && (all_.wide || !runs_.empty());
    const bool once = !head_ && (M > 1 || kernels::experts::moe_union_one_row(sh_));
    s.rows = {.rows = M, .order = planned ? ExpertRows::Order::Planned : once ? ExpertRows::Order::Once : ExpertRows::Order::Each,
              .several = !runs_.empty(), .table = L.expert_row != nullptr};
    // the CPU computes experts of an int4 layer that lie in host memory, for the lists that are built for it
    s.rows.cpu = host_ && !head_ && s.weights.format->on_cpu(s.widths) && s.rows.table && (M == 1 || once) &&
                 host_->has(card_.rank(), layer_);
    if (s.rows.cpu) s.cpu = host_->channel(card_.rank(), M, layer_);
    // A plan goes into the best ids' scratch and the parts into the logits' room.
    s.room = {.route = route, .plan = b.argmax_part.ptr(), .inner = b.moe_h.ptr(),
              .parts = planned ? b.logits.ptr() : half() ? card_.landing(1).own : nullptr,
              .turned = at(b.moe_h, x_rot_offset(c_, b.rows))};
    s.in = at(b.x, x_row);
    s.out = at(b.y, x_row);
    s.cut = static_cast<uint8_t*>(words(all_)) + offsetof(Control, cut_rows);
    mqb::blocks::ExpertMail sums, inner;
    if (half()) {
      sums = mail(*experts_, tp::Wait::Pair);
      s.sums = &sums;
      if (card_.crossings().rotation) {
        inner = mail(card_.landing(card_.crossings().rotation_at()), tp::Wait::Rotation);
        s.inner = &inner;
      }
    }
    mqb::blocks::ListRecorder into(list_, card_.kernels());
    mqb::blocks::ExpertLayer::step(
        s, {.bind = {kernels::experts::route_variant(M, sh_, s.rows.cpu), "experts_step_table_route", kernels::experts::route_lanes(sh_), 1, M},
            .logits = at(b.logits_r, size_t(r0) * L.router.N * 4)},
        into, [&](const Binding& last, const ArgList& first) {
          if (planned) return hold([this, last, first, half = half()](const void* norm) { sum(last, first, half, norm); });
          if (half()) return sum(last, first, true, nullptr);
          go(last, first);
        });
    pending_ = HcSrc::Y;
  }
  mqb::blocks::ExpertMail mail(const Landing& box, tp::Wait wait) const {
    return {box.out[0], box.in[0], experts_->state, tp::spin_rounds(wait, experts_->limit), card_.rank()};
  }
  // The parts' sums a row, on two cards both cards' parts, card 0's first, rounded once; with `norm` the next combine
  // folded in.
  void sum(Binding last, ArgList a, bool half, const void* norm) {
    if (norm) {
      last = {half ? kernels::experts::tp_wide_moe_tail_variant(M_, sh_) : kernels::experts::wide_moe_tail_variant(M_, sh_), last.entry, kernels::residual::kHcTailWg, 1, M_};
      combine_behind(a, norm);
    } else {
      a.ptr(all_.b->y.ptr());
    }
    go(last, a);
  }
  // --- the head ----------------------------------------------------------------------------------------------------
  void logits(void* to) {
    integer(mqb::blocks::matrix(part_.lm_head), split_).record(binary(), launch(), M_, all_.b->x.ptr(), to);
  }
  mqb::blocks::BestId best_id(uint32_t rows, uint32_t last) const {
    return mqb::blocks::BestId::of(rows, last, c_.vocab, c_.vocab_used, split_, card_.rank());
  }
  // The rows' best ids into each request's words. Those of several take the second stage of 8 rows, whose ids lie where a
  // request's own lists leave them.
  void best(const void* logits) {
    const mqb::blocks::BestId id = best_id(M_, runs_.empty() ? M_ : kDfRows);
    id.parts(binary(), launch(), logits, all_.b->argmax_part.ptr(), M_);
    each_beside([&](const Rows& p) { id.pick(binary(), launch(), words(p), at(all_.b->argmax_part, p.r0 * id.part_row())); });
  }
  void best_of(const Rows& p, const void* logits) {
    void* const parts = p.b->argmax_part.ptr();
    const mqb::blocks::BestId id = best_id(1, 1);
    id.parts(binary(), launch(), logits, parts, 1);
    id.pick(binary(), launch(), words(p), parts);
    mqb::blocks::DraftOdds::of(c_.vocab, c_.vocab_used).record(binary(), launch(), logits, parts, words(p));
  }
  // A draft step's rows of `logits`: each request's best id and how sure that is, into its words.
  void draft_ids(const void* logits) {
    if (runs_.empty()) return best_of(all_, logits);
    l0::Mem& parts = all_.b->argmax_part;
    const mqb::blocks::BestId id = best_id(M_, 1);
    const mqb::blocks::DraftOdds odds = mqb::blocks::DraftOdds::of(c_.vocab, c_.vocab_used);
    const auto row = [&](const Rows& p) { return static_cast<const uint8_t*>(logits) + size_t(p.r0) * c_.vocab * 4; };
    id.parts(binary(), launch(), logits, parts.ptr(), M_);
    side_by_side([&] {
      each_request([&](const Rows& p) {
        id.pick(binary(), launch(), words(p), at(parts, p.r0 * id.part_row()));
        odds.chunks(binary(), launch(), row(p), p.b->argmax_part.ptr());
      });
    });
    side_by_side([&] {
      each_request([&](const Rows& p) { odds.fold(binary(), launch(), p.b->argmax_part.ptr(), words(p)); });
    });
  }

  // --- the drafting layer ------------------------------------------------------------------------------------------
  // Its input of `hidden` rows and the ids behind them: both normed, a product each, their sum into H. The hidden rows are
  // four streams. The rows of several requests pass through their stage's scratch, which nothing reads any more here.
  void fuse(const void* hidden) {
    Qwen4ExpBuffers& b = *all_.b;
    const bool one = runs_.empty();
    void *const xe = one ? all_.q->head->xe.ptr() : b.x.ptr(), *const xh = one ? all_.q->head->xh.ptr() : b.xn.ptr();
    void *const fe = one ? all_.q->head->fe.ptr() : b.attn_gate.ptr(), *const fh = one ? all_.q->head->fh.ptr() : b.partials.ptr();
    const Q4MtpFcOffsets o = q4_mtp_fc_offsets(d_);
    const Slot& fc = part_.mtp_fc;
    // past 16 rows the build that takes any number of them, its ids from the words of a list that wide
    const bool deep = M_ > kWideRows;
    const std::string v = kernels::drafter::mtp_variant(deep ? kernels::kPfC : M_, deep, sh_);
    ArgList a;
    a.ptr(words(all_)).ptr(hidden).ptr(table()).ptr(at(fc, o.norm_embedding)).ptr(at(fc, o.norm_hidden)).ptr(xe).ptr(xh);
    if (deep) a.ptr(static_cast<uint8_t*>(words(all_)) + offsetof(Control, deep_cur));
    go({v, "drafter_mtp_fuse_norm", kernels::drafter::kMtpWg, 1 + d_.hc, M_}, a);
    bf16(at(fc, o.fc_embedding), d_.hidden, d_.hidden, xe, fe, M_);
    // the streams of one request's few rows a row a launch, more rows in one launch of row groups: the same bits
    const Matrix streams{.form = Matrix::Form::Bf16, .K = d_.hidden, .N = d_.hidden, .data = at(fc, o.fc_hidden)};
    const bool grouped = M_ >= kDfRows;
    for (uint32_t r = 0; r < M_; r += grouped ? M_ : 1)
      bf16_rows(streams, d_.hc, grouped)
          .record(binary(), launch(), (grouped ? M_ : 1) * d_.hc, static_cast<uint8_t*>(xh) + size_t(r) * d_.hc_n() * 2,
                  static_cast<uint8_t*>(fh) + size_t(r) * d_.hc_n() * 4);
    go({v, "drafter_mtp_fuse", kernels::drafter::kMtpWg, d_.hc_n() / kernels::drafter::kMtpWg, M_}, words(all_), fe, fh, b.H.ptr());
    pending_ = HcSrc::None;
  }
  // Behind a verify: its rows' H to where the next draft and the next verify read them, and the layer's keys and values of
  // the rows, one position behind (the hidden row before each id). A request without rows in the step has none in its
  // words, so nothing of its cache is written; the row it kept stays, the first of its hidden rows.
  void head_keys() {
    Qwen4ExpBuffers& b = *all_.b;
    const bool one = runs_.empty();
    const size_t row = size_t(d_.hc_n()) * 2;
    side_by_side([&] {
      each_request([&](const Rows& p) { list_.copy(p.q->head->hh_row(1), at(b.H, p.r0 * row), p.n * row); });
    });
    if (!one)
      side_by_side([&] {
        each_request([&](const Rows& p) { list_.copy(at(b.H, p.r0 * row), p.q->head->hh_row(0), p.n * row); });
      });
    head_ = true;
    const Q4Layer& L = *part_.mtp;
    fuse(one ? all_.q->head->hh_row(0) : b.H.ptr());
    residual(L.hc_attn, true);
    const uint32_t slices = attention_products(L, b.idx_f32.ptr());
    if (one || mqb::blocks::KernelSet::built(writer(several_, slices))) {
      keys(L, one ? all_ : several_, slices, b.idx_f32.ptr());
    } else {   // no build writes all requests' rows in one launch: each one's own beside the others'
      side_by_side([&] {
        each_request([&](const Rows& p) { write_cache(L, p, slices, at(b.partials, p.r0 * size_t(L.qsa_qkvg.N) * 4)); });
        index(L, several_, b.idx_f32.ptr());
      });
    }
    head_ = false;
  }

  Card& card_;
  const Q4DevicePart& part_;
  const Qwen4ExpDesc &d_, &c_;   // the model, and the card's halves of it
  const kernels::ShapeSet& sh_;
  const bool split_;             // among several cards
  l0::CmdList& list_;
  const Rows all_;               // the list's
  std::vector<Rows> runs_;       // several requests', back to back (empty: one request's list)
  Rows several_;                 // ... in one launch
  const uint32_t M_;
  const Landing *mixers_ = nullptr, *experts_ = nullptr;   // null: one card
  const mqb::experts::Host* host_ = nullptr;
  bool tree_ = false, taps_ = false;
  uint32_t reach_;               // the positions the list holds for
  bool head_ = false;            // in the drafting layer
  bool draft_ = false;           // of a draft step
  uint32_t layer_ = 0;
  int made_ = -1;                // the layer whose feed-forward part is pending
  HcSrc pending_ = HcSrc::None;  // what the next combine folds
  uint32_t slices_ = 1;          // ... in so many slices
  std::function<void(const void*)> held_;
};

Rows of_request(Card::Request& q, uint32_t rows, uint32_t r0 = 0) {
  return {.b = &q.buffers, .q = &q, .build = rows, .n = rows, .r0 = r0, .wide = rows > kVerifyRows};
}

}  // namespace

uint32_t record_step(Card& card, const ListKey& key, uint32_t reach, l0::CmdList& into) {
  const Lists& t = card.model().lists;
  const ListForm& f = t.form(key);
  Card::Request& own = card.request(key.requests[0]);
  const uint32_t max_len = card.model().max_len, first = first_len(card.desc(), max_len);
  const bool shared = f.form == Form::Shared;
  const Rows all = shared ? Rows{.b = &card.stage(f.stage), .build = f.rows, .n = f.rows, .wide = card.cards() > 1}
                          : of_request(own, f.rows);
  Walk w(card, into, all, shared ? f.stage : f.rows);
  if (shared) {
    std::vector<Rows> runs;
    for (uint32_t p = 0; p < key.n; ++p) runs.push_back(of_request(card.request(key.requests[p]), t.width(key, p), t.first(key, p)));
    w.requests(std::move(runs));
    w.reach(rows_reach(kRowsReach, reach, max_len));
  } else if (first < max_len) {   // for the first pages' positions; past them it is recorded again
    w.reach(rows_reach(first, reach, max_len));
  }
  if (f.tree) w.tree();
  switch (f.form) {
    case Form::First:
      w.step(false);
      if (own.head) into.copy(own.head->hh_row(0), own.buffers.H.ptr(), size_t(card.desc().hc_n()) * 2);
      break;
    case Form::Rows:
    case Form::Wide:
    case Form::Shared:
      if (key.variant) w.host_experts(*card.copy().host_experts.at(key.requests[0]));
      w.taps();
      return w.step(own.head != nullptr);
    case Form::Settle: w.settle(); break;
    case Form::Rings: w.rings(); break;
    case Form::HeadRow:
    case Form::Path:
    case Form::Best: std::unreachable();   // no launches of the model's
  }
  return UINT32_MAX;
}

void record_draft(Card& card, const mqb::speculation::StepList& list, l0::CmdList& into) {
  if (list.rows == 1) return Walk(card, into, of_request(card.request(list.requests[0]), 1), kVerifyRows).draft(list.step);
  std::vector<Rows> runs;
  for (const mqb::speculation::Request r : list.requests) runs.push_back(of_request(card.request(r), 1, uint32_t(runs.size())));
  Walk(card, into, {.b = &card.stage(kWideRows), .build = list.rows, .n = uint32_t(runs.size())}, kVerifyRows)
      .requests(std::move(runs))
      .draft(list.step);
}

}  // namespace model::qwen4
