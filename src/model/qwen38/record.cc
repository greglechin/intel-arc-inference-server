#include "model/qwen38/record.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "kernels/attention/kernels.h"
#include "kernels/cards/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/drafter/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "kernels/residual/kernels.h"
#include "l0/error.h"
#include "l0/launches.h"
#include "model/qwen38/attn.h"
#include "model/qwen38/card.h"
#include "model/qwen38/tp_names.h"
#include "model/qwen38/verify_attn.h"
#include "mqb/blocks/delta_block.h"
#include "mqb/blocks/args.h"
#include "mqb/blocks/attention.h"
#include "mqb/blocks/batch_rows.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/blocks/control.h"
#include "mqb/blocks/embedding.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/fiber/tp_protocol.h"

namespace model::q38 {
namespace {

namespace tp = mqb::fiber::tp;
using mqb::blocks::ArgList;
using mqb::blocks::BatchRow;
using mqb::blocks::BestId;
using mqb::blocks::Binding;
using mqb::blocks::Control;
using mqb::blocks::LinearId;
using mqb::blocks::Matrix;
using mqb::blocks::StepLinear;
using Dims = DecodeScratchDims;

// The words and the rows' table as the kernels index them (src/kernels/CMakeLists.txt).
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4 &&
                  offsetof(Control, out_token) == kernels::ctrl_index::kOutToken * 4 &&
                  offsetof(Control, debug_flag) == kernels::ctrl_index::kDebugFlag * 4 &&
                  offsetof(Control, gdn_live) == kernels::ctrl_index::kGdnLive * 4 &&
                  offsetof(Control, gdn_pend) == kernels::ctrl_index::kGdnPend * 4 &&
                  offsetof(Control, draft_stat) == kernels::ctrl_index::kDraftStat * 4,
              "Control and the kernels' indices into it disagree");
static_assert(mqb::blocks::kBatchRowWords == kernels::batch_row::kWords && offsetof(BatchRow, pos) == kernels::batch_row::kPos * 4 &&
                  offsetof(BatchRow, kv_base) == kernels::batch_row::kKvBase * 4 &&
                  offsetof(BatchRow, src) == kernels::batch_row::kSrc * 4 && offsetof(BatchRow, dst) == kernels::batch_row::kDst * 4 &&
                  offsetof(BatchRow, slot) == kernels::batch_row::kSlot * 4 &&
                  offsetof(BatchRow, pend) == kernels::batch_row::kPend * 4 &&
                  offsetof(BatchRow, shift) == kernels::batch_row::kShift * 4,
              "BatchRow and the kernels' indices into it disagree");
static_assert(mqb::mnemosyne::kKvPage == kernels::kKvPage, "the K/V page moved");

constexpr uint32_t kM = Dims::kM, kWide = Dims::kWideM, kWideRows = Dims::kWideRowsM, kNorm = Dims::kNormGroups;
constexpr uint32_t kHead = Qwen35::kGdnHeadDim, kStateChunks = kHead / 32;   // a delta-net head's state, 32 columns a group
constexpr size_t kPart = Qwen35::kFaHeadDim + 2;                             // a row's partial sums of the attention, fp32


class Walk {
 public:
  Walk(Card& card, uint32_t rows, l0::CmdList& into)
      : card_(card), s_(card.share()), w_(s_.weights), b_(s_.scratch), d_(*s_.shape.card), whole_(*s_.shape.whole), M_(rows),
        kv8_(s_.shape.kv == mqb::mnemosyne::KvCache::Int8), land_(s_.shape.cards > 1 ? card.landing(rows) : nullptr), list_(into) {
    if (s_.taps) sites_ = tap_sites(d_, s_.shape.taps);
    if (!land_) return;
    tp::require_landing(land_->rows, M_);
    sent_ = d_.shape(LinearId::Down).S;
  }

  // Request `r`'s own rows. Its keys and values lie in order where it is the copy's only request, else behind its pages.
  Walk& of(uint32_t r) {
    own_ = &s_.requests.at(r);
    words_ = &own_->card->step;
    head_words_ = &own_->card->head;
    if (s_.shape.pages == Pages::Table) pages_ = own_->pages;
    return *this;
  }
  Walk& form(const ListForm& f) {
    form_ = f;
    if (f.form == Form::OwnTree) tree_ = card_.tree_states()->ptr();
    return *this;
  }
  // The rows of up to `requests` requests, through the tables the host writes. `trees`: they are draft trees.
  Walk& through(RowsWords& w, uint32_t requests, bool trees) {
    words_ = &w.step;
    head_words_ = &w.head;
    table_ = &w.rows;
    head_table_ = &w.head_rows;
    gather_ = &w.gather;
    pages_ = s_.table.ptr();
    requests_ = requests;
    if (trees) trees_ = w.tree.data();
    return *this;
  }
  // The drafting head's rows: `pages`, the table they lie behind (null: in order), and past one request their places.
  Walk& drafts(void* words, const void* pages, const void* table = nullptr) {
    head_words_ = words;
    pages_ = pages;
    head_table_ = table;
    return *this;
  }

  void step() {
    embed(words_, w_.embed.ptr(), b_.resid.ptr());
    uint32_t delta_nets = 0, attentions = 0;
    for (const mqb::blocks::LayerDesc& l : d_.layer_descs()) {
      list_.layer(l.index);
      if (l.kind == mqb::blocks::LayerKind::GDN) delta(l.index, delta_nets++);
      else attention(l.index, attentions++);
    }
    list_.layer(l0::Launches::kNone);
    head();
    if (!s_.head) return;
    // The drafting head's keys and values of the rows, one position behind: each row's id with the hidden row before it.
    // That is the request's row before the step's first, then the step's own, which stay for the keep of the step.
    const size_t row = s_.shape.hidden_row();
    if (own_) {
      list_.copy(own_->hidden + row, b_.x.ptr(), row * M_);
      list_.layer(d_.layers);
      drafting_keys(own_->hidden);
      if (M_ == 1) list_.copy(own_->hidden, own_->hidden + row, row);   // a step of one row keeps it
      return;
    }
    void* const inputs = card_.hidden_at(card_.saved_row() + kWideRows);
    list_.copy(card_.hidden_at(card_.saved_row()), b_.x.ptr(), row * M_);
    list_.layer(d_.layers);
    embed(gather_, s_.head->hh.ptr(), inputs);   // by the places of the rows in place of ids
    drafting_keys(inputs);
  }

  // The rows that wait beside the request's state into it: their step over no row of its own.
  void settle() {
    uint32_t g = 0;
    for (const mqb::blocks::LayerDesc& l : d_.layer_descs())
      if (l.kind == mqb::blocks::LayerKind::GDN) {
        list_.layer(l.index);
        delta_step(l.index, g++);
      }
  }

  // A step of the drafting head from the hidden rows `chain`, which its own replace, and its rows of logits.
  void draft(void* chain, float* logits) {
    const StepHead& h = w_.step_head;
    list_.layer(d_.layers);
    drafting_keys(chain);
    drafting_attention();
    drafting_product(matrix(h.o), b_.attn_out.ptr(), b_.partials.ptr());
    const std::string fold = kernels::residual::prep_res_fold_variant(M_, d_.hidden, 1, kNorm);
    fold_norm(fold, w_.norm(h.norms, StepHead::kPost));
    drafting_product(matrix(h.gate_up), b_.x.ptr(), b_.partials.ptr());
    mqb::blocks::StepSilu{kernels::residual::prep_silu_mul_s1_variant(M_, h.down.K), h.down.K}.record(kernels_(),
        launch(), b_.partials.ptr(),
                                                                                         b_.x.ptr(), M_);
    drafting_product(matrix(h.down), b_.x.ptr(), b_.partials.ptr());
    fold_norm(fold, w_.norm(h.norms, StepHead::kFinal));
    list_.copy(chain, b_.x.ptr(), s_.shape.hidden_row() * M_);
    linear(matrix(w_.head)).record(kernels_(), launch(), M_, b_.x.ptr(), logits);
    const BestId best = best_id(1);
    best.parts(kernels_(), launch(), logits, b_.argmax_part.ptr(), M_);
    best.pick(kernels_(), launch(), head_words_, b_.argmax_part.ptr());
  }
  // How sure the head is of the draft in one row of its logits, into `words`.
  void odds(const float* logits, void* words) {
    mqb::blocks::DraftOdds::of(s_.head_rows(), s_.head_used()).record(kernels_(), launch(), logits, b_.argmax_part.ptr(), words);
  }

 private:
  mqb::blocks::KernelSet& kernels_() const { return card_.kernels(); }
  mqb::blocks::Launch launch() const { return {list_}; }
  template <class... Args>
  void go(const Binding& b, const Args&... args) {
    mqb::blocks::run(kernels_(), launch(), b, args...);
  }
  // A binary that states its work-group itself.
  auto sized() const {
    return [this](const std::string& binary, const char* entry) -> l0::Kernel& {
      l0::Kernel& k = kernels_()(binary, entry);
      ze_kernel_properties_t p{};
      p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      ZE_CHECK(zeKernelGetProperties(k.handle(), &p));
      k.group_size(p.requiredGroupSizeX);
      return k;
    };
  }

  void embed(const void* words, const void* rows, void* to) {
    mqb::blocks::Embedding::step(kernels_(), launch(), kernels::embedding::embed_gather_variant(M_, d_.hidden), words,
        rows, to, M_);
  }

  // --- the residual ------------------------------------------------------------------------------------------------
  // The sums of the block before (`slices` of them; 0: none) into the residual, and its normed rows into x. With `taken`
  // the product that follows takes the norm in: it reads the residual itself.
  void norm(uint32_t slices, const void* weights, bool taken = false) {
    if (land_ && slices != 0)   // this card's part and the other's, once it is there
      go({crossing(), "cards_step_fold", 256, kNorm, M_}, card_.folded_row(), land_->in[0], b_.resid.ptr(), b_.norm_sumsq.ptr(),
         land_->take_ctr, land_->state, tp::spin_rounds(tp::flag_wait(M_), land_->limit));
    else
      go({kernels::residual::prep_res_fold_variant(M_, d_.hidden, slices, kNorm), "residual_step_fold", 256, kNorm,
          M_}, b_.partials.ptr(),
         b_.resid.ptr(), b_.norm_sumsq.ptr());
    if (taken) norm_ = weights;
    else finish(weights);
  }
  void finish(const void* weights) {
    go({kernels::residual::prep_norm_finish_variant(M_, d_.hidden, kNorm, kNorm), "residual_step_norm", 256, kNorm, M_},
       b_.norm_sumsq.ptr(), b_.resid.ptr(), weights, b_.x.ptr());
  }

  // --- the products ------------------------------------------------------------------------------------------------
  // A target row takes the kernel of the lists of several rows wherever the weight has a build of one row, so that it
  // keeps its bits in every list; a draft row the one-row kernel.
  StepLinear linear(const Matrix& w) const {
    using Rule = StepLinear::Rule;
    return {.w = w, .rule = M_ > 1 ? Rule::Rows : words_ ? Rule::Same : Rule::OneRow};
  }
  // A layer's: a card's gate||up leaves the slices of its split.
  StepLinear linear(uint32_t layer, LinearId id) const {
    StepLinear l = linear(w_.linear(layer, id));
    if (land_ && id == LinearId::GateUp) l.w.slices = kernels::linear::tp_gate_up_s(M_, l.w.slices, s_.shape.one_form);
    return l;
  }
  // Whether the product has a build that takes the norm before it in (linear/rows.cl).
  bool takes_norm(uint32_t layer, LinearId id) const {
    const StepLinear l = linear(layer, id);
    const kernels::linear::SmallMTuning* const t = l.w.form == Matrix::Form::Int4 ? l.tuning(M_) : nullptr;
    return t && kernels::linear::gemm_sm_norm_x(M_, *t);
  }
  // From 16 rows on a bf16 product's rows run in groups of 8 side by side: a row's bits do not follow its launch.
  StepLinear bf16(const Matrix& w) const {
    StepLinear l = linear(w);
    if (M_ >= kWide) l.groups = {8, "_RG"};
    return l;
  }
  // An int4 product into the partial sums (or `out`); returns their slices. 0: the build did the activation too and wrote
  // x. The products that cross the cards send their part into the other card's landing, from the kernel itself where its
  // rows fit the first landing and the wire is fp32.
  uint32_t product(uint32_t layer, LinearId id, const void* x) { return product(layer, id, x, b_.partials.ptr()); }
  uint32_t product(uint32_t layer, LinearId id, const void* x, void* out) {
    const StepLinear l = linear(layer, id);
    const kernels::linear::SmallMTuning* const t = l.tuning(M_);
    const void* const weights = std::exchange(norm_, nullptr);
    const bool activated = weights && kernels::linear::gemm_sm_silu_out(M_, *t), crosses = land_ && tp_row_parallel(id);
    const bool sends = crosses && !s_.shape.one_form && M_ <= kernels::cards::kTpMRows;
    void* const to = activated ? b_.x.ptr() : out;
    Binding b = l.bind(M_);
    if (sends) b.binary = kernels::linear::tp_fold_send_variant(b.binary, t != nullptr);
    if (weights) b.binary = kernels::linear::gemm_sm_norm_x_variant(M_, *t, kNorm);
    const auto run = [&](const void* in, const auto&... more) { l.as(kernels_(), launch(), b, in, to, more...); };
    if (weights && kernels::linear::gemm_sm_norm_x_out(*t)) run(b_.resid.ptr(), b_.norm_sumsq.ptr(), weights, x);
    else if (weights) run(b_.resid.ptr(), b_.norm_sumsq.ptr(), weights);
    else if (sends) run(x, land_->out[0], land_->send_ctr, card_.folded_row());
    else run(x);
    if (crosses && !sends)   // on the landing of 32 rows a work-group a chunk for all of them
      go({crossing(), "cards_step_send", 256, kNorm, M_ > kernels::cards::kTpMRows ? 1u : M_}, b_.partials.ptr(),
          land_->out[0], land_->send_ctr,
         card_.folded_row());
    return activated ? 0 : l.slices(M_);
  }
  // The crossing's two kernels. The wire is bf16 on the landing of 32 rows, half the bytes, and at every row count where
  // all lists round alike.
  std::string crossing() const {
    return kernels::cards::tp_cross_variant(M_, d_.hidden, kNorm, sent_, s_.shape.rank,
        kernels::cards::tp_landing_rows(M_),
                                     M_ > kernels::cards::kTpMRows || s_.shape.one_form);
  }

  void feed_forward(uint32_t layer, uint32_t slices) {
    norm(slices, w_.norm(w_.layers[layer].norms, 1), takes_norm(layer, LinearId::GateUp));
    if (const uint32_t s = product(layer, LinearId::GateUp, b_.x.ptr()))
      mqb::blocks::StepSilu{kernels::residual::gemm_sm_silu_variant(M_, d_.intermediate, s,
          d_.shape(LinearId::GateUp).S), d_.intermediate}
          .record(kernels_(), launch(), b_.partials.ptr(), b_.x.ptr(), M_);
    product(layer, LinearId::Down, b_.x.ptr());
  }

  // A block drafter's rows: behind the fold in front of layer `site` the residual is the output of the layer before.
  void taps(uint32_t site) {
    if (!s_.taps) return;
    const size_t row = s_.shape.hidden_row();
    list_.group([&] {
      for (const uint32_t t : sites_.at(site))
        for (uint32_t m = 0; m < M_; ++m) list_.copy(s_.taps.at(m, t), at(b_.resid, m * row), row);
    });
  }

  // --- the delta net -----------------------------------------------------------------------------------------------
  void delta(uint32_t layer, uint32_t g) {
    const bool taken = takes_norm(layer, LinearId::QkvZ);
    norm(layer == 0 ? 0 : d_.ffn_fold_s(), w_.norm(w_.layers[layer].norms, 0), taken);
    taps(layer);
    const auto products = [&] {
      product(layer, LinearId::QkvZ, b_.x.ptr());
      const Matrix ab = w_.linear(layer, LinearId::AB);
      if (ab.form == Matrix::Form::Int4) product(layer, LinearId::AB, b_.x.ptr(), b_.ab_out.ptr());
      else bf16(ab).record(kernels_(), launch(), M_, b_.x.ptr(), b_.ab_out.ptr());
    };
    if (taken) products();   // the first writes the x the second reads
    else list_.group(products);
    if (table_) delta_rows(layer, g);
    else delta_step(layer, g);
    mqb::blocks::StepDeltaGate{kernels::residual::prep_gated_head_variant(M_, d_.gdn_k_heads, d_.gdn_v_heads),
        d_.gdn_v_heads}.record(
        kernels_(), launch(), b_.partials.ptr(), b_.gdn_o.ptr(),
        w_.layers[layer].block.as<uint8_t>() + d_.delta_block().norm, b_.x.ptr(), M_);
    product(layer, LinearId::OutProj, b_.x.ptr());
    feed_forward(layer, d_.shape(LinearId::OutProj).S);
  }
  size_t state_layer() const { return size_t(d_.gdn_v_heads) * kHead * kHead * 4; }
  size_t ring_layer() const { return size_t(PersistentDims::kConvRing) * d_.gdn_conv_dim() * 2; }
  size_t pending_layer() const { return kernels::delta::gdn_pend_layer_bytes(d_.gdn_k_heads, d_.gdn_v_heads); }
  uint32_t defer_chunks() const { return kHead / kernels::delta::gdn_defer_cols(d_.gdn_v_heads); }
  // One launch over the products' rows from `r0` on: of request `q`'s state, or over `runs` requests' runs.
  void delta_launch(const std::string& binary, uint32_t chunks, uint32_t layer, uint32_t g, const RequestAt& q, const ArgList& more,
                    uint32_t r0 = 0, uint32_t runs = 1) {
    mqb::blocks::StepDelta{binary, d_.gdn_v_heads, chunks}.record_runs(
        kernels_(), launch(), words_, at(b_.partials, size_t(r0) * d_.shape(LinearId::QkvZ).N * 4),
        at(b_.ab_out, size_t(r0) * d_.shape(LinearId::AB).N * 4), w_.layers[layer].block.ptr(), q.ring + g * ring_layer(),
        q.gdn + g * state_layer(), at(b_.gdn_o, size_t(r0) * d_.gdn_value_dim() * 4), more.all(), runs);
  }
  // Where something drafts, the rows kept of the last step go into the state first and the list's wait beside it. Past 16
  // rows a chain of launches of 16, the state between them in memory of its own.
  void delta_step(uint32_t layer, uint32_t g) {
    const uint32_t G = d_.gdn_layers, K = d_.gdn_k_heads, V = d_.gdn_v_heads;
    ArgList more;
    if (!own_->pending) return delta_launch(kernels::delta::gdn_step_variant(M_, K, V), kStateChunks, layer, g, *own_, more);
    more.ptr(own_->pending + g * pending_layer());
    if (M_ > kWide) {
      more.ptr(at(*card_.chain_state(), g * state_layer()))
          .ptr(at(*card_.chain_conv(), g * kernels::delta::gdn_conv_x_layer_bytes(d_.gdn_conv_dim())));
      for (uint32_t r0 = 0; r0 < M_; r0 += kWide)
        delta_launch(kernels::delta::gdn_step_chain_variant(r0, G, K, V), kStateChunks, layer, g, *own_, more, r0);
      return;
    }
    if (tree_) more.ptr(tree_);   // the states a branch goes back to, every layer's in turn
    delta_launch(tree_ ? kernels::delta::gdn_step_tree_variant(M_, G, K,
        V) : kernels::delta::gdn_step_defer_variant(M_, G, K, V), defer_chunks(),
                 layer, g, *own_, more);
  }
  // Several requests' rows: the first request's state and ring, then the others', which the table names. Past 8 rows a
  // launch prepares every row's words (behind the products' rows) and the step runs a work-group chunk a request.
  void delta_rows(uint32_t layer, uint32_t g) {
    const uint32_t G = d_.gdn_layers, K = d_.gdn_k_heads, V = d_.gdn_v_heads;
    const RequestAt& first = s_.requests[0];
    const uint8_t* const ring = first.ring + g * ring_layer();
    const uint8_t* const states = (s_.gdn ? s_.gdn->as<uint8_t>() : first.gdn) + g * state_layer();
    const uint8_t* const rings = (s_.rings ? s_.rings->as<uint8_t>() : first.ring) + g * ring_layer();
    const std::string form = trees_ ? kTreeForm : "";
    const bool prepared = M_ > kM, waits = s_.pending != nullptr;
    void* const words = at(b_.partials, size_t(kWideRows) * d_.shape(LinearId::QkvZ).N * 4);
    if (prepared) {
      ArgList a;
      a.ptr(words_).ptr(b_.partials.ptr()).ptr(b_.ab_out.ptr()).ptr(w_.layers[layer].block.ptr()).ptr(ring).ptr(rings);
      a.ptr(table_).ptr(words);
      if (trees_) a.ptr(trees_);
      mqb::blocks::run_list(kernels_(), launch(),
                            {kernels::delta::gdn_rows_prep_variant(G, K, V) + form, "delta_rows_prep", 256, K,
                                kWideRows}, a.all());
    }
    ArgList more;
    more.ptr(states).ptr(rings).ptr(table_);
    if (waits) more.ptr(s_.pending->as<uint8_t>() + g * pending_layer());
    if (prepared) more.ptr(words);
    if (trees_) more.ptr(b_.logits.ptr()).ptr(trees_);   // the states a branch goes back to, where the head writes later
    delta_launch((prepared ? kernels::delta::gdn_step_rows_wide_variant(G, K, V)
                  : waits  ? kernels::delta::gdn_step_rows_defer_variant(M_, G, K, V)
                           : kernels::delta::gdn_step_rows_variant(M_, G, K, V)) + form,
                 waits ? defer_chunks() : kStateChunks, layer, g, first, more, 0, prepared ? requests_ : 1);
  }

  // --- the attention -----------------------------------------------------------------------------------------------
  void attention(uint32_t layer, uint32_t f) {
    norm(d_.ffn_fold_s(), w_.norm(w_.layers[layer].norms, 0), takes_norm(layer, LinearId::Qkv));
    taps(layer);
    product(layer, LinearId::Qkv, b_.x.ptr());
    const KvLayer kv = s_.kept.kv_lay.layer(s_.kept.kv_k.ptr(), s_.kept.kv_v.ptr(), f);
    const uint32_t q = d_.fa_q_heads, k = d_.fa_kv_heads;
    write(table_ ? kernels::attention::attn_prep_rows_variant(M_, false, kv8_, q, k, w_.mrope)
          : kv8_ ? kernels::attention::attn_prep_kv8_variant(M_, q, k, w_.mrope)
                 : kernels::attention::attn_prep_variant(M_, q, k, w_.mrope),
          words_, w_.layers[layer].block.ptr(), kv, table_, d_);
    if (table_) read_rows(kv);
    else read(kv);
    product(layer, LinearId::OProj, b_.attn_out.ptr());
    feed_forward(layer, d_.shape(LinearId::OProj).S);
  }
  // The build that reads or writes through a table of pages, and over a draft tree's rows.
  std::string at_rows(const std::string& v) const { return (pages_ ? kernels::kv_paged(v) : v) + (tree_ ? kTreeForm : ""); }

  // The queries and the gate's rows, the keys and values at the rows' positions. `of`: whose heads the products hold.
  void write(const std::string& binary, const void* words, const void* norms, const KvLayer& kv, const void* table,
             const ModelDesc& of) {
    ArgList more;
    if (table) more.ptr(table);
    if (pages_) more.ptr(pages_);
    mqb::blocks::AttentionWriter{.binary = at_rows(binary), .groups = of.fa_q_heads + of.fa_kv_heads, .lanes = 256}.record(
        kernels_(), launch(), words, b_.partials.ptr(), norms, w_.rope.ptr(), b_.attn_q.ptr(), b_.attn_gate.ptr(), rows_of(kv),
        nullptr, more.all(), M_);
  }
  // One request's rows. The one form reads a row's keys in 8 blocks in every list; else the kernel and its blocks go by
  // the number of rows, and by the depth between two lists (verify_attn.h).
  void read(const KvLayer& kv) {
    const uint32_t q = d_.fa_q_heads, k = d_.fa_kv_heads;
    const bool split = s_.shape.cards > 1, several = pages_ || (split && s_.shape.one_form);
    const bool one_form = form_.deep ? false
                          : several  ? pool_attn(M_, q, k) || (split && s_.taps && M_ == kWide)
                          : split    ? s_.taps && M_ == kWide
                                     : one_form_attn(M_, kv8_, q, k);
    const bool dpas = one_form || form_.deep || verify_attn_kind(M_, 1, kv8_, q, k) == VerifyAttn::Dpas;
    const uint32_t blocks = !dpas ? Dims::kAttnV2Blocks : one_form ? kPoolAttnBlocks : verify_attn_blocks(M_);
    const std::string fold = at_rows(kv8_ ? kernels::attention::attn_v2_kv8_variant(M_, blocks, q,
        k) : kernels::attention::attn_v2_variant(M_, blocks, q, k));
    const mqb::blocks::StepParts parts{b_.attn_part.ptr()};
    ArgList more;
    if (pages_) more.ptr(pages_);
    if (tree_) more.ptr(tree_);
    if (dpas) {
      const std::string binary = at_rows(kernels::attention::attn_verify_dpas_variant(M_, blocks, kv8_, q, k));
      const uint32_t groups = kernels::attention::attn_verify_slice_wgs(M_, blocks, q, k);   // a block's slices run over so many
      const uint32_t chunk = one_form ? kM : kernels::attention::attn_verify_chunk_rows(q, k);
      Binding b{binary, kv8_ ? "attention_rows_kv8" : "attention_rows", 0, k, blocks, groups};
      if (!kv8_ && M_ > chunk) b.x = M_ / chunk, b.y = k, b.z = blocks;   // a block's chunks of rows side by side
      mqb::blocks::StepWalk{b}.record(sized(), launch(), words_, b_.attn_q.ptr(), rows_of(kv), parts, more.all());
      if (groups > 1)   // the second work-group's slices, which lie behind the partials
        go({binary, "attention_rows_slice_merge", Qwen35::kFaHeadDim, q, blocks}, words_, b_.attn_part.ptr());
      if (tree_)   // the rows off the first chain: their values in their path's order
        go({kernels::attention::attn_verify_dpas_tree_variant(), "attention_rows_tree_pv", 256, 2 * M_, q}, words_,
            kv.v, tree_,
           b_.attn_part.ptr());
    } else {
      mqb::blocks::StepWalk{{fold, kv8_ ? "attention_step_walk_kv8" : "attention_step_walk", 256, k, blocks}}.record(
          kernels_(), launch(), words_, b_.attn_q.ptr(), rows_of(kv), parts, more.all());
    }
    fold_parts(fold, words_, q, M_);
  }
  void fold_parts(const std::string& binary, const void* words, uint32_t q_heads, uint32_t rows, uint32_t r0 = 0,
                  size_t parts = 0, const void* table = nullptr) {
    const size_t row = size_t(q_heads) * Qwen35::kFaHeadDim;
    ArgList rest;
    rest.ptr(at(b_.attn_gate, r0 * row * 4)).ptr(at(b_.attn_out, r0 * row * 2));
    if (table) rest.ptr(table);
    mqb::blocks::StepFold{{binary, kv8_ ? "attention_step_walk_reduce_kv8" : "attention_step_walk_reduce", 256, q_heads, rows}}.record(
        kernels_(), launch(), words, {at(b_.attn_part, parts)}, rest.all());
  }
  // Several requests' rows: one launch reads each request's keys once for all its rows, then their sums fold in groups of
  // 8 rows.
  void read_rows(const KvLayer& kv) {
    const uint32_t q = d_.fa_q_heads, k = d_.fa_kv_heads, blocks = kPoolAttnBlocks;
    ArgList more;
    more.ptr(table_).ptr(pages_);
    if (trees_) more.ptr(trees_);
    // a request of more than 8 rows, which only a tree has, is two runs
    const uint32_t runs = trees_ ? std::min(M_, requests_ + M_ / kM - 1) : requests_;
    mqb::blocks::StepWalk{{kernels::kv_paged(kernels::attention::attn_verify_dpas_rows_variant(blocks, kv8_, q, k)) +
        (trees_ ? kTreeForm : ""),
                           kv8_ ? "attention_rows_kv8" : "attention_rows", 0, k, blocks, runs}}
        .record(sized(), launch(), words_, b_.attn_q.ptr(), rows_of(kv), {b_.attn_part.ptr()}, more.all());
    const std::string fold = at_rows(kernels::attention::attn_v2_rows_variant(kM, blocks, kv8_, q, k));
    list_.group([&] {
      for (uint32_t r0 = 0; r0 < M_; r0 += kM)
        fold_parts(fold, words_, q, kM, r0, (r0 / kM) * size_t(q) * blocks * kM * kPart * 4,
                   static_cast<const uint8_t*>(table_) + size_t(r0) * mqb::blocks::kBatchRowWords * 4);
    });
  }

  // --- the head ----------------------------------------------------------------------------------------------------
  // The whole int8 head, or on a greedy step its 2-bit copy and the best candidates of that by the head's own rows: the
  // builds of a list that has both read which from a word on the card.
  void head() {
    norm(d_.ffn_fold_s(), w_.final_norm.ptr());
    taps(d_.layers);
    const Matrix lm = matrix(w_.head);
    const void* const gate = form_.coarse ? card_.head_choice() : nullptr;
    const StepLinear l = linear(lm);
    Binding b = l.bind(M_);
    if (gate) {
      b.binary = kernels::linear::gated_variant(b.binary, 1);
      l.as(kernels_(), launch(), b, b_.x.ptr(), b_.logits.ptr(), gate);
    } else {
      l.as(kernels_(), launch(), b, b_.x.ptr(), b_.logits.ptr());
    }
    const BestId best = best_id(M_);
    best.parts(kernels_(), launch(), b_.logits.ptr(), b_.argmax_part.ptr(), M_);
    if (gate)
      mqb::blocks::CandidateHead{.K = lm.K, .N = lm.N, .head = lm.data, .scales = lm.scales, .coarse = w_.coarse.ptr(),
                                 .select = kernels::drafter::candidate_topk_variant(mqb::blocks::CandidateHead::kWidth), .gate = gate}
          .record(kernels_(), launch(), b_.x.ptr(), b_.logits.ptr(), b_.partials.ptr(), b_.argmax_part.ptr(), M_);
    best.pick(kernels_(), launch(), words_, b_.argmax_part.ptr());
  }
  // `last`: the rows one card's second stage writes.
  BestId best_id(uint32_t last) const {
    return BestId::of(M_, land_ ? M_ : last, s_.head_rows(), s_.head_used(), land_ != nullptr, s_.shape.rank);
  }

  // --- the drafting head -------------------------------------------------------------------------------------------
  // One attention layer over fc(norm(embedding) || norm(hidden)), whole on every card, its linears bf16.
  void fold_norm(const std::string& fold, const void* weights) {
    go({fold, "residual_step_fold", 256, kNorm, M_}, b_.partials.ptr(), b_.resid.ptr(), b_.norm_sumsq.ptr());
    finish(weights);
  }
  void drafting_product(const Matrix& w, const void* x, void* out) {
    const StepLinear l = bf16(w);
    if (l.groups.rows) return l.record(kernels_(), launch(), M_, x, out);
    list_.group([&] { l.record(kernels_(), launch(), M_, x, out); });
  }
  KvLayer drafting_cache() const { return s_.head->kv_lay.layer(s_.head->kv_k.ptr(), s_.head->kv_v.ptr(), 0); }
  // From the hidden rows and the ids behind them to the layer's keys and values, one position behind.
  void drafting_keys(const void* hidden) {
    const StepHead& h = w_.step_head;
    const uint32_t H = d_.hidden, q = whole_.fa_q_heads, k = whole_.fa_kv_heads;
    embed(head_words_, w_.embed.ptr(), b_.resid.ptr());
    // both norms in one pair of launches; their sums lie in `partials`, which fc writes after them
    go({kernels::residual::prep_res_fold_pair_variant(M_, H, kNorm), "residual_step_fold", 256, 2 * kNorm, M_},
        b_.norm_sumsq.ptr(),
       b_.resid.ptr(), b_.partials.ptr(), hidden);
    go({kernels::residual::prep_norm_finish_pair_variant(M_, H, kNorm, kNorm), "residual_step_norm", 256, 2 * kNorm,
        M_}, b_.partials.ptr(),
       b_.resid.ptr(), w_.norm(h.norms, StepHead::kEmbedding), b_.x.ptr(), hidden, w_.norm(h.norms, StepHead::kHidden));
    drafting_product(matrix(h.fc), b_.x.ptr(), b_.partials.ptr());
    fold_norm(kernels::residual::prep_res_fold_zero_variant(M_, H, kNorm), w_.norm(h.norms, StepHead::kInput));
    drafting_product(matrix(h.qkv), b_.x.ptr(), b_.partials.ptr());
    write(head_table_ ? kernels::attention::attn_prep_rows_variant(M_, true, kv8_, q, k, false)
          : kv8_      ? kernels::attention::attn_prep_s1_kv8_variant(M_, q, k)
                      : kernels::attention::attn_prep_s1_variant(M_, q, k),
          head_words_, h.qk_norms.ptr(), drafting_cache(), head_table_, whole_);
  }
  void drafting_attention() {
    const uint32_t q = whole_.fa_q_heads, k = whole_.fa_kv_heads, blocks = Dims::kAttnV2Blocks;
    const std::string binary = at_rows(head_table_ ? kernels::attention::attn_v2_rows_variant(M_, blocks, kv8_, q, k)
                                       : kv8_      ? kernels::attention::attn_v2_kv8_variant(M_, blocks, q, k)
                                                   : kernels::attention::attn_v2_variant(M_, blocks, q, k));
    ArgList more;
    if (head_table_) more.ptr(head_table_);
    if (pages_) more.ptr(pages_);
    const auto read = [&] {
      mqb::blocks::StepWalk{{binary, kv8_ ? "attention_step_walk_kv8" : "attention_step_walk", 256, k, blocks}}.record(
          kernels_(), launch(), head_words_, b_.attn_q.ptr(), rows_of(drafting_cache()), {b_.attn_part.ptr()}, more.all());
    };
    const auto fold = [&] { fold_parts(binary, head_words_, q, M_, 0, 0, head_table_); };
    if (!head_table_) return read(), fold();
    list_.group(read);
    list_.group(fold);
  }

  Card& card_;
  Share& s_;
  const Weights& w_;
  const DecodeScratch& b_;
  const ModelDesc &d_, &whole_;         // this card's part of the model, and the model
  const uint32_t M_;                    // the rows every launch is built for
  const bool kv8_;
  const CardSeat::Landing* const land_;   // where the other card's part of a sum lands; null: one card
  uint32_t sent_ = 0;                   // the slices of a crossing sum
  l0::CmdList& list_;
  ListForm form_{};
  const RequestAt* own_ = nullptr;      // the one request; null: `table_`'s
  void* words_ = nullptr;               // the words of the step (null: a draft's), and the drafting head's
  void* head_words_ = nullptr;
  const void *table_ = nullptr, *head_table_ = nullptr, *gather_ = nullptr, *pages_ = nullptr;
  const void *tree_ = nullptr, *trees_ = nullptr;   // the states of one request's tree; the rows of several requests'
  uint32_t requests_ = 1;
  const void* norm_ = nullptr;          // the norm the next product takes in
  std::vector<std::vector<uint32_t>> sites_;   // [layer and the head]: the taps behind its fold
};

}  // namespace

void record_step(Card& card, const ListKey& key, l0::CmdList& into) {
  const ListForm& f = card.form(key);
  const ListRow& row = card.lists()[key.list];
  Share& s = card.share();
  switch (f.form) {
    case Form::Settle: return Walk(card, 1, into).of(key.requests[0]).settle();
    case Form::Rows:
    case Form::RowsTree:
      return Walk(card, row.rows, into)
          .through(*s.rows_words(s.words), std::min(row.most, row.rows > kM ? row.most : kM), f.form == Form::RowsTree)
          .step();
    default: return Walk(card, row.rows, into).of(key.requests[0]).form(f).step();
  }
}

void record_draft(Card& card, const mqb::speculation::StepList& list, l0::CmdList& into) {
  Share& s = card.share();
  const size_t row = s.shape.hidden_row();
  if (list.rows == 1) {
    const RequestAt& q = s.requests.at(list.requests[0]);
    float* const logits = s.head->logits.as<float>() + size_t(list.step) * Qwen35::kVocab;
    if (list.step == 0) into.copy(s.head->dh.ptr(), q.hidden, row);
    Walk w(card, 1, into);
    w.drafts(&q.card->draft, s.shape.pages == Pages::InOrder ? nullptr : q.pages).draft(s.head->dh.ptr(), logits);
    return w.odds(logits, &q.card->draft);
  }
  DraftWords& words = *s.draft_words(s.words);
  uint8_t* const chain = card.hidden_at(card.saved_row() + 2 * kWideRows);
  if (list.step == 0)
    for (uint32_t m = 0; m < list.rows; ++m) into.copy(chain + m * row, s.requests.at(list.requests[m]).hidden, row);
  Walk w(card, list.rows, into);
  w.drafts(&words.step, s.table.ptr(), &words.rows).draft(chain, s.scratch.logits.as<float>());
  for (uint32_t m = 0; m < list.rows; ++m) w.odds(s.scratch.logits.as<float>() + size_t(m) * s.head_rows(), &words.odds[m]);
}

}  // namespace model::q38
