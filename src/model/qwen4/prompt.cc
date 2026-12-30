#include "model/qwen4/prompt.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "mqb/blocks/attention.h"
#include "mqb/blocks/embedding.h"
#include "mqb/blocks/experts.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/sparse_attention.h"
#include "kernels/attention/kernels.h"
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
#include "l0/cmdlist.h"
#include "l0/error.h"
#include "l0/launches.h"
#include "l0/written_once.h"
#include "model/qwen4/expert_forms.h"
#include "model/qwen4/layout.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/blocks/control.h"
#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/gdn.h"
#include "mqb/prefill/gemm.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/int8.h"
#include "mqb/prefill/profile.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "model/qwen4/exchange.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/fiber/tp_protocol.h"

// Qwen3.8-Flash-Next's prefill chunk on one device (model/qwen4/prompt.h has the walk in one
// table). Every binding site names the kernel it honours; argument orders are each __kernel's, in src/kernels/:
// experts/{prompt_table,step_table,prompt_bf16}.cl, sparse_attention/{prompt,select}.cl, residual/hyper.cl,
// embedding/{ngram_prompt,ngram_step,prompt}.cl, attention/{prompt_prep,prompt_composed,prompt}.cl and
// linear/{prompt_rows_bf16,prompt_bf16,unpack_int4_1024,unpack_int4,unpack_bf16}.cl.
namespace model::qwen4 {
namespace {

using kernels::residual::HcSrc;
using mqb::blocks::matrix;
using mqb::prefill::arg_val;
using mqb::prefill::Phase;
using mqb::prefill::PtrArg;

// The constants model/qwen4/sizes.h spells device-free, held to the kernels' host mirror here.
static_assert(kPfC == kernels::kPfC && kPfCWide == kernels::kPfCWide && kPfCMax == kernels::kPfCMax && kPfTm == kernels::kPfTm &&
                  kPfSlab == kernels::kPfSlab && kPfHeadBlock == kernels::attention::kPfFlashRpw,
              "model/qwen4/sizes.h and kernels/shapes.h disagree on the prefill chunk");
static_assert(kernels::kPfTm == kernels::experts::pf_moe::kTileM, "the grouped GEMM's tile is experts_prompt_bf16's TM");
static_assert(kernels::kPfSlab == kernels::linear::kPfSlabWidth, "a whole slab is linear_prompt_bf16's 1024 columns");
static_assert(kRouteWords == kernels::experts::route::kWords && kListRow == kernels::sparse_attention::kListRow &&
    kCountWord == kernels::sparse_attention::kCountWord &&
                  kListPacked == kernels::sparse_attention::kTopBlocks,
              "the route / selection rows moved");
static_assert(kPfDenseLast + 1 == kernels::sparse_attention::kTopBlocks * kernels::sparse_attention::kBlock + 3,
    "the dense range is the rows seeing <= 2051 positions");
static_assert(offsetof(mqb::blocks::Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(mqb::blocks::Control, n_active) == kernels::ctrl_index::kNActive * 4,
              "mqb::blocks::Control and CTRL_DEFINES disagree");

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("Qwen4's prompt pass: " + what);
}

// B70_MOE_COUNTS=<file> (a diagnostic): every MoE block's routed experts' row counts, card 0's (one card's), as the
// sort left them in its header - each a record of u32 {layer, the walk's first position, its rows, experts} and the
// counts - appended to <file> once the call's lists have drained (moe_counts_flush). tools/probe/moe_routing.py reads it.
struct MoeCounts {
  const char* path = std::getenv("B70_MOE_COUNTS");
  ze_context_handle_t ctx = nullptr;
  uint32_t* buf = nullptr;   // host memory: the records the lists write
  size_t cap = size_t(1) << 22, used = 0;   // u32 words
};
MoeCounts& moe_counts() {
  static MoeCounts m;
  return m;
}
constexpr uint32_t kHdrCount = 4;   // experts/prompt_sort.cl's H_COUNT: expert e's rows at hdr[4 + e]

// Columns [n0, n0 + ns) of an int4 weight as bf16 [K][ns]; a last slab may be narrower than the shared unpacker's.
template <class Launch>
void int4_slab(mqb::prefill::KernelCache& kc, Launch&& launch, const mqb::blocks::Matrix& w, void* to, uint32_t n0,
               uint32_t ns, bool block_store) {
  if (!kernels::linear::pf_int4_slab_tail(w.N)) return mqb::blocks::unpack_int4(kc, launch, w, to, n0, block_store);
  mqb::blocks::run(kc, launch,
                   {kernels::linear::pf_int4_slab_variant(w.K, w.N, block_store, w.layout), "linear_unpack_int4", 0, ns / 16, w.K / 64},
                   w.data, w.scales, to, n0, ns);
}

// Whether a chunk of C rows can have its gated residuals split by rows: more than the small products take, card 0's rows
// whole 256-row tiles (the up-mix pads its rows, and card 0's padding would write card 1's x). Asked by the chunk's
// rows alone: the settings name no number of chunks.
bool tp_rsplit_rows(const model::Qwen4ExpDesc& d, uint32_t C) {
  return mqb::fiber::UbersMeerFiber::of(model::q4_settings(d), kTpCards, C, d.pf_int8, 1).split();
}
static_assert(std::ranges::all_of(std::array{&model::kQwen4, &model::kFlashNext}, [](const model::Settings* s) {
  return std::ranges::all_of(std::array{false, true}, [&](bool int8_pass) {
    const model::RowRange* const on = s->prompt.row_split.at(kTpCards).rows(int8_pass);
    return !on || (on->min_rows > mqb::prefill::kPfSmallMaxRows && !on->max_chunks);
  });
}));

}  // namespace

struct Q4ChunkWalk::Walk {
  using Fiber = mqb::fiber::UbersMeerFiber;
  explicit Walk(const Q4PromptChunk& k)
      : k_(k), p_(*k.card), t_(*k.lane), tp_(p_.cards > 1), rank_(p_.rank), cards_(p_.cards), cx_(*p_.cx), kc_(*p_.kc),
        s_(*p_.s), m_(*p_.m), part_(m_.parts[rank_]), d_(m_.desc), c_(*p_.desc), runs_(k.runs.begin(), k.runs.end()),
        whole_(whole(k)), joined_(runs_.size() > 1), split_(tp_ && tp_split_rows(d_, whole_.pos, whole_.C)), R_(p_.rows),
        wide_(whole_.C > kPfC), cut_(tp_ ? tp_cut(d_, cards_, whole_.C) : Fiber::whole(1, whole_.C)), rsplit_(k.split),
        r0_(rsplit_ ? cut_.own(rank_).first : 0), mine_(rsplit_ ? cut_.own(rank_).count : whole_.C),
        i8_sums_(tp_ && tp_i8_sums(d_, whole_.C)) {
    select(whole_);
    for (size_t h = 1; h < runs_.size(); ++h)   // with rotary positions of its own a run begins on their block
      joined_ = joined_ && runs_[h].b == runs_[0].b && runs_[h].pos == runs_[h - 1].pos + runs_[h - 1].C &&
                (!runs_[h].media.pos3 || runs_[h].pos % model::qwen_vision::kMediaBlock == 0);
    // several requests' runs: each selects its own rows
    split_ = split_ && (joined_ || runs_.size() == 1);
    check();
    fill_ple();
    if (k_.ring)   // the deferred pieces: on the card's copy list, in the order of the crossings recorded around them
      ahead_.emplace(*k_.ring, part_.first, part_.end, d_.experts, [this](const auto& append) {
        at_->beside([&](void* list) { append(static_cast<ze_command_list_handle_t>(list)); });
      });
  }

  // The chunk's rows as one run: the first run's state, every run's rows
  static Q4PfRun whole(const Q4PromptChunk& k) {
    Q4PfRun r = k.runs.front();
    r.ctl = k.ctl;
    r.C = k.runs.back().row0 + k.runs.back().C;
    return r;
  }
  // A run's state and rows as the walk's; whole_: the chunk's again
  void select(const Q4PfRun& r) {
    run_ = r;
    ctrl_ = r.ctl;
    rows_ = r.C;
  }
  // `fn` once a run with the run selected: its part of layer `l` (the head's pass: the layers' count), `ple` the PLE
  // prologue
  template <class F>
  void run_each(F&& fn, uint32_t l, bool ple = false) {
    for (uint32_t h = 0; h < runs_.size(); ++h) {
      select(runs_[h]);
      fn();
      if (k_.after) k_.after(h, l, ple, true);
    }
    select(whole_);
  }
  uint32_t dense() const { return pf_dense_rows(run_.pos, run_.C); }   // the run's rows that see every position
  // `m`'s rows from the run's first row of the chunk (row pitch `row` bytes; the chunk's from row 0)
  uint8_t* run_rows(const l0::Mem& m, size_t row) const { return at(m, size_t(run_.row0) * row); }
  uint8_t* idx_q_() const { return run_rows(s_.idx_q, size_t(d_.idx_heads) * d_.idx_dim * 4); }

  // The chunk's first commands: the embedding rows into its x (embedding_prompt's grid (1, rows); layer 0's combine _E
  // repeats them into the streams). Under the row split this card's rows only: the peer's x rows land here from its first
  // gated residual on.
  void begin() {
    cx_.layer(l0::Launches::kNone);
    if (ahead_) ahead_->begin();
    mqb::blocks::Embedding::prompt(kc_, go(), kernels::embedding::pf_embed_variant(sh()), run_.ids + r0_,
        m_.parts[0].embed.ptr(), xo_(),
                                   mine_);
    // the rotation mailbox starts empty: a chunk whose block crossed on the copy engine leaves words in it past its
    // routed rows. The peer's first word of this chunk follows its wait for this card's first crossing
    if (t_.rot_box && !k_.turned_apart) cx_.zero(t_.rot_box, size_t(pf_tiles(d_, run_.C)) * kPfTm * 64 * 4);
    for (const Q4PfRun& r : runs_)   // the pictures' rows over them
      if (r0_ < r.row0 + r.C && r0_ + mine_ > r.row0)
        r.media.over(cx_, static_cast<uint8_t*>(x_()) + size_t(r.row0) * d_.hidden * 2, d_.hidden,
                     r0_ - std::min(r0_, r.row0), r0_ + mine_ - r.row0);
    src_ = HcSrc::Embed;
  }
  // Its last, behind the last unit's crossing. One card with the head's pass keeps no last row: its hh row 0 is the row.
  void end() {
    cx_.layer(l0::Launches::kNone);
    if (tp_ || !run_.head) keep_last();
    if (run_.head || head_elsewhere()) mtp_pass();
    cross_taps();
  }
  // Block u is layer u / 2's mixer, or its MLP; what is in front of its first launch: the wait for block u - 1's crossing.
  void start(uint32_t u) {
    if (u == 0)
      begin();
    else if (tp_)
      tp_wait();
  }
  // The block with its gated residual, over every row. Its body ends in this card's half and its crossing; of a QSA
  // mixer whose indexer rows are split the attention stands behind the selection rows' crossing (tp_rest).
  void unit(uint32_t u) {
    start(u);
    gated(u, true);
    block(u);
    tp_rest();
  }
  // [The PLE prologue,] the gated residual into the chunk's own x rows. `whole`: the block follows at once. Launches
  // between the two write the slab buffer, so the router's slab is laid out ahead (relay_) for a whole one only
  void gated(uint32_t u, bool whole = false) {
    const uint32_t l = u / 2;
    const Q4Layer& L = part_.layer(l);
    cx_.layer(l);
    if (u % 2 == 0) {   // the mixer: [the PLE prologue], the attn side's gated residual, GDN or QSA, out / o_proj
      loaded(l, L);
      if (l == d_.ple_layer) ple(L);
      hc(L.hc_attn, true, fin_ops(l, false));
      if (tapped() && kernels::drafter::taps_at_read(sh()) && l > 0) tap(l - 1);   // layer l - 1's tap: this read
    } else {   // the MLP side's gated residual
      if (whole && !d_.dense()) relay_ = matrix(L.router);
      hc(L.hc_mlp, true, fin_ops(l, true));
    }
  }
  // Under the row split behind the crossings of the peer's rows of x, of its route rows and, at the PLE layer, of the
  // prompts' convolution rings, over the ones this card's ring launches wrote.
  // `first`: up to where the chunk is cut (ChunkUnit::Part::First), rest() behind it.
  void block(uint32_t u, bool first = false) {
    const uint32_t l = u / 2;
    const Q4Layer& L = part_.layer(l);
    cx_.layer(l);
    if (rsplit_) peer_rows(u);
    if (u % 2 == 0) {
      mixer_first(l, L);
      if (!first) mixer_rest(l, L);
    } else if (first) {
      moe_up(l, L);
    } else {   // the MoE (or a dense model's MLP)
      if (d_.dense())
        mlp(L);
      else
        moe(l, L);
      pending_layer_ = int(l);
    }
  }
  void peer_rows(uint32_t u) {
    arrived(cross::kOwnRows, u);
    if (ahead_) ahead_->feed();   // the read ahead's next piece beside the block, before its crossing
    if (u % 2 && !d_.dense()) {   // the peer's route rows: from this chunk's landing rows into the layer's
      arrived(cross::kRouteRows, u);   // and its own have left: the next chunk's router writes over them
      const uint32_t p0 = rank_ == 1 ? 0 : mine_, pn = run_.C - mine_;
      cx_.copy(route_at(u / 2, p0), static_cast<const uint8_t*>(t_.routes) + size_t(p0) * kRouteWords * 4,
               size_t(pn) * kRouteWords * 4);
      routed_ = true;
    }
    if (u != 2 * d_.ple_layer) return;
    at_->arrive(conv_rings(u));
    const std::vector<PlePrompt> prompts = ple_prompts(rank_);
    for (uint32_t i = 0; i < prompts.size(); ++i)
      if (ring_owner(prompts[i]) != rank_)
        cx_.copy(runs_[prompts[i].h0].b->ple_conv_ring(), ring_landing(i), ple_ring_bytes());
  }
  // The gated residuals split by rows (rsplit_): unit u in three parts. tp_pre: at the PLE layer this
  // card's fold of its rows, then card 0's last kTpPleHalo residual rows to card 1. tp_hc: [the PLE block over this
  // card's PLE rows (Q4PromptChunk::pctl) - the gather and key||value projection (neither reads H) while those rows
  // cross, card 1's wait for them, the gate / conv / ring, then card 1's conv ring to card 0,] the gated residual over
  // this card's rows, then their x (or a||b's rows of it) to the peer. block(): the wait for the peer's rows, then the mixer
  // or the MoE over every row (its crossing: the peer's rows of the partial).
  void tp_pre(uint32_t u) {
    if (u % 2 || u / 2 != d_.ple_layer) return;
    if (src_ != HcSrc::None) {
      require(src_ == moe_src(), "the PLE prologue follows a MoE block");
      combine(src_, false, nullptr);   // _S2_NN over this card's rows
      src_ = HcSrc::None;
    }
    at_->send(halo(u));   // the residual rows the other cards' PLE rows start with
  }
  // The prompts of the chunk as the PLE block runs them under the row split: a prompt's consecutive runs together
  // (runs [h0, h1), C rows from chunk row `row0`), of which this card computes rows [a, b) and, for their history, the
  // rows from g on: the kTpPleHalo before them, and where a run ends in them the 16 rows its ring holds. A prompt's
  // rows before its first in the chunk are in its rings on every card.
  struct PlePrompt {
    uint32_t h0, h1, row0, pos, C, a, b, g;
  };
  std::vector<PlePrompt> ple_prompts(uint32_t rank) const {
    const Fiber::Rows own = cut_.own(rank);
    std::vector<PlePrompt> out;
    for (uint32_t h = 0; h < runs_.size(); ++h) {
      const Q4PfRun r = runs_[h];
      if (!out.empty() && runs_[h - 1].b == r.b && out.back().pos + out.back().C == r.pos) {
        out.back().C += r.C;
        out.back().h1 = h + 1;
      } else {
        out.push_back({h, h + 1, r.row0, r.pos, r.C, 0, 0, 0});
      }
    }
    for (PlePrompt& p : out) {
      const auto local = [&](uint32_t row) { return std::clamp(row, p.row0, p.row0 + p.C) - p.row0; };
      p.a = p.g = local(own.first);
      p.b = local(own.end());
      if (p.a == 0 || p.a == p.b) continue;
      p.g = p.a - std::min(p.a, kTpPleHalo);
      for (uint32_t h = p.h0; h < p.h1; ++h) {
        const uint32_t end = runs_[h].row0 + runs_[h].C - p.row0;
        if (end > p.a && end <= p.b) p.g = std::min(p.g, end - std::min(end, kPleRing));
      }
    }
    return out;
  }
  Fiber::Crossing halo(uint32_t u) const {
    std::vector<Fiber::Copy> rows;
    for (uint32_t to = 0; to < cards_; ++to)
      for (const PlePrompt& p : ple_prompts(to))
        if (p.g < p.a) rows.append_range(cut_.from_owners({p.row0 + p.g, p.a - p.g}, to));
    return cross::owned(cross::kHalo, u, cross::kResidual, 0, size_t(d_.hc_n()) * 2, std::move(rows), false);
  }
  // Each prompt's convolution ring from the card that computed its last row
  uint32_t ring_owner(const PlePrompt& p) const {
    return cut_.owner(p.row0 + p.C - 1);
  }
  Fiber::Crossing conv_rings(uint32_t u) const {
    std::vector<Fiber::Copy> rows;
    const std::vector<PlePrompt> prompts = ple_prompts(rank_);
    for (uint32_t i = 0; i < prompts.size(); ++i)
      for (uint32_t to = 0; to < cards_; ++to)
        if (const uint32_t from = ring_owner(prompts[i]); from != to)
          rows.push_back({from, to, {i, 1}, Fiber::Kind::Finished});
    return cross::owned(cross::kConvRing, u, cross::kConvLanding, 0, ple_ring_bytes(), std::move(rows), false);
  }
  void* ring_landing(uint32_t prompt) const { return static_cast<uint8_t*>(t_.ple_ring) + prompt * ple_ring_bytes(); }
  // The Controls of those rows (Q4PromptChunk::pctl), written before the chunk's first command: a prompt's at its first
  // PLE row, and one more a run for its ring, the prompt's rows up to the run's end.
  void fill_ple() {
    if (!rsplit_ || !d_.has_ple()) return;
    const std::vector<PlePrompt> prompts = ple_prompts(rank_);
    for (uint32_t i = 0; i < prompts.size(); ++i) {
      const PlePrompt& p = prompts[i];
      k_.pctl[i] = *runs_[p.h0].ctl;
      k_.pctl[i].pos = p.pos + p.g;
      k_.pctl[i].n_active = p.b - p.g;
      for (uint32_t h = p.h0; h < p.h1; ++h) {
        mqb::blocks::Control& c = k_.pctl[runs_.size() + h];
        c = *runs_[p.h0].ctl;
        c.pos = p.pos;
        c.n_active = runs_[h].row0 + runs_[h].C - p.row0;
      }
    }
  }
  // The PLE block over this card's PLE rows, prompt after prompt. The gather and the key||value projection of the first
  // read no H and run while the halo crosses.
  void ple_split(const Q4Layer& L, uint32_t u) {
    require(bool(L.ple), "the PLE layer holds no PLE block");
    const std::vector<PlePrompt> prompts = ple_prompts(rank_);
    const Fiber::Crossing rows_before = halo(u), rings = conv_rings(u);
    bool landed = false;
    for (uint32_t i = 0; i < prompts.size(); ++i) {
      const PlePrompt& p = prompts[i];
      select(runs_[p.h0]);
      run_.C = rows_ = p.C;
      ple_now_ = p;
      ple_ctl_ = &k_.pctl[i];
      if (p.a < p.b) {
        for (uint32_t h = p.h0 + 1; h < p.h1; ++h)
          if (runs_[h].ple.ready) cx_.wait_event(runs_[h].ple.ready);
        ple_kv(L);
      }
      // the other cards' rows have landed; this card's have left, as the conv adds to them in place
      if (!std::exchange(landed, true)) at_->arrive(rows_before);
      if (p.a < p.b) ple_mix(L);
      // The rings run by run: a card that did not compute a run's last rows writes its id ring here and takes the
      // convolution ring behind the last run from the card that did (peer_rows)
      for (uint32_t h = p.h0; h < p.h1; ++h) {
        ple_ring(&k_.pctl[runs_.size() + h]);
        const uint32_t last = runs_[h].row0 + runs_[h].C - 1;
        if (k_.after) k_.after(h, d_.ple_layer, true, cut_.owner(last) == rank_);
      }
      if (cut_.owner(p.row0 + p.C - 1) == rank_)
        cx_.copy(ring_landing(i), b().ple_conv_ring(), ple_ring_bytes());
    }
    select(whole_);
    at_->send(rings);
  }
  void tp_hc(uint32_t u) {
    const uint32_t l = u / 2;
    const Q4Layer& L = part_.layer(l);
    cx_.layer(l);
    if (u % 2 == 0) {
      loaded(l, L);
      if (l == d_.ple_layer) ple_split(L, u);   // tp_pre combined: nothing pending
      const uint32_t ops = fin_ops(l, false);
      const bool ab = !d_.is_qsa(l) && (ops & mqb::prefill::kQ4MixerX);   // a||b below
      if (ab) relay_ = matrix(L.gdn_ab);
      hc_mix(L.hc_attn, true, ops);
      if (ab) {
        ab_ = xat(tp_ab_at(d_, R_, run_.C, rank_));
        tiled_gemm(matrix(L.gdn_ab), reinterpret_cast<float*>(ab_ + r0_ * size_t(kernels::linear::kPfAbPitch) * 4), xo_(), mine_);
      }
      if (ops) fin_operands(ops);
      // layer l - 1's tap: this read, this card's rows (tap_span)
      if (tapped() && kernels::drafter::taps_at_read(sh()) && l > 0) tap(l - 1);
    } else {
      if (!d_.dense()) relay_ = matrix(L.router);
      hc(L.hc_mlp, true, fin_ops(l, true));
    }
    // x's rows, and the int8 operands the fin's fp32 rows made of them (fin_operands), to the peer. Where qkv||z reads
    // those operands, a||b alone reads a GDN layer's bf16 x: this card ran it over its rows, for both cards' heads, and
    // sends a||b's rows in x's place (1 KiB a row for x's 2 x hidden bytes). It runs right after the fin's GEMM, before
    // the operands: both GEMMs run in 256 registers and linear_prompt_int8_quant in 128, and the card drains to switch between the
    // two, for longer while its rows cross to the peer. A MoE block whose experts, the shared one too, read those
    // operands reads no bf16 x at all (each card routes its own rows): it does not cross
    std::vector<cross::Block> x;
    if (u % 2 == 0 && !d_.is_qsa(l) && (fin_ops(l, false) & mqb::prefill::kQ4MixerX)) {
      // a||b's rows land in the receiver's rows of xf, which no fin of its writes (tp_ab_at)
      const size_t row = size_t(kernels::linear::kPfAbPitch) * 4, at = r0_ * row;
      x.push_back({cross::kXRows, cross::kXRows, tp_ab_at(d_, R_, run_.C, rank_) + at,
                   tp_ab_at(d_, R_, run_.C, peer()) + at, mine_ * row});
    } else if (!(u % 2 && moe_reads_i8(l))) {
      x.push_back(same(cross::kXRows, xo_(), size_t(mine_) * d_.hidden * 2));
    }
    fin_pieces(fin_ops(l, u % 2), x);
    send(cross::kOwnRows, u, x);
    if (u % 2 && !d_.dense()) {   // the router over this card's rows while their x crosses, then their route rows
      route(l, L, xo_(), mine_, r0_);
      send(cross::kRouteRows, u,
           {{cross::kLayerRoutes, cross::kRouteLanding, pf_route_at(l, R_) + size_t(r0_) * kRouteWords * 4,
             size_t(r0_) * kRouteWords * 4, size_t(mine_) * kRouteWords * 4}});
    }
  }
  // The block behind its first part: a mixer behind its first linears; an MoE behind its first product, an int3 layer's
  // behind the peer's half of the rotation block across the cut, which moe_up sent on the copy engine: the rotation, the
  // down and the combine.
  void rest(uint32_t u) {
    const uint32_t l = u / 2;
    cx_.layer(l);
    if (u % 2 == 0) return mixer_rest(l, part_.layer(l));
    // the other card's words; and its own have left: they are written over behind this part
    if (d_.forms.int3(l)) arrived(cross::kRotation, u);
    moe(l, part_.layer(l), MoePart::Second);
    pending_layer_ = int(l);
  }
  // The exchange with the other cards (model/qwen4/exchange.h names the groups and buffers; the signals, waits and
  // copies are UbersMeerFiber::Exchange's). `at`: this card at the chunk's crossings while one of its stages
  // is recorded.
  void cross_at(Fiber::Exchange::At* at) { at_ = at; }
  // This card's start of a buffer of the crossings.
  void* cross_base(uint32_t buffer) const { return q4_cross_base(p_, t_, buffer); }
  // Unit u's rows of a group, written by this card's launches so far, go to the cards the group names.
  void send(cross::Group group, uint32_t u, const std::vector<cross::Block>& blocks) {
    at_->send(cross::crossing(group, u, cards_, blocks));
  }
  // The launches behind this read the other cards' rows of the group (and, of a group whose rows this card writes
  // again right behind, write over the ones it sent).
  void arrived(cross::Group group, uint32_t u) { at_->arrive(cross::crossing(group, u, cards_, {})); }
  // `bytes` from `from` on in this card's buffer, into the same place of the receiver's.
  cross::Block same(cross::Buffer buffer, const void* from, size_t bytes) const {
    const size_t at = size_t(static_cast<const uint8_t*>(from) - static_cast<const uint8_t*>(cross_base(buffer)));
    return {buffer, buffer, at, at, bytes};
  }
  // The split indexer's second part, behind both cards' block(u): the unit's attention and o_proj, with
  // the wait for the peer's selection rows. Over the copy engine the rows this card selected attend before that wait:
  // a row's attention reads its own selection row alone, so the card computes while the peer's rows cross. Nothing when
  // the unit was not a split QSA mixer.
  void tp_rest() {
    if (!attend_) return;
    attend_ = false;
    const uint32_t l = unit_ / 2;
    cx_.layer(l);
    if (!p_.overlap) {
      arrived(cross::kSelection, unit_);
      attend_rows(l);
      attend_out(l);
      return;
    }
    const auto [r0, r1] = tp_selected_rows(d_, run_.C, rank_);
    const auto [p0, p1] = tp_selected_rows(d_, run_.C, peer());
    attend_dense(l);
    attend_sparse(l, r0, r1);
    arrived(cross::kSelection, unit_);
    // the peer's rows landed as their blocks: sparse_attention_select_unpack(list, pos0, rows) in place
    launch(kc_(kernels::sparse_attention::pf_qsa_variant(R_, false, sh()), "sparse_attention_select_unpack"), 1, p1 - p0, 1,
           {PtrArg(static_cast<uint8_t*>(lists_(d_.qsa_before(l))) + size_t(p0) * kListRow * 4), arg_val(run_.pos + p0),
            arg_val(p1 - p0)});
    attend_sparse(l, p0, p1);
    mqb::prefill::profile_wait(cx_, Phase::kAttnFlash);
    attend_out(l);
  }
  // The other card's half of the unit before: the next combine folds both slices of the slot.
  void tp_wait() {
    const uint32_t u = unit_ - 1;
    cx_.layer(u / 2);
    arrived(cross::kSums, u);
    fold_ = t_.fold[u & 1u];
    if (i8_sums_) add_halves(u);
  }
  // Under the row split another card's head reads this card's rows too (mtp_pass)
  bool head_elsewhere() const { return p_.head && rsplit_ && !run_.head; }
  // Every block of a chunk on one card.
  void whole_chunk() {
    for (uint32_t u = 0; u < 2 * d_.layers; ++u) unit(u);
    end();
  }
  // One unit of a chunk on several.
  void record(const ChunkUnit& now) {
    const uint32_t u = now.block;
    switch (now.part) {
      case ChunkUnit::Part::Whole: return unit(u);
      case ChunkUnit::Part::Residual:
        start(u);
        if (!rsplit_) return gated(u);
        tp_pre(u);
        return tp_hc(u);
      case ChunkUnit::Part::Block:
        block(u);
        return tp_rest();
      case ChunkUnit::Part::First: return block(u, true);
      case ChunkUnit::Part::Rest:
        rest(u);
        return tp_rest();
    }
  }

  // The last rows of the prompts that end in the chunk (Q4PfRun::last_at), before anything is folded into them: H, the pending
  // rows (two cards' partials side by side, their sum, or one card's row) and the inject weights. Under the row split
  // the card that folds a row holds all of it and sends it to the others.
  void keep_last() {
    const size_t place = q4_last_row_bytes(d_), hrow = size_t(d_.hc_n()) * 2, row = size_t(d_.hidden) * 2;
    const Fiber cut = rsplit_ ? cut_ : Fiber::whole(cards_, run_.C);
    std::vector<Fiber::Copy> rows;
    for (const Q4PfRun& r : runs_) {
      if (r.last_at == Q4PfRun::kGoesOn) continue;
      const uint32_t end = r.row0 + r.C - 1;   // the prompt's last row in the chunk
      if (rsplit_)
        for (uint32_t to = 0; to < cards_; ++to)
          if (cut.owner(end) != to)
            rows.push_back({cut.owner(end), to, {r.last_at, 1}, Fiber::Kind::Finished});
      if (rsplit_ && cut.owner(end) != rank_) continue;
      uint8_t* const to = static_cast<uint8_t*>(p_.kept) + r.last_at * place;
      cx_.copy(to, static_cast<const uint8_t*>(H_()) + end * hrow, hrow);
      if (tp_ && i8_sums_)
        cx_.copy(to + hrow, static_cast<const uint8_t*>(slices_) + end * row, row);
      else if (tp_)
        for (uint32_t q = 0; q < 2; ++q)
          cx_.copy(to + hrow + q * row, reinterpret_cast<const uint16_t*>(fold_) + (size_t(q) * R_ + end) * d_.hidden, row);
      else if (d_.dense())
        cx_.copy(to + hrow, static_cast<const uint8_t*>(slices_) + size_t(end) * pf_ld(d_.hidden) * 4, 2 * row);
      else
        cx_.copy(to + hrow, static_cast<const uint8_t*>(y_()) + end * row, row);
      cx_.copy(to + hrow + 2 * row, static_cast<const uint8_t*>(inj_()) + size_t(end) * d_.hc * 4, size_t(d_.hc) * 4);
    }
    if (rows.empty()) return;
    const Fiber::Crossing c =
        cross::owned(cross::kLastRows, 2 * d_.layers - 1, cross::kKept, 0, place, std::move(rows), true);
    at_->send(c);
    at_->arrive(c);
  }
  // The tapped rows the other cards computed, to the first, which takes them
  void cross_taps() {
    if (!rsplit_ || !p_.tap_layers) return;
    const size_t row = size_t(tap_stride()) * 2;
    std::vector<Fiber::Copy> rows;
    for (const Q4PfRun& r : runs_) {
      if (!r.taps || r.tap0 >= r.C) continue;
      const uint32_t staged = uint32_t((static_cast<const uint8_t*>(r.taps) - static_cast<const uint8_t*>(p_.tap_rows)) / row);
      const uint32_t first = r.row0 + r.tap0;
      for (Fiber::Copy c : cut_.from_owners({first, r.C - r.tap0}, 0)) {
        c.rows.first = staged + (c.rows.first - first);
        rows.push_back(c);
      }
    }
    if (rows.empty()) return;
    const Fiber::Crossing c =
        cross::owned(cross::kTaps, 2 * d_.layers - 1, cross::kTapRows, 0, row, std::move(rows), true);
    at_->send(c);
    if (rank_ == 0) at_->arrive(c);
  }
  // the layer walk's gated residuals read the slabs made at load, where they exist, on the up-mix GEMM's path: the same
  // words a chunk unpacks
  bool hc_resident() const {
    return part_.hc_slab && (rows_ > mqb::prefill::kPfSmallMaxRows || rsplit_ || part_.hc_up_i8);
  }
  // The one other card of the two (check() holds the number).
  uint32_t peer() const { return 1 - rank_; }
  void check() {
    require(whole_.C > 0 && whole_.C <= R_, "C = " + std::to_string(whole_.C) + " is outside (0, the walk's " + std::to_string(R_) + " rows]");
    uint32_t total = 0;
    for (const Q4PfRun& r : runs_) {
      require(r.row0 == total && r.C > 0 && r.b && r.ctl && (r.head != nullptr) == (whole_.head != nullptr) &&
                  size_t(r.pos) + r.C <= r.b->max_len && r.ids == whole_.ids + r.row0,
              "a chunk's runs are back to back, each its buffers and Control, within max_len, every one with the head's "
              "pass or none");
      require((r.media.pos3 != nullptr) == sh().mrope, "a chunk of " + d_.name + (sh().mrope ? " without its rotary positions"
                                                                                        : " with pictures: its binaries take none"));
      total += r.C;
    }
    // The descriptor's shape set (shapes_of matched its widths) and what every set's binaries bake besides.
    require(kernels::shapes_of(d_) != nullptr, d_.name + "'s widths are no built shape set (kernels::kShapeSets)");
    require(d_.head_dim == kernels::kFlashNext.head_dim && d_.gdn_head == kernels::kGdnHd &&
                d_.rope_dims == kernels::delta::kRopeDims && d_.conv_taps == kernels::delta::kConvTaps,
            "the descriptor is not its shape set's (" + d_.name + "); the kernels bake it");
    require(&s_.desc == &c_ || s_.desc.layers == d_.layers, "the prefill scratch was sized for another descriptor");
    require(s_.max_len == b().max_len, "the prefill scratch's score rows were sized for another max_len");
    if (tp_) {   // the card's buffers are one card's placement at the card's shapes
      require(cards_ == kTpCards,
              "Qwen4's prompt pass among cards is built for two: its fold adds two cards' parts, a rotated layer's words "
              "and a split chunk's rows cross to the one other card");
      require(m_.placement.tp && &b().desc == &c_ && part_.first == 0 && part_.end == d_.layers &&
                  (b().holds_ple() || !d_.has_ple()),
              "a tensor-parallel chunk without the tp placement, the card's buffers or every layer's half");
      require(t_.fold[0] && t_.fold[1] && t_.yf, "a tensor-parallel chunk without its fold slots or down rows");
      require(d_.forms.shared == model::Q4Form::Int4, "a tensor-parallel chunk runs the int4 shared expert");
      if (split_)
        require(k_.rctl && (t_.packed || !p_.overlap),
                "a tensor-parallel chunk without its row Control or its packed selection rows");
      if (rsplit_)
        require(tp_rsplit_rows(d_, run_.C) && t_.x && s_.y.size() >= size_t(run_.C) * d_.ple_e() * 2 && t_.routes &&
                    (!d_.has_ple() || (k_.pctl && t_.ple_ring)),
                "the gated residuals split by rows on a chunk without whole halves, its x rows or its landings");
    } else {
      require(part_.device == b().device && part_.first == 0 && part_.end == d_.layers,
              "the loaded part and the buffers are not the same device's");
      require(bool(part_.embed), "the device holds no embedding");
      if (b().holds_ple())
        require(m_.ple.ptrs != nullptr, "the PLE layer's device holds no pointer table");
    }
    require(R_ <= s_.rows, "the walk's rows exceed the scratch's");
    const PrefillSizes ps = prefill_sizes(c_, b().max_len, s_.rows);
    require(s_.partials.size() == ps.partials && s_.xg.size() == ps.xg &&
                s_.routes.size() == ps.routes && s_.lists.size() == ps.lists && s_.scores.size() == ps.scores &&
                s_.slab.size() == ps.slab && s_.gdn.size() == ps.gdn,
            "the prefill scratch is not prefill_sizes'");
    require(ps.hdr == size_t(kernels::experts::pf_hdr::words()) * 4, "the sort's header width moved");
    if (run_.head) {   // the head's pass
      require(part_.mtp && part_.mtp_fc && b().rope(part_.rope) && p_.head_R && run_.head_ctl,
              "the MTP head's prefill pass without the head, its fc block, the RoPE table or its buffers");
      require(p_.head_R->size() >= mtp_prefill_R_bytes(d_, R_), "the head's R rows are shorter than [rows + 1][10240]");
      require(s_.xg.size() >= size_t(R_) * (d_.hc_n() + d_.hidden) * 2 &&
                  s_.o.size() >= size_t(R_) * d_.hidden * 4 && s_.partials.size() >= size_t(R_) * d_.hc * d_.hidden * 4,
              "the prefill scratch does not hold the head's fusion rows (xh / xe in xg, fe in o, fh in partials)");
    }
  }

  // The descriptor's shape set: every binary's name (check() refuses a descriptor of none).
  const kernels::ShapeSet& sh() const { return kernels::shapes(d_); }
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<mqb::prefill::KernelArg> args) {
    cx_.launch(k, gx, gy, gz, args);
  }
  // a block's launches, the time of `phase`
  mqb::prefill::BlockLaunches go(std::optional<Phase> phase = {}) { return mqb::prefill::block_launches(cx_, phase); }
  // the hyper-connection fin's launch: `args`, then its fp32 operand arguments for `ops` (fin_ptrs), whose values live
  // in this frame until the launch has copied them
  void launch_fin(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<mqb::prefill::KernelArg> args,
                  uint32_t ops) {
    std::array<const void*, 3> p{};
    const size_t np = fin_ptrs(ops, p);
    std::array<mqb::prefill::KernelArg, 24> a;
    size_t n = 0;
    for (const mqb::prefill::KernelArg& x : args) a[n++] = x;
    for (size_t i = 0; i < np; ++i) a[n++] = mqb::prefill::KernelArg{&p[i], sizeof(const void*)};
    cx_.launch(k, gx, gy, gz, std::span<const mqb::prefill::KernelArg>(a.data(), n));
  }
  const void* ctrl() const { return ctrl_; }   // the device's Control, or the head's for its pass
  std::string kv_name(const std::string& v) const { return b().pages ? kernels::kv_paged(v) : v; }
  // A binary that reads or writes the KV: with several requests its paged twin (kernels::kv_paged), the request's page
  // table set as argument `pages_at` - its last - before launch() sets the others (a launch captures them all).
  // `rpos`: the _MR binary's last argument, the chunk's rotary positions (after the page table).
  // The block sets the arguments before `pages_at`.
  auto kv_binary(uint32_t pages_at, bool rpos = false) {
    return [this, pages_at, rpos](const std::string& v, const char* entry) -> l0::Kernel& {
      l0::Kernel& k = kc_(kv_name(v), entry);
      if (b().pages) k.arg_ptr(pages_at, b().pages);
      if (rpos) k.arg_ptr(pages_at + (b().pages ? 1 : 0), run_.media.pos3);
      return k;
    };
  }
  mqb::blocks::CacheRows cache(uint32_t l) const {
    if (!d_.kv8) return {b().k_layer(l), b().v_layer(l)};
    return {b().k_layer(l), b().v_layer(l), b().k_scale_layer(l), b().v_scale_layer(l)};
  }
  // The int8 prompt pass over the int8 cache scores a QSA layer's rows in int8 when the chunk has no dense rows (their
  // flash reads the bf16 q): Qwen3.8's KV8_I8S
  bool i8s() const { return d_.pf_int8 && d_.kv8 && dense() == 0; }
  // the W8A16 export's expert binaries: the int4 names' _X8 builds (kernels::experts::x8_variant)
  std::string x8(const std::string& v) const { return d_.forms.int8() ? kernels::experts::x8_variant(v) : v; }

  // One linear over the chunk (mqb::blocks::PromptLinear) into `out` at pitch `ld`: per slab of 1024 columns, the last one
  // zero-padded to whole 256, `unpack` then the product. `unpacked`: the slabs made before. Rows past kPfC take the
  // products' work-groups columns first: past one wave a slab, the plain order reads each row block of x once a wave,
  // not once a slab.
  template <class Unpack>
  void product(const mqb::blocks::Matrix& w, const void* x, uint32_t rows, void* out, uint32_t ld, mqb::blocks::Sums sums,
               const void* unpacked, Unpack&& unpack) {
    require(w.K % 64 == 0 && w.N % 16 == 0, "a linear is not whole k-groups / tiles");
    require(unpacked || s_.slab.size() >= size_t(w.K) * pf_slab_width(w.N, 0) * 2, "the slab buffer is smaller than [K][slab]");
    const bool silu = sums == mqb::blocks::Sums::Silu;
    // a short chunk reads the int4 words directly
    mqb::blocks::PromptLinear l{.w = w, .direct_most = silu ? 0 : direct_rows(), .slab = s_.slab.ptr(), .unpacked = unpacked};
    l.product.out = sums;
    if (wide_) l.product.order = mqb::blocks::DenseProduct::Order::Columns;
    if (silu && rows > mqb::prefill::kPfSmallMaxRows) l.product.silu_table = kc_.silu_table(cx_);
    l.record(kc_, go(Phase::kSlabGemm), unpack, rows, R_, x, out, ld);
  }
  // the settings' prompt.direct_rows on this many cards
  uint32_t direct_rows() const { return q4_settings(d_).prompt.direct_rows->at(cards_).rows; }
  // Columns [n0, n0 + ns) of an int4 weight as bf16 [K][ns]
  auto int4_columns(const mqb::blocks::Matrix& w) {
    return [this, w](void* to, uint32_t n0, uint32_t ns) {
      int4_slab(kc_, go(Phase::kSlabDequant), w, to, n0, ns, wide_);
    };
  }
  // A bf16 linear {K, N} over tiles at `w`, its columns laid out by `slab`: linear_unpack_bf16, or a hyper-connection
  // block's from its int8 form (residual_hyper_slab_i8, residual_hyper_up_slab_i8) - (w, slab, n0, ns), grid (ns / 16, K / 8). A few slabs
  // that fit the buffer together are all made first, side by side, then the GEMMs: the slab kernel runs in 128
  // registers and the GEMM in 256, and the card drains and switches between the two.
  void bf16_linear(l0::Kernel& slab, const void* w, uint32_t K, uint32_t N, const void* x, void* out, uint32_t ld,
                   mqb::blocks::Sums sums = mqb::blocks::Sums::F32) {
    require(ld >= pf_ld(N), "the output pitch does not hold the padded columns");
    const auto columns = [&](void* to, uint32_t n0, uint32_t ns) {
      launch(slab, ns / 16, K / 8, 1, {PtrArg(w), PtrArg(to), arg_val(n0), arg_val(ns)});
    };
    size_t cols = 0;
    for (uint32_t n0 = 0; n0 < N; n0 += pf_slab_width(N, n0)) cols += pf_slab_width(N, n0);
    const bool all = s_.slab.size() >= size_t(K) * cols * 2;
    if (all) {
      cx_.group({w}, [&] {
        for (uint32_t n0 = 0; n0 < N; n0 += pf_slab_width(N, n0))
          columns(s_.slab.as<uint16_t>() + size_t(n0) * K, n0, pf_slab_width(N, n0));
      });
      mqb::prefill::profile_wait(cx_, Phase::kSlabDequant);
    }
    product({.form = mqb::blocks::Matrix::Form::Bf16, .K = K, .N = N, .data = w}, x, rows_, out, ld, sums,
            all ? s_.slab.ptr() : nullptr, [&](void* to, uint32_t n0, uint32_t ns) {
              columns(to, n0, ns);
              mqb::prefill::profile_wait(cx_, Phase::kSlabDequant);
            });
  }
  l0::Kernel& bf16_slab(uint32_t K, uint32_t N) { return kc_(kernels::linear::pf_bf16_slab_shape_variant(K, N),
      "linear_unpack_bf16"); }
  // MoE-model prefill a bf16 tiled [N][K] weight (the router, a||b) by linear_prompt_bf16_T0 - linear_prompt_rows_bf16_wide_slab
  // re-lays it into the slab buffer, then rows_ rows of x at pitch pf_route_slab_pitch(N) into out. Judged, not
  // bitwise: the sums are DPAS's, not the GEMV's order.
  void tiled_gemm(const mqb::blocks::Matrix& w, float* out, const void* x = nullptr, uint32_t rows = 0) {
    const uint32_t N = w.N, K = w.K;
    require(w.form == mqb::blocks::Matrix::Form::Bf16 && s_.slab.size() >=
        size_t(K) * kernels::linear::pf_route_slab_pitch(N) * 2,
            "a tiled GEMM's weight is not bf16 or does not fit the slab buffer");
    if (std::exchange(relaid_, nullptr) != w.data) relay(w);
    const uint32_t pitch = kernels::linear::pf_route_slab_pitch(N);
    mqb::blocks::DenseProduct{.K = K}.record(kc_, go(), rows ? rows : rows_, R_, x ? x : x_(), s_.slab.ptr(), pitch, out, pitch);
  }
  void relay(const mqb::blocks::Matrix& w) {
    mqb::prefill::route_slab(cx_, kc_, w.data, w.N, w.K, s_.slab.as<uint16_t>());
  }
  // The gated residual's activations (`act`: a launch from down_f32 into h, 128 registers) with relay_'s slab beside
  // them: the re-lay reads the weight alone and is short, so it hides behind the activations, and the GEMM that reads
  // the slab then follows the fin's without a 128-register launch between the two. Only where the residual's own slabs
  // were made at load (`resident`): the slab buffer is free until that GEMM. Otherwise tiled_gemm re-lays it itself.
  template <class F>
  void act_and_relay(bool resident, F&& act) {
    const std::optional<mqb::blocks::Matrix> w = std::exchange(relay_, std::nullopt);
    if (!resident || !w) return act();
    cx_.group({}, [&] {
      act();
      relay(*w);
    });
    relaid_ = w->data;
  }
  // the linear runs as the int8 walk's (int8_linear)
  bool i8_linear(const mqb::blocks::Matrix& w) const { return s_.i8 && w.form == mqb::blocks::Matrix::Form::Int4; }
  // `quantised`: x is already the int8 walk's xq / xs (delta_prompt_head_quant or attention_prompt_gate_quant wrote them); `x8`: x's
  // int8 rows and scales elsewhere (fin_operands', mixer_in)
  using X8 = std::pair<const void*, const float*>;
  void linear(const mqb::blocks::Matrix& w, const void* x, void* out, uint32_t ld, bool bf16_out = false,
              bool quantised = false, X8 x8 = {}) {
    const bool i4 = w.form == mqb::blocks::Matrix::Form::Int4;
    require(i4 ? ((w.layout == 0 || (w.layout == 4 && d_.forms.int8())) && w.scales)
               : w.form == mqb::blocks::Matrix::Form::Bf16,
            "a Qwen3.8-Flash-Next dense linear is int4 GPTQ layout 0 (the W8A16 export's int8 layout 4) with its "
            "scales, or bf16 tiled");
    require(i4 == (d_.forms.dense == model::Q4Form::Int4), "the linear's form is not the descriptor's dense arm");
    require(!(quantised || x8.first) || (s_.i8 && i4), "activations quantised for a linear outside the int8 walk");
    const auto cached = part_.mixer_weights.find(w.data);   // its slabs made at load
    const void* const unpacked = cached == part_.mixer_weights.end() ? nullptr : cached->second;
    const mqb::blocks::Sums sums = bf16_out ? mqb::blocks::Sums::Bf16 : mqb::blocks::Sums::F32;
    if (s_.i8 && i4)
      int8_linear(w, x, out, ld, sums, quantised, x8, unpacked);
    else if (i4)
      product(w, x, rows_, out, ld, sums, unpacked, int4_columns(w));
    else
      bf16_linear(bf16_slab(w.K, w.N), w.data, w.K, w.N, x, out, ld, sums);
  }
  // desc.pf_int8: the rotated int8 product (mqb::blocks::PromptInt8, mqb/prefill/int8.h's scales) into `out` at pitch
  // ld, over pad256 of the chunk's rows. `unpacked`: the weight's int8 slabs made at load (prepare_mixer_slabs).
  // `quantised`: the producer wrote the rows into xq / xs (delta_prompt_head_quant, attention_prompt_gate_quant).
  void int8_linear(const mqb::blocks::Matrix& w, const void* x, void* out, uint32_t ld, mqb::blocks::Sums sums, bool quantised,
                   X8 x8, const void* unpacked) {
    mqb::prefill::Int8State& q = *s_.i8;
    const uint32_t Mp = pf_pad256(rows_), Kq = mqb::prefill::int8_padded_k(w.K);
    require(Mp <= R_ && Kq <= q.max_k() && q.chunk_cap() >= R_, "an int8 linear outside the int8 walk's rows or K");
    require(w.N % 256 == 0, "an int8 linear's last slab is padded");
    require(!quantised || w.K == Kq, "a quantised linear's K is not whole rotation blocks");
    const std::pair<l0::Mem, l0::Mem>& sc = q.scales(cx_, kc_, w);   // prepare_pf_int8's
    if (!quantised && !x8.first)
      mqb::blocks::RotatedRows{w.K}.record(kc_, go(Phase::kI8Quant), Mp, x, q.signs_f32(Kq).ptr(), q.xq().ptr(),
                                       q.xs().ptr());
    const mqb::blocks::PromptInt8 l{.weight = {w, q.sign_bits(Kq).ptr(), sc.second.ptr()},
                               .scales = sc.first.ptr(),
                               .out = sums,
                               .slab = q.w8_slab().ptr(),
                               .unpacked = unpacked};
    l.record(kc_, [&](l0::Kernel& k, uint32_t gx, uint32_t gy) {
      go(k.name() == "linear_prompt_int8_requant" ? Phase::kI8Requant : Phase::kI8Gemm)(k, gx, gy);
    }, Mp, x8.first ? x8.first : q.xq().ptr(), x8.first ? x8.second : q.xs().ptr(), out, ld);
  }

  // residual_hyper_combine_norm(ctrl, H, src, inj, norm_w, xn) at M = the scratch's rows, grid (4, C): folds what is pending, then (norm)
  // the grouped norm with `w`. Under the row split this card's rows: H, the fold, inj and x from r0_, xn from row 0.
  // `rs`: the _RS form, each row's four rstd in xn's place (kernels::residual::pf_hc_norm_load: the GEMMs normalise H as they load)
  void combine(HcSrc src, bool norm, const float* w, bool rs = false) {
    const void* sp = H_();   // _X reads nothing
    if (src == HcSrc::Embed) sp = xo_();
    // S 1 (slices_: the partials), or tp's two (each slice at the walk's pitch R_:
    // offset by the first row; the MoE's bf16, the mixers' and a dense MLP's fp32)
    if (src == HcSrc::Slices) sp = tp_ ? static_cast<const void*>(fold_ + size_t(r0_) * d_.hidden) : slices_;
    if (src == HcSrc::Halves) sp = reinterpret_cast<const uint16_t*>(fold_) + size_t(r0_) * d_.hidden;
    if (src == HcSrc::Y) sp = y_slices_ ? static_cast<const uint16_t*>(slices_) + size_t(r0_) * d_.hidden : y_();
    const std::string v = (tp_ && (src == HcSrc::Slices || src == HcSrc::Halves)
                               ? kernels::residual::tp_pf_fold_variant(norm, R_, src == HcSrc::Halves, sh())
                               : kernels::residual::pf_hc_combine_norm_variant(src, norm, R_, sh())) +
                          (rs ? "_RS" : "");
    if (moe_route_) {
      const std::string v = kernels::residual::pf_hc_combine_norm_variant(src, norm, R_, sh()) + "_MOE" + (rs ? "_RS" : "");
      launch(kc_(v, "residual_hyper_combine_norm"), 1, rows_, 1,
             {PtrArg(ctrl()), PtrArg(Ho_()), PtrArg(s_.xg.ptr()), PtrArg(injo_()), PtrArg(w), PtrArg(s_.xn.ptr()),
              PtrArg(moe_route_), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr())});
      moe_route_ = nullptr;
    } else {
      launch(kc_(v, "residual_hyper_combine_norm"), d_.hc, rsplit_ ? mine_ : rows_, 1,
             {PtrArg(ctrl()), PtrArg(Ho_()), PtrArg(sp), PtrArg(injo_()),
              PtrArg(w ? static_cast<const void*>(w) : s_.partials.ptr()), PtrArg(s_.xn.ptr())});
    }
    mqb::prefill::profile_wait(cx_, Phase::kNorm);
    // layer pending_layer_'s output is H now (under tp the MoE's partials arrive as the fold)
    if ((src == HcSrc::Y || tp_ || (src == HcSrc::Slices && d_.dense())) && pending_layer_ >= 0) {
      if (tapped() && !kernels::drafter::taps_at_read(sh())) tap(uint32_t(pending_layer_));
      pending_layer_ = -1;
    }
  }
  // The drafter's tap of layer l (Q4PfRun::taps), when it is one of its layers: drafter_tap_mean(H, out, rows, stride) - grid
  // (hidden / 256, C - r0); read at the next layer's attention input (kernels::drafter::taps_at_read), layer l + 1's x rows copied.
  // Each run's taps over its own rows of the chunk.
  void tap(uint32_t l) {
    const std::vector<uint32_t>& t = *p_.tap_layers;
    const auto it = std::find(t.begin(), t.end(), l);
    if (it == t.end()) return;
    const bool read = kernels::drafter::taps_at_read(sh());
    for (const Q4PfRun& r : runs_) {
      const auto [lo, hi] = tap_span(r);
      if (!r.taps || lo >= hi) continue;
      const size_t row = size_t(r.row0) + lo;
      launch(kc_(kernels::drafter::tap_mean_variant(sh(), read ? 1 : 0), "drafter_tap_mean"), d_.hidden / kernels::drafter::kTapMeanWg, hi - lo, 1,
             {PtrArg(read ? static_cast<const uint8_t*>(x_()) + row * d_.hidden * 2
                          : static_cast<const uint8_t*>(H_()) + row * d_.hc_n() * 2),
              PtrArg(static_cast<uint8_t*>(r.taps) +
                     (size_t(lo - r.tap0) * tap_stride() + size_t(it - t.begin()) * d_.hidden) * 2),
              arg_val(hi - lo), arg_val(tap_stride())});
    }
  }
  uint32_t tap_stride() const { return uint32_t(p_.tap_layers->size()) * d_.hidden; }   // a tapped row, in elements
  // the rows [lo, hi) of the run's tapped ones this card taps: under the gated residuals' row split only its own (the rows
  // whose H and x it computed), each card into its own staging at the rows' places
  std::pair<uint32_t, uint32_t> tap_span(const Q4PfRun& r) const {
    const auto local = [&](uint32_t row) { return std::clamp(row, r.row0, r.row0 + r.C) - r.row0; };
    return {std::max(r.tap0, local(r0_)), local(r0_ + mine_)};
  }
  bool tapped() const { return std::ranges::any_of(runs_, [](const Q4PfRun& r) { return r.taps != nullptr; }); }
  // A gated residual: combine_norm -> xn; the down||inject slab + linear_prompt_bf16 -> down_f32 (pitch ld: 512, 768 at q4d's 656
  // down rows); then the up-mix:
  // `gemm` (the chunk's walk) on the matrix engine - residual_hyper_up_act (ctrl, down_f32, a, inj) grid (C) -> the 640 bf16
  // activations in h and inj, the up linear's hi||lo slabs (residual_hyper_up_slab_i8, K 640) + linear_prompt_bf16 -> fp32 sums
  // [C][10240] in xg (h and xg are idle between the MoE blocks), residual_hyper_up_fin (ctrl, xg, xn, x) grid (2560 / 64, C)
  // -> x; else (the head's pass) residual_hyper_up_mix _D<pitch> _R (ctrl, down_f32, up, xn, x, inj), grid (2560 / kPfHcUpCols,
  // C / kPfHcUpRows) -> x and inj.
  // `ops` (fin_ops, the chunk walk's up-mix): the fp32 operands made from this fin's x - its fp32 rows too (the fin's
  // _F32 form), the experts' 64-column groups in its epilogue (_F32_Q64), then fin_operands.
  void hc(const mqb::loader::Slot& block, bool gemm = true, uint32_t ops = 0) {
    hc_mix(block, gemm, gemm ? ops : 0);
    if (gemm && ops) fin_operands(ops);
  }
  // The operands layer l's fin feeds from its fp32 x (pf_fp32): the mixer's (`mlp` false) or the MoE's
  uint32_t fin_ops(uint32_t l, bool mlp) const {
    if (!mlp) return pf_fp32(d_, mqb::prefill::kQ4MixerX) ? uint32_t(mqb::prefill::kQ4MixerX) : 0u;
    return (pf_fp32(d_, mqb::prefill::kQ4ExpertX) ? uint32_t(mqb::prefill::kQ4ExpertX) : 0u) |
           (tp_ && d_.forms.int3(l) && pf_fp32(d_, mqb::prefill::kQ4Int3) ? uint32_t(mqb::prefill::kQ4Int3) : 0u);
  }
  // layer l's experts, the shared one too, read x as the int8 rows and scales the fin's fp32 x gave (fin_operands)
  bool moe_reads_i8(uint32_t l) const {
    const uint32_t ops = fin_ops(l, true);
    return kernels::experts::pf_moe_i8(c_) && (ops & mqb::prefill::kQ4ExpertX) && (!d_.forms.int3(l) ||
        (ops & mqb::prefill::kQ4Int3));
  }
  // the fin binary's form for `ops`
  static std::string fin_form(uint32_t ops) {
    return ops & mqb::prefill::kQ4ExpertX ? "_F32_Q64" : ops ? "_F32" : "";
  }
  // chunk x's rows at byte offset `off` (pf_x_rows)
  uint8_t* xat(size_t off) const { return static_cast<uint8_t*>(x_()) + off; }
  // the fin's fp32 operand arguments, from this card's first row: xf, and with the experts' rows gq / gs; their count
  size_t fin_ptrs(uint32_t ops, std::array<const void*, 3>& p) const {
    if (!ops) return 0;
    const PfXRows xr = pf_x_rows(d_, R_);
    const size_t r0 = r0_, H = d_.hidden;
    p[0] = xat(xr.xf) + r0 * H * 4;
    if (!(ops & mqb::prefill::kQ4ExpertX)) return 1;
    p[1] = xat(xr.q) + r0 * H;
    p[2] = xat(xr.s) + r0 * (H / 64) * 4;
    return 3;
  }
  // After the fin over this card's rows, the operands of its fp32 x: the mixer's int8 rows (linear_prompt_int8_quant _F32: the
  // rotation, one scale a row, K zero-extended to whole 1024 blocks) for its first linear (x8_), an int3 layer's rotated
  // rows (experts_rotate_int3_x_quant) for the routed experts (xr8_); the experts' 64-column groups the fin wrote itself (xe8_).
  void fin_operands(uint32_t ops) {
    const PfXRows xr = pf_x_rows(d_, R_);
    const uint32_t H = d_.hidden, Kq = mqb::prefill::int8_padded_k(H), mine = rsplit_ ? mine_ : rows_;
    const size_t r0 = r0_;
    if (ops & mqb::prefill::kQ4MixerX) {
      launch(kc_(kernels::fp32_form(kernels::linear::pf_quant_had_variant(H), true), "linear_prompt_int8_quant"),
          pf_pad256(mine), 1, 1,
             {PtrArg(xat(xr.xf) + r0 * H * 4), PtrArg(s_.i8->signs_f32(Kq).ptr()), PtrArg(xat(xr.q) + r0 * Kq),
              PtrArg(xat(xr.s) + r0 * 4), arg_val(H)});
      mqb::prefill::profile_wait(cx_, Phase::kI8Quant);
      x8_ = true;
    }
    xe8_ = (ops & mqb::prefill::kQ4ExpertX) != 0;
    if (ops & mqb::prefill::kQ4Int3) {   // experts_rotate_int3_x_quant(xf, xqr, xsr) - grid (hidden / 128, rows)
      launch(kc_(kernels::experts::rot_x_quant_variant(sh()), "experts_rotate_int3_x_quant"), H / kernels::experts::kRotBlock, mine, 1,
             {PtrArg(xat(xr.xf) + r0 * H * 4), PtrArg(xat(xr.qr) + r0 * H), PtrArg(xat(xr.sr) + r0 * (H / 64) * 4)});
      mqb::prefill::profile_wait(cx_, Phase::kMoeGather);
      xr8_ = true;
    }
  }
  // the pieces of fin_operands' rows that cross with x's under the row split (tp_hc)
  void fin_pieces(uint32_t ops, std::vector<cross::Block>& ps) const {
    const PfXRows xr = pf_x_rows(d_, R_);
    const size_t r0 = r0_, n = mine_, H = d_.hidden, Kq = mqb::prefill::int8_padded_k(d_.hidden);
    const auto add = [&](size_t off, size_t row) { ps.push_back(same(cross::kXRows, xat(off) + r0 * row, n * row)); };
    if (ops & mqb::prefill::kQ4MixerX) {
      add(xr.q, Kq);
      add(xr.s, 4);
    }
    if (ops & mqb::prefill::kQ4ExpertX) {
      add(xr.q, H);
      add(xr.s, (H / 64) * 4);
    }
    if (ops & mqb::prefill::kQ4Int3) {
      add(xr.qr, H);
      add(xr.sr, (H / 64) * 4);
    }
  }
  void hc_mix(const mqb::loader::Slot& block, bool gemm, uint32_t ops) {
    const Q4HcOffsets o = q4_hc_offsets(d_, true);
    require(o.down_n == d_.hc_down_rows(), "the HC down||inject tiles are not {hc x hidden, the down rows}");
    const uint32_t ld = kernels::residual::pf_hc_down_ld(sh());
    const float* nw = reinterpret_cast<const float*>(at(block, o.norm));
    // the norm folded into the down's and the fin's loads (kernels::residual::pf_hc_norm_load): on the tail form's rows where its
    // 128-row work-groups fill the card, and the GEMMs' padded rows of H stay inside its R_ rows. Below that (a 2048-row
    // chunk) the down takes 64-row work-groups over xn, faster there. The int8 up slabs (l0-int8) keep xn: their fin is
    // bound by its arithmetic, which the norm on load adds to.
    const uint32_t mine = rsplit_ ? mine_ : rows_;
    // the int8 pass's up linear in int8 at every row count, so a row rounds alike in a chunk of any length
    const uint8_t* const up_i8 = gemm && part_.hc_up_i8 ? part_.hc_ups_i8.at(block.ptr()) : nullptr;
    const bool na = gemm && kernels::residual::pf_hc_norm_load(sh()) && mine > mqb::prefill::kPfSmallMaxRows &&
                    kernels::linear::pf_gemm_tail_m((mine + 127) / 128 * 128) == kernels::linear::kPfGemmTailM &&
                    !up_i8 &&
                    size_t(run_.row0) + r0_ + pf_pad256(mine) <= R_;
    combine(src_, true, nw, na);
    src_ = HcSrc::None;
    // the row split: the down, the activations and the up-mix over this card's rows (xn, down_f32 and h from row 0)
    const struct Rows {
      uint32_t& r;
      const uint32_t was;
      ~Rows() { r = was; }
    } rows_back{rows_, rows_};
    if (rsplit_) rows_ = mine_;
    // the block's slabs made at load (prepare_hc_slabs) on the up-mix's GEMM path: no slab launch a step (a chunk of
    // at most direct_rows() rows too: the down from its slab, the up one linear_prompt_bf16_short over its whole slab)
    const uint16_t* res = nullptr;
    if (gemm && (hc_resident() || (part_.hc_slab && rows_ <= direct_rows()))) {
      const auto it = part_.hc_slabs.find(block.ptr());
      require(it != part_.hc_slabs.end(), "a layer's hyper-connection block has no resident slabs");
      res = it->second;
    }
    const bool tail = kernels::residual::pf_hc_down_tail(sh());
    const uint32_t M = (rows_ + 127) / 128 * 128;
    const uint32_t wm = kernels::linear::pf_gemm_tail_m(M);   // 64-row work-groups where 128 leave cores idle
    if (rows_ > mqb::prefill::kPfSmallMaxRows && (tail || wm < kernels::linear::kPfGemmTailM)) {
      // the down columns alone with the inject columns as the tail atom (kernels::residual::pf_hc_down_tail), else the whole slab at
      // 64 rows a work-group: the slab as above
      const uint32_t ns = pf_slab_width(o.down_n, 0), K = d_.hc_n();
      if (!res) {
        launch(kc_(kernels::residual::pf_hc_slab_variant(sh()), "residual_hyper_slab_i8"), ns / 16, K / 8, 1,
               {PtrArg(at(block, o.down)), PtrArg(s_.slab.ptr()), arg_val(0u), arg_val(ns)});
        mqb::prefill::profile_wait(cx_, Phase::kSlabDequant);
      }
      const uint64_t z = 0;
      const void* b = res ? static_cast<const void*>(res) : s_.slab.ptr();
      if (na)
        launch(kc_(kernels::residual::pf_hc_na_variant(false, sh()), "linear_prompt_bf16"),
            M / kernels::linear::kPfGemmTailM, d_.hc_low / 256, 1,
               {PtrArg(Ho_()), PtrArg(b), PtrArg(s_.down_f32.ptr()), arg_val(M), arg_val(K), arg_val(d_.hc_low),
                arg_val(K), arg_val(ns), arg_val(ld), arg_val(z), arg_val(z), arg_val(z),
                PtrArg(s_.xn.ptr()), PtrArg(nw)});
      else {
        const uint32_t N = tail ? d_.hc_low : ns;
        launch(kc_(tail ? kernels::linear::pf_gemm_tail_variant(wm) : kernels::linear::pf_gemm_m64_variant(),
            "linear_prompt_bf16"), M / wm,
               N / 256, 1,
               {PtrArg(s_.xn.ptr()), PtrArg(b), PtrArg(s_.down_f32.ptr()), arg_val(M), arg_val(K), arg_val(N),
                arg_val(K), arg_val(ns), arg_val(ld), arg_val(z), arg_val(z), arg_val(z)});
      }
      mqb::prefill::profile_wait(cx_, Phase::kSlabGemm);
    } else {
      if (res)
        product({.form = mqb::blocks::Matrix::Form::Bf16, .K = d_.hc_n(), .N = o.down_n}, s_.xn.ptr(), rows_, s_.down_f32.ptr(),
                ld, mqb::blocks::Sums::F32, res, [](void*, uint32_t, uint32_t) {});
      else
        bf16_linear(kc_(kernels::residual::pf_hc_slab_variant(sh()), "residual_hyper_slab_i8"), at(block, o.down), d_.hc_n(), o.down_n,
                    s_.xn.ptr(), s_.down_f32.ptr(), ld);
    }
    if (gemm) {
      require(s_.h.size() >= size_t(R_) * 2 * d_.hc_low * 2 && s_.xg.size() >= size_t(R_) * d_.hc_n() * 4,
              "the prefill scratch does not hold the up-mix's activations (h) and sums (xg)");
      const std::string v = kernels::residual::pf_hc_up_gemm_variant(R_, sh());
      if (up_i8) {
        const uint32_t K = d_.hc_low, N = d_.hc_n(), M = pf_pad256(rows_);
        act_and_relay(true, [&] {
          launch(kc_(v, "residual_hyper_up_act_i8"), rows_, 1, 1,
                 {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(s_.h.ptr()), PtrArg(s_.xg.ptr()), PtrArg(injo_())});
        });
        mqb::prefill::profile_wait(cx_, Phase::kNorm);
        launch_fin(kc_(kernels::residual::pf_hcfin_i8_variant(d_.hidden) + fin_form(ops), "linear_prompt_int8"),
            M / kernels::linear::kPfGemmHcFinM,
                   N / mqb::prefill::kPfGemmTile, 1,
                   {PtrArg(s_.h.ptr()), PtrArg(s_.xg.ptr()), PtrArg(up_i8), PtrArg(up_i8 + size_t(N) * K), PtrArg(xo_()),
                    arg_val(M), arg_val(K), arg_val(N), arg_val(K / 2), arg_val(N), arg_val(d_.hidden),
                    PtrArg(na ? Ho_() : s_.xn.ptr()), PtrArg(part_.hc_sig.ptr()), PtrArg(s_.xn.ptr()),
                    PtrArg(na ? nw : nullptr)},
                   ops);
        mqb::prefill::profile_wait(cx_, Phase::kSlabGemm);
        return;
      }
      act_and_relay(res != nullptr, [&] {
        launch(kc_(v, "residual_hyper_up_act"), rows_, 1, 1,
               {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(s_.h.ptr()), PtrArg(injo_())});
      });
      mqb::prefill::profile_wait(cx_, Phase::kNorm);
      // linear_prompt_bf16's tile: the fin in its epilogue (HC_FIN), x straight out - under the row split at every half (whole
      // 256-row tiles)
      if (rows_ > mqb::prefill::kPfSmallMaxRows || rsplit_) {
        up_fin_gemm(at(block, o.up), v, res ? res + size_t(d_.hc_n()) * ld : nullptr, na ? nw : nullptr, ops);
        return;
      }
      if (res) {
        // the up's whole [2 x hc_low][hc_n] slab (prepare_hc_slabs: residual_hyper_up_slab_i8 over every column) in one launch:
        // each column's DPAS chain is the 1024-column slabs', the same bits.
        const uint32_t K = 2 * d_.hc_low, N = d_.hc_n();
        mqb::blocks::DenseProduct{.K = K}.record(kc_, go(Phase::kSlabGemm), rows_, R_, s_.h.ptr(), res + size_t(N) * ld, N,
                                            s_.xg.ptr(), N);
      } else
        bf16_linear(kc_(v, "residual_hyper_up_slab_i8"), at(block, o.up), 2 * d_.hc_low, d_.hc_n(), s_.h.ptr(), s_.xg.ptr(),
                    d_.hc_n());
      launch_fin(kc_(v + fin_form(ops), "residual_hyper_up_fin"), d_.hidden / 64, rows_, 1,
                 {PtrArg(ctrl()), PtrArg(s_.xg.ptr()), PtrArg(s_.xn.ptr()), PtrArg(xo_())}, ops);
      mqb::prefill::profile_wait(cx_, Phase::kNorm);
      return;
    }
    relay_.reset();
    launch(kc_(kernels::residual::pf_hc_up_mix_variant(R_, true, sh()), "residual_hyper_up_mix"), d_.hidden / kernels::residual::kPfHcUpCols,
           (rows_ + kernels::residual::kPfHcUpRows - 1) / kernels::residual::kPfHcUpRows, 1,
           {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(at(block, o.up)), PtrArg(s_.xn.ptr()), PtrArg(xo_()),
            PtrArg(injo_())});
    mqb::prefill::profile_wait(cx_, Phase::kNorm);
  }

  // The up linear in one slab (K 640 x 10240 bf16, 13 MB: one launch each, the GEMM's work-groups a full wave and more
  // where 1024-column slabs gave ten launches of 1-2 waves): its hi||lo slab (residual_hyper_up_slab_i8, the UP_COL order), then
  // linear_prompt_bf16_T0_HCFIN over the activations in h - x from xn, the gate from the part's table (hc_sig).
  // `resident`: the block's up slab made at load (no slab launch); `nw`: the block's norm weights with the norm folded
  // into the fin's load (H in xn's place, the combine's rstd in xn)
  void up_fin_gemm(const void* up, const std::string& v, const uint16_t* resident, const float* nw, uint32_t ops) {
    const uint32_t K = 2 * d_.hc_low, N = d_.hc_n();
    require(s_.slab.size() >= size_t(K) * N * 2, "the slab buffer does not hold the whole up linear");
    const uint32_t M = pf_pad256(rows_);
    if (!resident) {
      launch(kc_(v, "residual_hyper_up_slab_i8"), N / 16, K / 8, 1,
             {PtrArg(up), PtrArg(s_.slab.ptr()), arg_val(uint32_t(0)), arg_val(N)});
      mqb::prefill::profile_wait(cx_, Phase::kSlabDequant);
    }
    const uint64_t z = 0;
    const void* b = resident ? static_cast<const void*>(resident) : s_.slab.ptr();
    if (nw)
      launch_fin(kc_(kernels::residual::pf_hc_na_variant(true, sh()) + fin_form(ops), "linear_prompt_bf16"),
          M / kernels::linear::kPfGemmHcFinM,
                 N / mqb::prefill::kPfGemmTile, 1,
                 {PtrArg(s_.h.ptr()), PtrArg(b), PtrArg(xo_()), arg_val(M), arg_val(K), arg_val(N), arg_val(K),
                  arg_val(N), arg_val(uint32_t(d_.hidden)), arg_val(z), arg_val(z), arg_val(z), PtrArg(Ho_()),
                  PtrArg(part_.hc_sig.ptr()), PtrArg(s_.xn.ptr()), PtrArg(nw)},
                 ops);
    else
      launch_fin(kc_(kernels::residual::pf_hcfin_variant(wide_, sh()) + fin_form(ops), "linear_prompt_bf16"),
          M / kernels::linear::kPfGemmHcFinM,
                 N / mqb::prefill::kPfGemmTile, 1,
                 {PtrArg(s_.h.ptr()), PtrArg(b), PtrArg(xo_()), arg_val(M), arg_val(K), arg_val(N), arg_val(K),
                  arg_val(N), arg_val(uint32_t(d_.hidden)), arg_val(z), arg_val(z), arg_val(z), PtrArg(s_.xn.ptr()),
                  PtrArg(part_.hc_sig.ptr())},
                 ops);
    mqb::prefill::profile_wait(cx_, Phase::kSlabGemm);
  }

  void loaded(uint32_t l, const Q4Layer& L) const {
    require(L.hc_attn && L.hc_mlp &&
                (d_.dense() ? L.mlp_gate_up && L.mlp_down : L.router && ((L.gate_up && L.down) || L.expert_row) && L.shared),
            "layer " + std::to_string(l) + " is not fully loaded");
  }

  // A dense layer's MLP: gate||up with the SiLU in the products' epilogue straight into h (bf16 [C][I]), then down by
  // linear() into the partials (tp: this card's fold slice, then the crossing) - the next combine folds them (_S1).
  void mlp(const Q4Layer& L) {
    const mqb::blocks::Matrix gu = matrix(L.mlp_gate_up);
    const uint32_t N = gu.N, I = N / 2;
    require(gu.form == mqb::blocks::Matrix::Form::Int4 && gu.layout == 0 && gu.scales && N % kPfSlab == 0 &&
                s_.h.size() >= size_t(R_) * I * 2,
            "the dense gate||up is not int4 layout 0 in whole slabs, or h does not hold [C][I]");
    product(gu, x_(), rows_, s_.h.ptr(), I, mqb::blocks::Sums::Silu, nullptr, int4_columns(gu));
    slices_ = row_out();
    linear(matrix(L.mlp_down), s_.h.ptr(), slices_, pf_ld(d_.hidden));
    src_ = HcSrc::Slices;
    if (tp_) cross();
  }

  // The PLE layer's prologue: materialise H (unless it landed so), the gather from host USM over the chunk, the
  // key||value projections, then gate / conv / ring (embedding/ngram_prompt.cl: a row's conv never reads a ring slot this chunk
  // overwrites). The gated / gn rows live in xg's first 2 x [rows][10240] (xg is free outside the MoE).
  // Under the row split the gather's e rows go to y (unused by tp) instead of x, whose peer rows the peer's next x copy
  // may already be writing.
  void* ple_e_() const { return rsplit_ ? s_.y.ptr() : x_(); }
  void ple(const Q4Layer& L) {
    require(bool(L.ple), "the PLE layer holds no PLE block");
    if (src_ != HcSrc::None) {
      require(src_ == moe_src(), "the PLE prologue follows an MLP block");
      combine(src_, false, nullptr);   // _Y_NN (tp: _B2_NN; a dense model: _S1_NN, under tp _S2_NN)
    }
    run_each([&] { ple_rows(L); }, d_.ple_layer, true);
    src_ = HcSrc::None;
  }
  // the PLE prologue past the materialising combine, over the chunk's (a run's) rows
  void ple_rows(const Q4Layer& L) {
    ple_kv(L);
    ple_mix(L);
    ple_ring(ctrl());
  }
  // its first part, which reads no H: the gather, then the key||value projections into the partials
  void ple_kv(const Q4Layer& L) {
    const bool bf16s = m_.ple.scale == Q4PleScale::Bf16;
    require(!m_.ple.q.empty() || run_.ple.rows, "the n-gram table's q rows are on the drive but the chunk has no staged rows");
    // embedding_ngram_step_gather(ctrl, ids_ring, ptrs, consts, e, ids_out, ids) _PF, grid (16 heads, C): e into x; --n-gram-location ssd:
    // the staged form (+ the chunk's rows the engine read from the drive)
    l0::Kernel& pg = kc_(kernels::embedding::pf_ple_gather_variant(bf16s, R_, run_.ple.rows != nullptr, sh()),
        "embedding_ngram_step_gather");
    pg.indirect_host();   // the PLE table's host-USM ranges are reached through m_.ple.ptrs
    const void* ptrs = (rank_ ? m_.ple_ptrs1 : m_.ple.ptrs)->ptr();
    const uint32_t g = ple_r0(), n = ple_n();
    uint8_t* const e = static_cast<uint8_t*>(ple_e_()) + size_t(g) * d_.ple_e() * 2;
    uint8_t* const ids_out = at(s_.ple_ids, size_t(g) * d_.ple_heads * 8);
    if (run_.ple.ready) cx_.wait_event(run_.ple.ready);   // the host is still reading them
    if (run_.ple.rows)   // the staged rows: int8 [rows][16 heads x 160]
      launch(pg, d_.ple_heads, n, 1,
             {PtrArg(ple_ctrl()), PtrArg(b().ple_ids_ring()), PtrArg(ptrs), PtrArg(b().ple_consts.ptr()), PtrArg(e),
              PtrArg(ids_out), PtrArg(run_.ids + g),
              PtrArg(static_cast<const uint8_t*>(run_.ple.rows) + size_t(g) * d_.ple_e())});
    else
      launch(pg, d_.ple_heads, n, 1,
             {PtrArg(ple_ctrl()), PtrArg(b().ple_ids_ring()), PtrArg(ptrs), PtrArg(b().ple_consts.ptr()), PtrArg(e),
              PtrArg(ids_out), PtrArg(run_.ids + g)});
    const Q4PleOffsets o = q4_ple_offsets(d_);
    require(o.norm_query == o.norm_key + size_t(d_.hc_n()) * 4 && o.norm_conv == o.norm_query + size_t(d_.hc_n()) * 4 &&
                o.conv == o.norm_conv + size_t(d_.hc_n()) * 4,
            "the PLE block's norms / taps are not contiguous after norm_key (embedding/ngram_prompt.cl indexes them so)");
    // under the row split from the 256-row tile that holds the first PLE row: the GEMM pads its rows to whole tiles, so
    // they end where the prompt's do (the rows before the gather's are not read)
    const uint32_t k0 = rsplit_ ? ple_r0() / mqb::prefill::kPfGemmTile * mqb::prefill::kPfGemmTile : 0;
    const uint32_t was = std::exchange(rows_, rsplit_ ? ple_now_.b - k0 : rows_);
    const size_t kv_row = size_t(pf_ld(d_.ple_kv_n())) * 4;
    bf16_linear(bf16_slab(d_.ple_e(), d_.ple_kv_n()), at(L.ple, o.kv), d_.ple_e(), d_.ple_kv_n(),
                static_cast<uint8_t*>(ple_e_()) + size_t(k0) * d_.ple_e() * 2, at(s_.partials, k0 * kv_row),
                pf_ld(d_.ple_kv_n()));
    rows_ = was;
  }
  // The PLE block's rows: the chunk's (a run's), or under the row split the prompt's this card computes (ple_split)
  uint32_t ple_r0() const { return rsplit_ ? ple_now_.g : 0; }
  uint32_t ple_n() const { return rsplit_ ? ple_now_.b - ple_now_.g : run_.C; }
  const void* ple_ctrl() const { return rsplit_ ? static_cast<const void*>(ple_ctl_) : ctrl(); }
  size_t ple_ring_bytes() const { return size_t(kPleRing) * d_.hc_n() * 2; }
  // the rest over H: gate and conv
  void ple_mix(const Q4Layer& L) {
    const Q4PleOffsets o = q4_ple_offsets(d_);
    void* gated = s_.xg.ptr();
    void* gn = at(s_.xg, size_t(R_) * d_.hc_n() * 2);
    const void* pw = at(L.ple, o.norm_key);
    const std::string v = kernels::embedding::pf_ple_variant(R_, sh());
    // this card's PLE rows from row g: their key||value, H, gated and gn rows
    const uint32_t g = ple_r0(), n = ple_n();
    const size_t hrow = size_t(d_.hc_n()) * 2;
    void* const kv = at(s_.partials, size_t(g) * pf_ld(d_.ple_kv_n()) * 4);
    void* const Hg = static_cast<uint8_t*>(H_()) + g * hrow;
    void* const gated_g = static_cast<uint8_t*>(gated) + g * hrow;
    void* const gn_g = static_cast<uint8_t*>(gn) + g * hrow;
    // embedding_ngram_prompt_gate(ctrl, kv, H, pw, gated, gn), grid (4 streams, C)
    launch(kc_(v, "embedding_ngram_prompt_gate"), d_.hc, n, 1,
           {PtrArg(ple_ctrl()), PtrArg(kv), PtrArg(Hg), PtrArg(pw), PtrArg(gated_g), PtrArg(gn_g)});
    // embedding_ngram_prompt_conv(ctrl, gated, gn, ring, pw, H), grid (10240 / 256, C). The rows before a card's own read the ring
    // where their history is another card's rows: their H is not read again
    launch(kc_(v, "embedding_ngram_prompt_conv"), d_.hc_n() / kernels::embedding::kPfPleWg, n, 1,
           {PtrArg(ple_ctrl()), PtrArg(gated_g), PtrArg(gn_g), PtrArg(b().ple_conv_ring()), PtrArg(pw), PtrArg(Hg)});
  }
  // embedding_ngram_prompt_ring(ctrl, gn, ids, ring, id_ring), grid (10240 / 256, 16) - the last 16 rows of those `ctl` names
  void ple_ring(const void* ctl) {
    launch(kc_(kernels::embedding::pf_ple_variant(R_, sh()), "embedding_ngram_prompt_ring"),
        d_.hc_n() / kernels::embedding::kPfPleWg, kPleRing, 1,
           {PtrArg(ctl), PtrArg(at(s_.xg, size_t(R_) * d_.hc_n() * 2)), PtrArg(run_.ids), PtrArg(b().ple_conv_ring()),
            PtrArg(b().ple_ids_ring())});
    mqb::prefill::profile_wait(cx_, Phase::kNorm);
  }

  // The mixer's first linear (qkv||z, q||gate||k||v) over x into the partials: from the int8 rows fin_operands made of
  // the fin's fp32 x where it did (x8_)
  void mixer_in(const mqb::blocks::Matrix& w, uint32_t ld, bool bf16_out = false) {
    X8 x8;
    if (std::exchange(x8_, false)) {
      const PfXRows xr = pf_x_rows(d_, R_);
      x8 = {xat(xr.q), reinterpret_cast<const float*>(xat(xr.s))};
    }
    linear(w, x_(), s_.partials.ptr(), ld, bf16_out, false, x8);
  }
  // A mixer in two parts: the linears that read the chunk's x (a QSA mixer's K / V and selection rows too), then what
  // reads their rows in the scratch, up to its output. Another chunk's gated residual writes nothing the first part
  // leaves (block names the PLE layer's).
  void mixer_first(uint32_t l, const Q4Layer& L) {
    if (d_.is_qsa(l)) qsa(l, L);
    else gdn(l, L);
  }
  void mixer_rest(uint32_t l, const Q4Layer& L) {
    if (d_.is_qsa(l)) qsa_rest(l, L);
    else gdn_rest(l, L);
  }
  void gdn(uint32_t l, const Q4Layer& L) {
    require(L.gdn_qkvz && L.gdn_ab && L.gdn_out && L.gdn_small, "GDN layer " + std::to_string(l) + " is not loaded");
    require(L.gdn_qkvz.N == c_.qkvz_n(), "qkv||z is not the card's [16384] (tp: [8192])");
    require(L.gdn_ab.way.out == mqb::loader::Form::Bf16Tiles && L.gdn_ab.N == model::Qwen4ExpDesc::kAbPaddedN &&
                L.gdn_ab.K == d_.hidden,
            "a||b is not bf16 {2560, 128} (linear_prompt_rows_bf16's tiles)");
    // A chunk past kPfSmallMaxRows rows (linear_prompt_bf16): the partials as the bf16 words the recurrent block's front and head round
    // them to (gdn.cc qkvz_bf16) - bitwise, half the bytes. Shorter chunks keep fp32 (linear_prompt_bf16_short).
    const bool zb = mqb::prefill::qkvz_bf16(rows_);
    mixer_in(matrix(L.gdn_qkvz), pf_ld(c_.qkvz_n()), zb);
    // a||b by the dense GEMM, rows at pitch kPfAbPitch (256) read by delta_prompt_gate's _AB256 build (tp: every row holds
    // both cards' heads, the gate reads the card's from tp_ab_col on; ab_: tp_hc ran it, the peer's rows landed)
    if (!ab_) tiled_gemm(matrix(L.gdn_ab), s_.ab.as<float>());
  }
  void gdn_rest(uint32_t l, const Q4Layer& L) {
    const bool zb = mqb::prefill::qkvz_bf16(rows_);
    const bool had = i8_linear(matrix(L.gdn_out));   // the head writes out_proj's int8 activations (delta_prompt_head_quant)
    run_each([&] { gdn_rows(l, L, zb, had); }, l);
    ab_ = nullptr;
    mixer_out(matrix(L.gdn_out), had);
  }
  // the GDN chain over the chunk's (a run's) rows of qkv||z (bf16 words: `zb`) and a||b, its gated head into attn_out,
  // in calls of at most prompt.recurrent_call_rows rows; `had`: the head's rows rotated and quantised into the int8 walk's xq / xs
  void gdn_rows(uint32_t l, const Q4Layer& L, bool zb, bool had) {
    const GdnScratchSizes g = gdn_scratch_sizes(R_);
    const uint32_t w = q4_settings(d_).prompt.recurrent_call_rows->at(cards_).rows;
    const size_t qkvz_row = size_t(pf_ld(c_.qkvz_n())) * (zb ? 2 : 4), ab_row = size_t(kernels::linear::kPfAbPitch) * 4,
                 y_row = size_t(c_.gdn_z_n()) * 2;
    const std::string pb = zb ? "_PB" : "";   // qkv||z as the bf16 words the front and the head round it to
    mqb::blocks::PromptDelta delta;
    delta.heads = {c_.gdn_k_heads, c_.gdn_v_heads};
    delta.front = kernels::delta::pf_gdn_front_variant(c_.gdn_k_heads, c_.gdn_v_heads) + "_PL" + pb;
    delta.intra = mqb::prefill::gdn_intra_variant(c_, had);
    delta.head = kernels::delta::pf_gated_head_variant(c_.gdn_k_heads, c_.gdn_v_heads) + (c_.gate_silu ?
        "_OB" : "_SIG_OB") + pb;
    delta.words = zb;
    delta.ab_pitch = kernels::linear::kPfAbPitch;
    delta.weights = L.gdn_small.ptr();
    delta.norm = at(L.gdn_small, q4_gdn_small(c_).norm);
    delta.state = b().gdn_state_layer(l);
    delta.ring = b().conv_ring_layer(l);
    size_t off = 0;
    const auto carve = [&](size_t bytes) {
      void* p = at(s_.gdn, off);
      off += bytes;
      return p;
    };
    delta.s.rows = carve(g.xb);
    delta.s.seed = carve(g.seed);
    delta.s.gates = carve(g.g);
    delta.s.beta = carve(g.beta);
    delta.s.a2 = carve(g.A2);
    delta.s.w = carve(g.w);
    delta.s.u = carve(g.u);
    delta.s.out = carve(g.o);
    require(off == g.total() && (R_ == s_.rows ? off == s_.gdn.size() : off <= s_.gdn.size()),
            "the GDN scratch is not gdn_scratch_sizes'");   // a kPfC-row walk on a wider scratch: its first bytes
    const uint32_t K = c_.gdn_z_n();
    if (had) {
      delta.signs = s_.i8->signs_f32(K).ptr();
      delta.head = kernels::fp32_form(delta.head, pf_fp32(d_, mqb::prefill::kQ4Head, tp_));
    }
    std::vector<mqb::blocks::PromptDelta::Call> calls;
    for (uint32_t p = 0; p < run_.C; p += w) {
      mqb::blocks::PromptDelta::Call c{.pos = run_.pos + p, .n = std::min(w, run_.C - p)};
      c.qkvz = run_rows(s_.partials, qkvz_row) + p * qkvz_row;
      c.ab = reinterpret_cast<const float*>((ab_ ? ab_ + run_.row0 * ab_row : run_rows(s_.ab, ab_row)) + p * ab_row) +
             (tp_ ? tp_ab_col(c_, rank_) : 0);
      if (had) {
        c.values = run_rows(s_.i8->xq(), K) + size_t(p) * K;
        c.scales = run_rows(s_.i8->xs(), 4) + size_t(p) * 4;
      } else {
        c.y = run_rows(s_.attn_out, y_row) + p * y_row;
      }
      calls.push_back(c);
    }
    delta.record(kc_, mqb::prefill::delta_launches(cx_),
                 [&](const void* shared, auto&& launches) {
                   if (shared) cx_.group({shared}, launches);
                   else cx_.group({}, launches);
                 }, calls);
  }

  void qsa(uint32_t l, const Q4Layer& L) {
    require(L.qsa_qkvg && L.qsa_idx && L.qsa_o && L.qsa_small, "QSA layer " + std::to_string(l) + " is not loaded");
    require(L.qsa_qkvg.N == c_.qkvg_n() && L.qsa_idx.N == d_.idx_n() &&
                L.qsa_idx.way.out == mqb::loader::Form::Bf16Tiles,
            "QSA layer " + std::to_string(l) + "'s projections");
    b().rope(part_.rope);
    if (split_) {   // tp, the indexer split by rows: its copy rides beside q||gate||k||v; tp_rest attends
      indexer(l, L);
      qkv(l, L);
      attend_ = true;
      return;
    }
    if (runs_.size() == 1 || joined_) {
      qkv(l, L);
      indexer(l, L);
      return;
    }
    mixer_in(matrix(L.qsa_qkvg), pf_ld(c_.qkvg_n()));
    idx_linear(L);
  }
  void qsa_rest(uint32_t l, const Q4Layer& L) {
    if (attend_) return;   // tp_rest
    if (runs_.size() == 1 || joined_) {
      attend_rows(l);
      attend_out(l);
      return;
    }
    run_each(
        [&] {
          prep(l, L);
          idx_rows(l, L);
          attend_rows(l);
        },
        l);
    attend_out(l);
  }
  // q||gate||k||v and the attention prep (q16, every row's K / V at its position).
  void qkv(uint32_t l, const Q4Layer& L) {
    mixer_in(matrix(L.qsa_qkvg), pf_ld(c_.qkvg_n()));
    prep(l, L);
  }
  // the attention prep over the chunk's (a run's) rows of q||gate||k||v
  void prep(uint32_t l, const Q4Layer& L) {
    void* part = run_rows(s_.partials, size_t(pf_ld(c_.qkvg_n())) * 4);
    void* q16 = run_rows(s_.q16, size_t(c_.q_heads) * d_.head_dim * 2);
    // attention_prompt_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v) q16 - grid (24 + 2, C); the gate
    // is read by attention_prompt_gate straight from the partials (no attn_gate write)
    // d_.kv8: attention/cache_int8.cl's PF = 1 writer - q16 the ROTATED q, K / V rotated int8 + their scales
    const std::string prep_v =
        tp_ ? kernels::attention::tp_pf_attn_prep_variant(sh()) : kernels::attention::pf_attn_prep_shape_variant(sh());
    // the int8 pass over the int8 cache on a chunk without dense rows (i8s()): q as int8 + its scales (in ab: a||b's
    // rows are GDN's) for the sparse rows' int8 scores
    const bool codes = i8s();
    mqb::blocks::AttentionWriter{.binary = (d_.kv8 ? kernels::kv8_variant(prep_v) : prep_v) + (codes ? "_I8S" : ""),
                            .groups = c_.q_heads + c_.kv_heads,
                            .prompt = true}
        .record(kv_binary(codes ? 11 : d_.kv8 ? 10 : 8, run_.media.pos3 != nullptr), go(Phase::kAttnPrep), ctrl(), part,
                L.qsa_small.ptr(), b().rope(part_.rope), q16, nullptr, cache(l), codes ? s_.ab.ptr() : nullptr, {}, run_.C);
  }
  // The indexer: its keys and queries of every row, then the scoring and the selection of the sparse rows - every row,
  // or (the row split) this card's under its row Control, whose selection rows then go to the peer.
  void indexer(uint32_t l, const Q4Layer& L) {
    idx_linear(L);
    idx_rows(l, L);
    if (runs_.size() == 1 && k_.after) k_.after(0, l, false, true);
  }
  void idx_linear(const Q4Layer& L) {
    bf16_linear(bf16_slab(d_.hidden, d_.idx_n()), L.qsa_idx.ptr(), d_.hidden, d_.idx_n(), x_(), s_.idx_f32.ptr(),
                pf_ld(d_.idx_n()));
  }
  // the indexer past its linear over the chunk's (a run's) rows
  void idx_rows(uint32_t l, const Q4Layer& L) {
    const uint32_t qi = d_.qsa_before(l);
    void* idx_f32 = run_rows(s_.idx_f32, size_t(pf_ld(d_.idx_n())) * 4);
    const std::string qv = kernels::sparse_attention::pf_qsa_variant(R_, false, sh());
    sparse(run_.pos, run_.C).prep(mqb::prefill::block_kernels(kc_), go(), ctrl(), idx_f32, L.qsa_small.ptr(), b().rope(part_.rope),
                              {b().idx_keys_layer(l), b().tail_layer(l)}, {.q = idx_q_()}, behind_sparse());
    // sparse_attention_select_ring(ctrl, idx_f32, tail) - grid (1, 8): the last min(8, C) raw keys, after every read of the ring
    const auto ring = [&] {
      void* const rows = run_rows(s_.idx_f32, size_t(pf_ld(d_.idx_n())) * 4);
      launch(kc_(qv, "sparse_attention_select_ring"), 1, kIdxTail, 1, {PtrArg(run_.ctl), PtrArg(rows), PtrArg(b().tail_layer(l))});
    };
    if (joined_) run_each(ring, l);   // for the state at each run's end
    const uint32_t sparse_rows = run_.C - dense(), held = first_len(d_, b().max_len);
    // the rows scored and selected here: every row, or (the row split) this card's
    const Fiber::Rows selected =
        split_ ? cut_.own(rank_) : Fiber::Rows{0, run_.C};
    const uint32_t r0 = selected.first, n = selected.count;
    const size_t lrow = size_t(kListRow) * 4;
    uint8_t* lists = static_cast<uint8_t*>(lists_(qi)) + (run_.row0 + r0) * lrow;
    if (sparse_rows > 0) {
      select_rows(l, r0, n, lists, held, ring);
    } else if (!joined_) {
      ring();
    }
    mqb::prefill::profile_wait(cx_, Phase::kAttnPrep);
    if (!split_) return;
    // this card's selection rows into the same rows of the peer's: with the copy engine as their blocks alone (2 KB a
    // row of the list's 8 KB), each at the start of its row there - tp_rest unpacks them in place
    const size_t dst = (t_.lists ? 0 : pf_list_at(qi, R_)) + r0 * lrow;   // the same rows of the receiver's
    if (p_.overlap) {
      launch(kc_(qv, "sparse_attention_select_pack"), 1, n, 1, {PtrArg(lists), PtrArg(t_.packed), arg_val(run_.pos + r0), arg_val(n)});
      send(cross::kSelection, unit_,
           {{cross::kPacked, cross::kSelectionRows, 0, dst, size_t(kListPacked) * 4, size_t(kListPacked) * 4, lrow, n}});
    } else {
      send(cross::kSelection, unit_, {{cross::kSelectionRows, cross::kSelectionRows, dst, dst, size_t(n) * lrow}});
    }
  }
  // The sparse attention of rows from `pos` on (mqb/blocks/sparse_attention.h): the indexer's binary, prompt rows of at
  // most kPfSelDeepRows that see many blocks take the best of each slice first.
  mqb::blocks::SparseAttention sparse(uint32_t pos, uint32_t rows) const {
    const std::string v = kernels::sparse_attention::pf_qsa_variant(R_, false, sh()), kv = kv_name(v);
    const bool deep = pf_select_deep(pos, rows);
    mqb::blocks::SparseAttention s;
    s.select.prep = {.binary = kv, .entry = "sparse_attention_select_prep", .x = d_.idx_heads + 1, .y = rows};
    s.select.score = {.binary = kv, .entry = "sparse_attention_select_score", .lanes = kernels::sparse_attention::kScoreWg};
    if (deep) s.select.cand = {.binary = v, .entry = "sparse_attention_select_cand", .x = kernels::sparse_attention::kSelG};
    s.select.pick = {.binary = v, .entry = deep ? "sparse_attention_select_from_cand" : "sparse_attention_select"};
    return s;
  }
  // The table of pages behind what reads or writes the pool's rows, and the image rows' positions behind the indexer's.
  mqb::blocks::SparseMore behind_sparse() const {
    return [this](mqb::blocks::SparsePart part, mqb::blocks::ArgList& a) {
      if (b().pages && part != mqb::blocks::SparsePart::Select) a.ptr(b().pages);
      if (part == mqb::blocks::SparsePart::Prep && run_.media.pos3) a.ptr(run_.media.pos3);
    };
  }
  // Rows [r0, r0 + n)'s selection into `lists`. A chunk within the scratch's first length (`held`) takes the scores at once,
  // beside the ring's launch: they read the keys and queries, not the raw keys it keeps. Past it a row's scores take the
  // length they need, as many rows at a time as fit, each turn under a Control of its own behind the candidates.
  template <class Ring>
  void select_rows(uint32_t l, uint32_t r0, uint32_t n, uint8_t* lists, uint32_t held, Ring&& ring) {
    const uint32_t pos = run_.pos + r0, wg = kernels::sparse_attention::kScoreWg;
    const bool whole = run_.pos + run_.C <= held;
    const uint32_t stride = whole ? held / d_.idx_compress : ((run_.pos + run_.C) / kernels::sparse_attention::kBlock +
        wg - 1) / wg * wg;
    const size_t area = whole ? size_t(run_.C) * stride : size_t(R_) * (held / d_.idx_compress);   // the score rows, in words
    require(area >= stride, "the prefill scratch's score rows hold no row of this length");
    uint8_t* const scores = static_cast<uint8_t*>(s_.scores.ptr());
    const mqb::blocks::SparseRoom room{
        .q = reinterpret_cast<float*>(idx_q_()) + size_t(r0) * d_.idx_heads * d_.idx_dim, .scores = scores, .stride = stride,
        .best = scores + area * 4, .list = lists,
        .diag = at(s_.diag, pf_diag_at(d_.qsa_before(l), R_) + size_t(run_.row0 + r0) * 8)};
    const mqb::blocks::SparseShape shape{.heads = d_.idx_heads, .width = d_.idx_dim, .group = d_.idx_compress,
                                         .most = kernels::sparse_attention::kTopBlocks, .list_bytes = size_t(kListRow) * 4};
    uint8_t* const part = scores + (area + std::min<size_t>(R_,
        kernels::sparse_attention::kPfSelDeepRows) * kernels::sparse_attention::kSelCandRow) * 4;
    const auto words = [&](uint32_t first, uint32_t rows) -> const void* {
      if (whole) return split_ ? k_.rctl : run_.ctl;   // the row split's: pos = row r0's, n_active = n
      cx_.copy(part, run_.ctl, sizeof(mqb::blocks::Control));
      cx_.fill(part + offsetof(mqb::blocks::Control, pos), first, 4);
      cx_.fill(part + offsetof(mqb::blocks::Control, n_active), rows, 4);
      return part;
    };
    if (!whole && !joined_) ring();
    sparse(run_.pos, run_.C)
        .chunk(mqb::prefill::block_kernels(kc_), mqb::prefill::GroupLaunches{cx_}, shape, pos, n, uint32_t(area / stride),
               kernels::sparse_attention::kPfScoreRows, {b().idx_keys_layer(l)}, room, behind_sparse(), words,
                   [&](auto&& score) {
                 if (!whole) return score();
                 cx_.group({run_.ctl}, [&] {
                   if (!joined_) ring();
                   score();
                 });
               });
  }
  // the dense rows' flash and the sparse rows' attention of the chunk's (a run's) rows into o
  void attend_rows(uint32_t l) {
    attend_dense(l);
    attend_sparse(l, 0, run_.C);
    mqb::prefill::profile_wait(cx_, Phase::kAttnFlash);
  }
  // the attention's q rows (bf16; int8 with their scales in ab: i8s()) and output rows, fp32 [heads][R][256]: the run's
  // rows of every head
  void* q16_() const { return run_rows(s_.q16, size_t(c_.q_heads) * d_.head_dim * 2); }
  void* o_() const { return run_rows(s_.o, size_t(d_.head_dim) * 4); }
  // d_.kv8: the int8 rows and their scales - attention/cache_int8.cl's flash for the dense rows (attention_prompt's
  // tiling, the scales in the score and in P), sparse_attention_prompt's KV8_I8S builds (int8 scores), attention/cache_int8.cl's gate
  // (un-rotation first)
  void attend_dense(uint32_t l) {
    if (dense() == 0) return;
    // attention_prompt(Q, Kc, Vc, O, pos, C, rows) _Q24KV2 - grid (ceil(dense / 8), 2 kv heads, GQA 12 / HPW 6): the
    // dense rows [0, dense) - causal over depth pos + dense; int8: attention_prompt_kv8(Q, Kc, Ks, Vc, Vs, O, pos, C, rows)
    const std::string fv = tp_ ?
        kernels::attention::tp_pf_flash_variant(sh()) : kernels::attention::pf_flash_shape_variant(sh());
    const mqb::blocks::FlashWalk walk{.binary = d_.kv8 ? kernels::kv8_variant(fv) : fv,
                                 .rows_a_group = kernels::attention::kPfFlashRpw,
                                 .depth = c_.q_heads / c_.kv_heads / kernels::attention::pf_flash_hpw(c_.q_heads / c_.kv_heads)};
    mqb::blocks::PromptFlash{{c_.q_heads, c_.kv_heads}}.walk(kv_binary(d_.kv8 ? 9 : 7), go(), walk, q16_(), nullptr,
                                                        cache(l), nullptr, o_(), run_.pos, dense(), pf_head_rows(R_));
  }
  // The sparse rows of the chunk's rows [lo, hi), each over its own selection row; nothing when they are all dense.
  // sparse_attention_prompt(Q, Kc, Vc, lists, O, r0, rows[, Ks, Vs]) - grid (its rows, 2 kv heads), after the flash (whose
  // last 8-row group may write rows past `dense`)
  void attend_sparse(uint32_t l, uint32_t lo, uint32_t hi) {
    lo = std::max(lo, dense());
    if (lo >= hi) return;
    void* lists = static_cast<uint8_t*>(lists_(d_.qsa_before(l))) + size_t(run_.row0) * kListRow * 4;
    const std::string sv = tp_ ?
        kernels::sparse_attention::tp_pf_sparse_attn_variant(sh()) : kernels::sparse_attention::pf_sparse_attn_variant(sh());
    // an int8 cache: int8 scores, on the writer's int8 q, or (`l0`, or a chunk with dense rows) quantised in the kernel
    const std::string v = !d_.kv8 ? sv : kernels::kv8_variant(sv) + (i8s() ? "_I8S" : "_I8SQ");
    mqb::blocks::SparseAttention{.read = {.binary = kv_name(v), .entry = "sparse_attention_prompt", .x = hi - lo, .y = c_.kv_heads}}
        .walk(mqb::prefill::block_kernels(kc_), go(), q16_(), i8s() ? s_.ab.ptr() : nullptr, cache(l), lists, o_(), lo,
              pf_head_rows(R_), behind_sparse());
  }
  // the gate over every row of the chunk, then o_proj (and tp's crossing)
  void attend_out(uint32_t l) {
    const Q4Layer& L = part_.layer(l);
    // attention_prompt_gate(o, qkv_partials, out, stride_h) _Q24KV2 - grid (24, C): out = rne(rne(o) x sigmoid(gate)); int8:
    // attention_prompt_gate_kv8, the same arguments, o un-rotated first
    const std::string gv = tp_ ?
        kernels::attention::tp_pf_gate_variant(sh()) : kernels::attention::pf_gate_shape_variant(sh());
    // the int8 pass: the gate's rows rotated and quantised straight into o_proj's int8 activations (attention_prompt_gate_quant /
    // _kv8_had, the words and scales linear_prompt_int8_quant makes of attn_out) - grid (1, C), a row a work-group
    if (i8_linear(matrix(L.qsa_o))) {
      const uint32_t K = L.qsa_o.K;
      const bool f32 = pf_fp32(d_, mqb::prefill::kQ4Gate, tp_);   // the gate's fp32 product rotated (_F32)
      mqb::blocks::AttentionGate{kernels::fp32_form(d_.kv8 ? kernels::kv8_variant(gv) : gv, f32), c_.q_heads, d_.kv8}.values(
          kc_, go(), s_.o.ptr(), s_.partials.ptr(), s_.i8->signs_f32(K).ptr(), s_.i8->xq().ptr(), s_.i8->xs().ptr(),
          run_.C, pf_head_rows(R_));
      mixer_out(matrix(L.qsa_o), true);
      return;
    }
    mqb::blocks::AttentionGate{d_.kv8 ? kernels::kv8_variant(gv) : gv, c_.q_heads, d_.kv8}.record(
        kc_, go(), s_.o.ptr(), s_.partials.ptr(), s_.attn_out.ptr(), run_.C, pf_head_rows(R_));
    mixer_out(matrix(L.qsa_o));
  }

  // Layer l's route rows from `row0` (its rows of s_.routes).
  uint8_t* route_at(uint32_t l, uint32_t row0) const {
    return at(s_.routes, pf_route_at(l, R_) + size_t(row0) * kRouteWords * 4);
  }
  // The router over `rows` rows of x from `x` into the route rows from `row0`: the dense GEMM, rows at pitch
  // kPfRouterPitch (768); experts_step_table_route's _P<pitch> build (decode's arithmetic, ROUTE_LN = the pitch, one sub-group a
  // token) reads row m. Under the row split each card routes its own rows (tp_hc) - the same GEMM and experts_step_table_route on
  // a row's x, so the rows are the whole walk's.
  void route(uint32_t l, const Q4Layer& L, const void* x, uint32_t rows, uint32_t row0) {
    tiled_gemm(matrix(L.router), s_.logits.as<float>(), x, rows);
    launch(kc_(kernels::experts::pf_route_gemm_variant(sh()), "experts_step_table_route"), 1, rows, 1,
           {PtrArg(s_.logits.ptr()), PtrArg(route_at(l, row0))});
    mqb::prefill::profile_wait(cx_, Phase::kMoeRoute);
  }
  // The MoE block whole, or in two parts (moe_up, rest): an int3 layer's around the crossing of the rotation block
  // that lies across the cut (mqb::blocks::ExpertChunk::Part), another's with nothing crossing between them.
  using MoePart = mqb::blocks::ExpertChunk::Part;
  // The scratch's bytes the two parts share (pf_rot_keep)
  void* kept(size_t off) const { return at(s_.xg, off); }

  // The first part and an int3 layer's crossing (rest: the second)
  void moe_up(uint32_t l, const Q4Layer& L) {
    moe(l, L, MoePart::First);
    // the route rows this card made (without the row split: every row) beside the peer's in the chunk's landing rows:
    // a router writes over the layer's before rest() combines by them
    cx_.copy(static_cast<uint8_t*>(t_.routes) + size_t(r0_) * kRouteWords * 4, route_at(l, r0_),
             size_t(mine_) * kRouteWords * 4);
    if (!d_.forms.int3(l)) return;
    send(cross::kRotation, 2 * l + 1,
         {{cross::kRotStaging, cross::kRotBox, pf_rot_keep(c_, R_).send, 0, size_t(pf_routed_rows(d_, run_.C)) * 64 * 4}});
  }

  void moe(uint32_t l, const Q4Layer& L, MoePart part = MoePart::Whole) {
    const bool first = part != MoePart::Second;
    require(L.router.N == d_.router_n() && L.router.K == d_.hidden && L.router.way.out == mqb::loader::Form::Bf16Tiles,
            "the router is not bf16 [528][2560]");
    void* rt = first ? route_at(l, 0) : t_.routes;   // the second part: the chunk's own copy (moe_up)
    if (first && !std::exchange(routed_, false)) route(l, L, x_(), run_.C, 0);
    // past 1024 rows a card's half at Qwen4-35B-A3B's widths: the shared expert's second product carries the combine
    const bool int3 = tp_ && d_.forms.int3(l), cmb = !int3 && tp_ && kernels::experts::tp_pf_moe_cmb(sh(), run_.C);
    const mqb::blocks::ExpertTable table{.counts = s_.cnt.ptr(), .header = s_.hdr.ptr(), .tiles = s_.tiles.ptr(),
                                    .rows = s_.row_tok.ptr(), .pairs = s_.pair_row.ptr(), .items = s_.items.ptr()};
    mqb::blocks::ExpertChunk c;
    c.part = part;
    c.rows = run_.C;
    c.int8 = kernels::experts::pf_moe_i8(c_);
    c.widths = expert_widths(c_, tp_);
    c.shape = expert_shape(d_);
    c.table = table;
    c.listed = pf_items_padded(d_, run_.C);
    c.in = x_();
    c.routes = rt;
    c.shared_apart = cmb;
    c.activation = kc_.silu_table(cx_);
    c.weights = {.up = L.gate_up.ptr(), .down = L.down.ptr(), .shared_up = L.shared.ptr(),
                 .shared_down = at(L.shared, L.shared_down_offset), .table = L.expert_row, .format = &expert_format(d_, l)};
    c.sort = {.binary = kernels::experts::pf_moe_sort_mw_variant(d_.experts, d_.top_k), .lanes = 0};
    c.ahead = ahead_ ? &*ahead_ : nullptr;
    c.layer = l;
    expert_room(c, int3);
    const mqb::blocks::ExpertMail words{.out = t_.peer_rot_box, .in = t_.rot_box, .state = p_.state,
                                        .spins = tp_ ? mqb::fiber::tp::spin_rounds(mqb::fiber::tp::Wait::Rotation, p_.spin_limit) : 0,
                                        .rank = rank_};
    if (int3) c.words = &words;
    mqb::prefill::BlockRecorder to(cx_, kc_);
    const bool more = mqb::blocks::ExpertLayer::chunk(c, to);
    if (first) count_rows(l);
    if (more) return;
    if (tp_) {
      if (cmb)   // the shared expert's down over the chunk's rows, the combine in its epilogue
        mqb::blocks::ExpertProduct{.binary = x8(kernels::experts::tp_pf_moe_cmb_variant(sh())), .outputs = d_.hidden,
                              .columns = kernels::experts::pf_moe::kQ4WgN, .shared = c.weights.shared_down}
            .record(to, nullptr, c.inner, row_out(true), (run_.C +
                kernels::experts::pf_moe::kItemM - 1) / kernels::experts::pf_moe::kItemM,
                    {table.header, rt, table.pairs, t_.yf});
      else   // experts_prompt_table_combine_tp(route, hdr, pair_row, yf, out, C) - grid (2560 / 512, C): the card's bf16 partial
             // into its fold slice, then the crossing
        launch(kc_(kernels::experts::tp_pf_combine_variant(sh()), "experts_prompt_table_combine_tp"), d_.hidden / kernels::experts::kPfCombineCols, run_.C, 1,
               {PtrArg(rt), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr()), PtrArg(t_.yf), PtrArg(row_out(true)),
                arg_val(run_.C)});
      mqb::prefill::profile_wait(cx_, Phase::kMoeCombine);
      src_ = HcSrc::Halves;
      cross(true);
      return;
    }
    if (pf_fold_moe(d_, l, part_.end)) {
      // The next layer's first HC reads the sorted rows while they are still in this walk's scratch.
      moe_route_ = rt;
      src_ = HcSrc::Y;
      y_slices_ = false;
      return;
    }
    // experts_prompt_table_combine(route, hdr, pair_row, y, out, C) - grid (2560 / 512, C): the block's y (NOT folded into H)
    launch(kc_(kernels::experts::pf_moe_shape_variant(sh()), "experts_prompt_table_combine"),
        d_.hidden / kernels::experts::kPfCombineCols, run_.C, 1,
           {PtrArg(rt), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr()), PtrArg(s_.xg.ptr()), PtrArg(y_()), arg_val(run_.C)});
    mqb::prefill::profile_wait(cx_, Phase::kMoeCombine);
    src_ = HcSrc::Y;
    y_slices_ = false;
  }

  // Where a chunk's experts keep their rows: buffers that are idle in the MoE block. bf16: the sorted rows and the
  // products' outputs in xg, an int3 layer's turned rows in the partials. int8: the chunk's rows with their scales, then an
  // int3 layer's turned ones, bf16 and int8, in the partials; the rows between the products behind them, or, on a card of
  // two, in xg. Rows the fin made from its fp32 x (fin_operands) lie beside x. A block in two parts keeps the
  // rows between the products where the chunks between the parts write nothing (pf_rot_keep).
  void expert_room(mqb::blocks::ExpertChunk& c, bool int3) {
    const bool first = c.part != MoePart::Second, whole = c.part == MoePart::Whole;
    c.in8_made = first && std::exchange(xe8_, false);
    c.turned8_made = first ? std::exchange(xr8_, false) && int3 : rot_f32_;
    if (c.part == MoePart::First) rot_f32_ = c.turned8_made;
    // the SwiGLU's rows stay fp32 into their quantiser (q4_expert_h), an int3 layer's into its rotation (q4_int3)
    c.inner_f32 = int3 ? c.turned8_made : pf_fp32(d_, mqb::prefill::kQ4ExpertH, tp_);
    const PfRotKeep keep = whole ? PfRotKeep{} : pf_rot_keep(c_, R_);
    require(whole || keep.end <= s_.xg.size(), "the MoE block's two parts do not fit the scratch");
    // a first product that reads gathered rows, which take all of xg, writes beside them; what it wrote is copied
    const bool beside = c.part == MoePart::First && (int3 ? !c.turned8_made : first_gathers(c));
    c.inner = whole || beside ? s_.h.ptr() : kept(keep.h);
    c.inner_kept = beside ? kept(keep.h) : nullptr;
    c.words_sent = whole ? nullptr : kept(keep.send);
    c.gathered = s_.xg.ptr();
    c.out = tp_ ? static_cast<void*>(t_.yf) : s_.xg.ptr();
    const size_t C = c.rows, H = d_.hidden, scales = H / 64 * 4, inner = size_t(c.sorted()) * c_.moe_inter;
    const size_t turned = (C * (H + scales) + 63) / 64 * 64, turned8 = turned + C * H * 2;
    const PfXRows x = pf_x_rows(d_, R_);
    const auto partials = [&](size_t off) { return static_cast<void*>(at(s_.partials, off)); };
    c.turned = partials(c.int8 ? turned : 0);
    c.in8 = c.in8_made ? mqb::blocks::Int8Rows{xat(x.q), xat(x.s)} : mqb::blocks::Int8Rows{partials(0), partials(C * H)};
    c.turned8 = c.turned8_made ? mqb::blocks::Int8Rows{xat(x.qr), xat(x.sr)}
                               : mqb::blocks::Int8Rows{partials(turned8), partials(turned8 + C * H)};
    const size_t at8 = tp_ ? keep.hq : turned;
    const l0::Mem& own = tp_ ? s_.xg : s_.partials;
    c.inner8 = {at(own, at8), at(own, at8 + inner)};
    if (c.int8)
      require(s_.partials.size() >= C * (H + scales) && own.size() >= at8 + inner + inner / 64 * 4,
              "the int8 rows of the experts do not fit the partials (one card) or xg (a tp card)");
    if (int3 && !c.turned8_made)
      require(s_.partials.size() >= (c.int8 ? turned8 + C * (H + scales) : C * H * 2), "the rotated x rows do not fit the partials");
  }
  // B70_MOE_COUNTS: the chunk's rows an expert, as the sort left them in its header
  void count_rows(uint32_t l) {
    MoeCounts& mc = moe_counts();
    if (!mc.path || (tp_ && rank_ != 0)) return;
    if (!mc.buf) {
      const ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
      mc.ctx = cx_.ze_context();
      void* p = nullptr;
      ZE_CHECK(zeMemAllocHost(mc.ctx, &hd, mc.cap * 4, 64, &p));
      mc.buf = static_cast<uint32_t*>(p);
    }
    if (mc.used + 4 + d_.experts > mc.cap) return;
    uint32_t* r = mc.buf + mc.used;
    r[0] = l;
    r[1] = run_.pos;
    r[2] = run_.C;
    r[3] = d_.experts;
    cx_.copy(r + 4, static_cast<const uint32_t*>(s_.hdr.ptr()) + kHdrCount, size_t(d_.experts) * 4);
    mc.used += 4 + d_.experts;
  }

  // A mixer's row-parallel linear (out_proj / o_proj) into the unit's output. tp: past kPfSmallMaxRows rows the card's
  // partial rounded once to bf16, as the MoE's (half the bytes to write, cross and fold; the small-M GEMM writes fp32
  // only; the int8 GEMM bf16 at every row count: the int8 sums' halves), then the crossing. The fp32 partials' fold (_S2) rounds each to bf16 first, so a row folds to the same bits
  // in a chunk of any row count (a prefix cache walk's short chunk at the grid point against the same rows inside a
  // longer one).
  // One card's MoE model past kPfSmallMaxRows: the partial written as bf16 too (linear_prompt_bf16_T0_B16 / linear_prompt_int8_B16, rne of
  // each fp32 sum) and folded as _Y - bitwise the _S1 fold's rne(0 + sum) (a GEMM's sum is never -0) at half the bytes
  // the GEMM writes and the fold reads (Qwen4-35B-A3B, 4096 rows: 2 x 16.8 MB a mixer).
  // `quantised`: the mixer's output rows are the int8 walk's xq / xs (delta_prompt_head_quant, attention_prompt_gate_quant)
  void mixer_out(const mqb::blocks::Matrix& w, bool quantised = false) {
    const bool halves = tp_ && (rows_ > mqb::prefill::kPfSmallMaxRows || i8_sums_);
    const bool bf16 = !tp_ && !d_.dense() && rows_ > mqb::prefill::kPfSmallMaxRows;
    slices_ = row_out(halves);
    linear(w, s_.attn_out.ptr(), slices_, pf_ld(d_.hidden), halves || bf16, quantised);
    src_ = halves ? HcSrc::Halves : bf16 ? HcSrc::Y : HcSrc::Slices;
    y_slices_ = bf16;
    if (tp_) cross(halves);
  }

  // --- the crossing (model/qwen4/prompt.h, Q4Lane) --------------------------------------------
  // a dense model: down's fp32 slices (tp: the two cards'); tp's MoE: the cards' bf16 halves
  // (the int8 sums: added in tp_wait, one bf16 row set)
  HcSrc moe_src() const { return d_.dense() ? HcSrc::Slices : tp_ && !i8_sums_ ? HcSrc::Halves : HcSrc::Y; }
  // Where a row-parallel unit's output goes: the partials (one card), or this card's slice of the unit's fold slot.
  // `halves`: tp's MoE, whose slices are bf16 (the slot's first half).
  void* row_out(bool halves = false) const {
    if (!tp_) return s_.partials.ptr();
    const size_t off = size_t(rank_) * R_ * d_.hidden;
    return halves ? static_cast<void*>(reinterpret_cast<uint16_t*>(t_.fold[unit_ & 1u]) + off)
                  : static_cast<void*>(t_.fold[unit_ & 1u] + off);
  }
  // This card's slice into the peer's slot and sent(rank, u); tp_wait appends the wait for the peer's, after the
  // peer's unit u has been appended, and points the next combine at the slot.
  // with the card's copy-engine list the compute list signals ready(rank, u) and the copy runs there
  // after it, beside the next unit's compute (the pair's other chunk), signalling sent(rank, u).
  void cross(bool halves = false) {
    const uint32_t u = unit_++, r = rank_;
    require(u < 2 * d_.layers, "more row-parallel units than 2 x layers");
    // the row split: only the peer's rows of this card's slice (the peer folds those, this card its own)
    const uint32_t p0 = !rsplit_ || r == 1 ? 0 : mine_, pn = rsplit_ ? run_.C - mine_ : run_.C;
    // this card's slice lies at the same place of every card's slot
    const cross::Buffer slot = u & 1u ? cross::kFold1 : cross::kFold0;
    const size_t e = halves ? 2 : 4, off = (size_t(r) * R_ + p0) * d_.hidden * e;   // bytes: the slices' element size
    if (i8_sums_) {
      require(halves, "the int8 sums are made of bf16 halves");
      quantise_half(u);
      const size_t at = tp_i8_slot(d_, R_).part[r], values = size_t(pn) * d_.hidden;
      const size_t qo = at + size_t(p0) * d_.hidden;
      const size_t so = at + i8_sum_.scales_at() + size_t(p0) * (d_.hidden / Fiber::kI8Group) * 4;
      send(cross::kSums, u, {{slot, slot, qo, qo, values}, {slot, slot, so, so, values / Fiber::kI8Group * 4}});
    } else {
      send(cross::kSums, u, {{slot, slot, off, off, size_t(pn) * d_.hidden * e}});
    }
    if (ahead_ && p_.overlap && !rsplit_) ahead_->feed();   // the row split's go beside its blocks (peer_rows)
  }
  // The int8 sums (UbersMeerSums; the slot's layout tp_i8_slot): this card's bf16 half of unit u to int8 rows and
  // scales, every row (the peer's cross, this card adds its own from them too)
  void quantise_half(uint32_t u) {
    uint8_t* const f = reinterpret_cast<uint8_t*>(t_.fold[u & 1u]);
    const TpI8Slot z = tp_i8_slot(d_, R_);
    i8_sum_.pack(kc_, go(), f + z.half[rank_], f + z.part[rank_], {0, run_.C});
    mqb::prefill::profile_wait(cx_, Phase::kMoeCombine);
  }
  // Both cards' halves of unit u added over this card's rows into the slot's bf16 sum, what the next combine folds (_Y)
  void add_halves(uint32_t u) {
    uint8_t* const f = reinterpret_cast<uint8_t*>(t_.fold[u & 1u]);
    const TpI8Slot z = tp_i8_slot(d_, R_);
    uint8_t* const sum = f + z.half[peer()];
    i8_sum_.add(kc_, go(), std::array<void* const, 2>{f + z.part[0], f + z.part[1]}, sum, {r0_, mine_});
    mqb::prefill::profile_wait(cx_, Phase::kMoeCombine);
    src_ = HcSrc::Y;
    slices_ = sum;
    y_slices_ = true;
  }
  // The chunk's residual rows and inject weights from the selected run's first row
  void* H_() const {
    return static_cast<uint8_t*>(t_.H) + size_t(run_.row0) * d_.hc_n() * 2;
  }
  void* inj_() const {
    return static_cast<uint8_t*>(t_.inj) + size_t(run_.row0) * d_.hc * 4;
  }
  // The chunk's x; and this card's rows of x, H and inj (from r0_: the split's)
  void* x_() const { return t_.x; }
  uint8_t* xo_() const { return static_cast<uint8_t*>(x_()) + size_t(r0_) * d_.hidden * 2; }
  uint8_t* Ho_() const { return static_cast<uint8_t*>(H_()) + size_t(r0_) * d_.hc_n() * 2; }
  uint8_t* injo_() const { return static_cast<uint8_t*>(inj_()) + size_t(r0_) * d_.hc * 4; }
  void* y_() const { return s_.y.ptr(); }
  // QSA layer qi's selection rows: a later chunk's one layer (tp), or the scratch's.
  void* lists_(uint32_t qi) const {
    return t_.lists ? t_.lists : at(s_.lists, pf_list_at(qi, R_));
  }

  // --- the MTP head's pass -------------------------------------------------------------------------------
  // A bf16 linear's columns [n_from, n_to) over `rows` rows of x (pitch K): per slab linear_unpack_bf16 then linear_prompt_bf16_T0
  // into out + n0 at pitch ld.
  void bf16_cols(const void* w, uint32_t K, uint32_t N, uint32_t n_from, uint32_t n_to, uint32_t rows, const void* x,
                 void* out, uint32_t ld) {
    require(K % 64 == 0 && N % 16 == 0 && n_from % kPfSlab == 0, "a head linear is not whole k-groups / slabs");
    require(s_.slab.size() >= size_t(K) * kPfSlab * 2, "the slab buffer is smaller than [K][1024]");
    product({.form = mqb::blocks::Matrix::Form::Bf16, .K = K, .N = n_to - n_from}, x, rows, static_cast<float*>(out) + n_from,
            ld, mqb::blocks::Sums::F32, nullptr, [&](void* to, uint32_t n0, uint32_t ns) {
              launch(bf16_slab(K, N), ns / 16, K / 8, 1, {PtrArg(w), PtrArg(to), arg_val(n_from + n0), arg_val(ns)});
              mqb::prefill::profile_wait(cx_, Phase::kSlabDequant);
            });
  }

  // The head's pass behind the layers: the main model's pre-mixer H of every row materialised as R, then the head over
  // (R_q, t_{q+1}) of its rows, whose K/V, compressed keys and tail ring it leaves.
  void mtp_pass() {
    combine(moe_src(), false, nullptr);   // _Y_NN (tp: _B2_NN; a dense model: _S1_NN, under tp _S2_NN): the chunk's
                                          // pre-mixer H (R_{pos} .. R_{pos+C-1})
    if (rsplit_) {   // every card folded its own rows: all of them to the head's card
      const Fiber::Crossing c = cross::owned(
          cross::kHeadRows, 2 * d_.layers - 1, cross::kResidual, 0, size_t(d_.hc_n()) * 2,
          cut_.from_owners({0, run_.C}, cards_ - 1), true);
      at_->send(c);
      if (!run_.head) return;
      at_->arrive(c);
    }
    const struct Whole {   // the head's layer runs whole on its card, over every row
      Walk& w;
      bool split;
      uint32_t r0, mine;
      ~Whole() { w.rsplit_ = split, w.r0_ = r0, w.mine_ = mine; }
    } whole{*this, std::exchange(rsplit_, false), std::exchange(r0_, 0u), std::exchange(mine_, run_.C)};
    run_each([&] { mtp_rows(); }, d_.layers);
  }
  // the head's pass over the chunk's (a run's) materialised rows, its R row C last into its hh row 0
  void mtp_rows() {
    Qwen4ExpMtpBuffers& mb = *run_.head;
    const size_t row = size_t(d_.hc_n()) * 2;
    cx_.copy(at(*p_.head_R, 0), mb.hh_row(0), row);                       // R_{pos-1}
    cx_.copy(at(*p_.head_R, row), H_(), size_t(run_.C) * row);          // rows 1..C
    const uint32_t rows = mtp_prefill_rows(run_.pos, run_.C), r0 = run_.C - rows;   // pos 0: no R_{-1}, the head starts at row 1
    if (rows > 0) {
      ctrl_ = run_.head_ctl;
      const Q4MtpFcOffsets fo = q4_mtp_fc_offsets(d_);
      const mqb::loader::Slot& fc = part_.mtp_fc;
      const Q4Layer& L = *part_.mtp;
      void* xh = s_.xg.ptr();                                   // bf16 [rows][10240] = [4 rows][2560]
      void* xe = at(s_.xg, size_t(R_) * d_.hc_n() * 2);         // bf16 [rows][2560]
      const std::string v = kernels::drafter::mtp_variant(R_, true, sh());
      // drafter_mtp_fuse_norm(ctrl, R, embed, w_e, w_h, xe, xh, ids) _PF - grid (1 + 4, rows): R_{q} and t_{q+1} for the head's
      // rows q = pos - 1 + r0 .. (the chunk's ids from r0)
      launch(kc_(v, "drafter_mtp_fuse_norm"), 1 + d_.hc, rows, 1,
             {PtrArg(ctrl()), PtrArg(at(*p_.head_R, size_t(r0) * row)), PtrArg(m_.parts[0].embed.ptr()), PtrArg(at(fc, fo.norm_embedding)),
              PtrArg(at(fc, fo.norm_hidden)), PtrArg(xe), PtrArg(xh), PtrArg(run_.ids + r0)});
      mqb::prefill::profile_wait(cx_, Phase::kNorm);
      bf16_cols(at(fc, fo.fc_embedding), d_.hidden, d_.hidden, 0, d_.hidden, rows, xe, s_.o.ptr(), d_.hidden);
      void* part = p_.head_part ? p_.head_part->ptr() : s_.partials.ptr();   // tp: the head's own rows
      void* q16 = p_.head_q16 ? p_.head_q16->ptr() : s_.q16.ptr();
      bf16_cols(at(fc, fo.fc_hidden), d_.hidden, d_.hidden, 0, d_.hidden, rows * d_.hc, xh, part, d_.hidden);
      // drafter_mtp_fuse(ctrl, fe, fh, H) - grid (10240 / 256, rows): the head layer's input, materialised
      launch(kc_(v, "drafter_mtp_fuse"), d_.hc_n() / kernels::drafter::kMtpWg, rows, 1,
             {PtrArg(ctrl()), PtrArg(s_.o.ptr()), PtrArg(part), PtrArg(H_())});
      mqb::prefill::profile_wait(cx_, Phase::kNorm);
      src_ = HcSrc::None;
      rows_ = rows;
      hc(L.hc_attn, false);   // combine _X, the down||inject slab + linear_prompt_bf16, up_mix _D512 -> x (the head's rows)
      rows_ = run_.C;
      // the k||v columns of q||gate||k||v only (the K / V the head attends later), the indexer
      require(d_.q_n() * 2 % kPfSlab == 0, "q||gate is not whole slabs");
      bf16_cols(L.qsa_qkvg.ptr(), d_.hidden, d_.qkvg_n(), 2 * d_.q_n(), d_.qkvg_n(), rows, x_(), part,
                pf_ld(d_.qkvg_n()));
      bf16_cols(L.qsa_idx.ptr(), d_.hidden, d_.idx_n(), 0, d_.idx_n(), rows, x_(), s_.idx_f32.ptr(),
                pf_ld(d_.idx_n()));
      // attention_prompt_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v) q16 _KVO - grid (2, rows): the
      // head's K / V at its positions; the kv heads only (the q heads' rows went to q16, which nothing reads)
      const std::string kvo = kernels::attention::kv_only(kernels::attention::pf_attn_prep_shape_variant(sh(), true));
      mqb::blocks::CacheRows head{mb.k(), mb.v()};
      if (d_.kv8) head.k_scales = mb.k_scale(), head.v_scales = mb.v_scale();
      mqb::blocks::AttentionWriter{.binary = d_.kv8 ? kernels::kv8_variant(kvo) : kvo, .groups = d_.kv_heads, .prompt = true}.record(
          kv_binary(d_.kv8 ? 10 : 8), go(), ctrl(), part, L.qsa_small.ptr(), b().rope(part_.rope), q16, nullptr, head,
          nullptr, {}, rows);
      // the head keeps index positions: its binaries are the untagged ones (it only proposes what the target verifies)
      const std::string qv = kernels::sparse_attention::pf_qsa_variant(R_, false, sh(), true);
      mqb::blocks::SparseAttention s;
      s.select.prep = {.binary = kv_name(qv), .entry = "sparse_attention_select_prep", .x = d_.idx_heads + 1, .y = rows};
      s.prep(mqb::prefill::block_kernels(kc_), go(), ctrl(), s_.idx_f32.ptr(), L.qsa_small.ptr(), b().rope(part_.rope),
             {mb.keys(), mb.idx_tail.ptr()}, {.q = s_.idx_q.ptr()}, [this](auto, mqb::blocks::ArgList& a) {
               if (b().pages) a.ptr(b().pages);
             });
      launch(kc_(qv, "sparse_attention_select_ring"), 1, kIdxTail, 1, {PtrArg(ctrl()), PtrArg(s_.idx_f32.ptr()), PtrArg(mb.idx_tail.ptr())});
      mqb::prefill::profile_wait(cx_, Phase::kAttnPrep);
      ctrl_ = run_.ctl;
    }
    cx_.copy(mb.hh_row(0), at(*p_.head_R, size_t(run_.C) * row), row);       // R_{pos+C-1}: the next chunk's row 0
  }

  const Q4PromptChunk k_;
  const Q4PromptCard& p_;
  const Q4Lane& t_;
  const bool tp_;                  // several cards share the copy
  const uint32_t rank_, cards_;
  mqb::prefill::Context& cx_;
  mqb::prefill::KernelCache& kc_;
  Qwen4ExpPrefillScratch& s_;
  const Q4LoadedModel& m_;
  const Q4DevicePart& part_;
  const model::Qwen4ExpDesc& d_;   // the model's
  const model::Qwen4ExpDesc& c_;   // the card's
  const std::vector<Q4PfRun> runs_;
  const Q4PfRun whole_;            // the chunk's rows as one run
  Q4PfRun run_;                    // the run selected, or whole_
  Qwen4ExpBuffers& b() const { return *run_.b; }
  PlePrompt ple_now_{};               // the prompt whose PLE rows run, under the row split
  const mqb::blocks::Control* ple_ctl_ = nullptr;
  std::optional<mqb::experts::Reader> ahead_;   // the experts in host memory, read ahead of the chunk
  const void* moe_route_ = nullptr;
  int pending_layer_ = -1;          // the layer whose output the next combine of a MoE's y materialises
  bool joined_;                     // several runs that are one request's rows, one behind the other
  bool split_;                      // tp: the indexer split by rows on this chunk (tp_split_rows)
  bool attend_ = false;             // tp: the unit's QSA layer attends in tp_rest, after the peer's selection rows
  bool routed_ = false;             // tp's row split: the unit's MoE has every route row (peer_rows), no router there
  // fin_operands: the mixer's int8 rows of x (its first linear reads them), the experts', an int3 layer's rotated ones
  bool x8_ = false, xe8_ = false, xr8_ = false;
  bool rot_f32_ = false;            // the second part's: its h rows are fp32 (q4_int3)
  // act_and_relay: the tiled weight the GEMM right after the next gated residual reads (its caller sets it), and the one
  // whose slab the slab buffer holds until that GEMM
  std::optional<mqb::blocks::Matrix> relay_;
  const void* relaid_ = nullptr;
  uint8_t* ab_ = nullptr;           // tp's row split: the unit's a||b rows where tp_hc and the peer put them (tp_ab_at)
  Fiber::Exchange::At* at_ = nullptr;   // tp: this card at the chunk's crossings (cross_at)
  uint32_t unit_ = 0;               // tp: the row-parallel units crossed so far this chunk
  const float* fold_ = nullptr;     // tp: the fold slot the pending combine reads
  const void* ctrl_ = nullptr;      // the run's Control, or the head's for its pass
  uint32_t rows_ = 0;               // the rows a combine / up_mix / linear covers: C, or the head's rows
  const uint32_t R_;                // the scratch's chunk rows (kPfC or kPfCWide): every [rows] stride, the M builds
  const bool wide_;                 // a chunk past kPfC rows - the block-store slabs, linear_prompt_bf16_T0_R
  const Fiber cut_;         // the rows each card computes where the chunk is split between them
  // tp: the gated residuals split by rows (Q4PromptChunk::split) - this card's first row and rows of the chunk (0 and C
  // without the split); its fold, norm and up-mix cover those, the blocks every row
  bool rsplit_;
  uint32_t r0_, mine_;
  const bool i8_sums_;   // tp: the partial sums cross as int8 rows (mqb/fiber/ubers_meer_fiber.h)
  const mqb::fiber::UbersMeerSums i8_sum_ = tp_i8_sum(d_, R_);
  HcSrc src_ = HcSrc::None;
  void* slices_ = nullptr;   // what a pending Slices combine folds off the card (tp: fold_)
  bool y_slices_ = false;    // the pending _Y fold reads slices_ (a mixer's bf16 partial), not y_()
};

void* q4_cross_base(const Q4PromptCard& card, const Q4Lane& t, uint32_t buffer) {
  const Qwen4ExpPrefillScratch& s = *card.s;
  switch (buffer) {
    case cross::kFold0: return t.fold[0];
    case cross::kFold1: return t.fold[1];
    case cross::kXRows: return t.x;
    case cross::kResidual: return t.H;
    case cross::kLayerRoutes: return s.routes.ptr();
    case cross::kRouteLanding: return t.routes;
    case cross::kConvLanding: return t.ple_ring;
    case cross::kSelectionRows: return t.lists ? t.lists : s.lists.ptr();
    case cross::kPacked: return t.packed;
    case cross::kRotStaging: return s.xg.ptr();
    case cross::kKept: return card.kept;
    case cross::kTapRows: return card.tap_rows;
    default: return t.rot_box;
  }
}

Qwen4ExpPrefillScratch::Qwen4ExpPrefillScratch(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t max_len_,
                                               uint32_t rows_)
    : desc(d), max_len(max_len_), rows(rows_) {
  mqb::blocks::gpu_state::allocate<l0::Mem>(ctx, *this, prefill_sizes(d, max_len, rows),
                                            [](std::string_view) { return l0::MemKind::Device; });
}

mqb::prefill::Context::Groups pf_groups(const model::Qwen4ExpDesc& d) {
  return kernels::is_set(kernels::shapes(d), kernels::kQwen4Moe) ? mqb::prefill::Context::Groups::SideBySide : mqb::prefill::Context::Groups::InOrder;
}

size_t Qwen4ExpPrefillScratch::bytes() const { return mqb::blocks::gpu_state::buffer_bytes<l0::Mem, PrefillSizes>(*this); }

void prepare_mixer_slabs(l0::Context& ctx, mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc,
                         Q4DevicePart& part, size_t bytes, mqb::prefill::Int8State* i8) {
  if (!bytes) return;
  auto storage = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
  size_t offset = 0;
  decltype(part.mixer_weights) weights;
  for (const Q4Layer& layer : part.layers)
    for (const mqb::loader::Slot* slot : {&layer.gdn_qkvz, &layer.gdn_out, &layer.qsa_qkvg, &layer.qsa_o}) {
      if (!*slot) continue;
      const mqb::blocks::Matrix w = matrix(*slot);
      const uint32_t K = w.K, N = w.N;
      if (i8) {   // the int8 walk's requant of each slab (the scales prepare_pf_int8's), the slabs back to back
        const uint32_t Kq = mqb::prefill::int8_padded_k(K);
        const mqb::blocks::RotatedColumns columns{w, i8->sign_bits(Kq).ptr(), i8->scales(cx, kc, w).second.ptr()};
        uint8_t* slab = at(*storage, offset);
        for (uint32_t n0 = 0; n0 < N; n0 += pf_slab_width(N, n0))
          columns.record(kc, mqb::prefill::block_launches(cx), slab + size_t(Kq) * n0, n0, pf_slab_width(N, n0));
        weights.emplace(w.data, slab);
        offset += size_t(Kq) * N;
        continue;
      }
      uint16_t* slab = reinterpret_cast<uint16_t*>(at(*storage, offset));
      for (uint32_t n0 = 0; n0 < N; n0 += pf_slab_width(N, n0))
        int4_slab(kc, mqb::prefill::block_launches(cx), w, slab + size_t(n0) * K, n0, pf_slab_width(N, n0), false);
      weights.emplace(w.data, slab);
      offset += size_t(K) * pf_ld(N) * sizeof(uint16_t);
    }
  cx.wait();
  require(offset == bytes, "the resident mixer slabs do not match the prefill plan");
  (void)cx.take_launch_metrics();
  part.mixer_weights = std::move(weights);
  l0::written_once::landed(ctx, "the mixers' unpacked weights of the prompt pass", storage->ptr(), storage->size());
  part.mixer_slab = std::move(storage);
}

void prepare_hc_slabs(l0::Context& ctx, mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, const model::Qwen4ExpDesc& d,
                      Q4DevicePart& part, size_t bytes) {
  const kernels::ShapeSet& sh = kernels::shapes(d);
  const Q4HcOffsets o = q4_hc_offsets(d, true);
  const uint32_t K = d.hc_n(), LD = kernels::residual::pf_hc_down_ld(sh), K2 = 2 * d.hc_low;
  const std::string up = kernels::residual::pf_hc_up_gemm_variant(kPfC, sh);
  // `total` bytes, a block's run after the other
  const auto blocks = [&](size_t total, const char* what, auto& by_block, auto&& make) {
    auto mem = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, total);
    size_t offset = 0;
    for (const Q4Layer& layer : part.layers)
      for (const mqb::loader::Slot* block : {&layer.hc_attn, &layer.hc_mlp}) {
        uint8_t* const p = at(*mem, offset);
        by_block.emplace(block->ptr(), reinterpret_cast<decltype(by_block.begin()->second)>(p));
        offset += make(*block, p);
      }
    cx.wait();
    require(offset == total, std::string(what) + " do not match the prefill plan");
    l0::written_once::landed(ctx, what, mem->ptr(), mem->size());
    return mem;
  };
  if (d.pf_int8)
    part.hc_up_i8 = blocks(hc_up_i8_bytes(d, part.first, part.end), "the residuals' int8 weights of the prompt pass", part.hc_ups_i8,
                           [&](const mqb::loader::Slot& block, uint8_t* w) {
                             cx.launch(kc(up, "residual_hyper_up_requant"), K / 16, 1, 1,
                                       {PtrArg(at(block, o.up)), PtrArg(w), PtrArg(w + size_t(K2 / 2) * K)});
                             return size_t(K) * (K2 / 2 + sizeof(float));
                           });
  if (bytes)
    part.hc_slab = blocks(bytes, "the residuals' unpacked weights of the prompt pass", part.hc_slabs,
                          [&](const mqb::loader::Slot& block, uint8_t* p) {
                            const size_t down = size_t(K) * LD * 2;
                            cx.launch(kc(kernels::residual::pf_hc_slab_variant(sh), "residual_hyper_slab_i8"), LD / 16, K / 8, 1,
                                      {PtrArg(at(block, o.down)), PtrArg(p), arg_val(0u), arg_val(LD)});
                            if (d.pf_int8) return down;
                            cx.launch(kc(up, "residual_hyper_up_slab_i8"), K / 16, K2 / 8, 1,
                                      {PtrArg(at(block, o.up)), PtrArg(p + down), arg_val(0u), arg_val(K)});
                            return down + size_t(K2) * K * 2;
                          });
  (void)cx.take_launch_metrics();
}

// a card holds kTpPfChunks chunks' buffers
static_assert(model::kQwen4.prompt.exchange.at(kTpCards).lanes == kTpPfChunks &&
              model::kFlashNext.prompt.exchange.at(kTpCards).lanes == kTpPfChunks);

bool rotation_parts(const Q4LoadedModel& m) {
  if (!m.desc.forms.any_int3()) return false;
  const model::Qwen4ExpDesc card = model::q4_tp_card(m.desc, 0);
  const kernels::ShapeSet& sh = kernels::shapes(m.desc);
  return std::filesystem::exists(kernels::path(
      (pf_fp32(card, mqb::prefill::kQ4Int3) ? kernels::experts::tp_pf_rot_h_quant_variant(sh) : kernels::experts::tp_pf_rot_h_variant(sh)) +
      "_PARTS"));
}

Q4ChunkWalk::Q4ChunkWalk(const Q4PromptChunk& chunk) : w_(std::make_unique<Walk>(chunk)) {}
Q4ChunkWalk::~Q4ChunkWalk() = default;
Q4ChunkWalk::Q4ChunkWalk(Q4ChunkWalk&&) noexcept = default;
Q4ChunkWalk& Q4ChunkWalk::operator=(Q4ChunkWalk&&) noexcept = default;
void Q4ChunkWalk::whole() { w_->whole_chunk(); }
void Q4ChunkWalk::unit(const ChunkUnit& now, mqb::fiber::UbersMeerFiber::Exchange::At& at) {
  w_->cross_at(&at);
  w_->record(now);
}
void Q4ChunkWalk::tail(mqb::fiber::UbersMeerFiber::Exchange::At& at) {
  w_->cross_at(&at);
  w_->tp_wait();
  w_->end();
}

size_t q4_last_row_bytes(const model::Qwen4ExpDesc& d) {
  return (size_t(d.hc_n()) * 2 + size_t(d.hidden) * 4 + size_t(d.hc) * 4 + 63) / 64 * 64;
}

void q4_prompt_head(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, const Q4LoadedModel& m,
                    const Q4DevicePart& part, Qwen4ExpBuffers& b, const void* kept, const void* R_last,
                    const model::Qwen4ExpDesc& card, uint32_t cards, uint32_t rank, bool i8_sums) {
  const model::Qwen4ExpDesc& d = m.desc;
  const kernels::ShapeSet& sh = kernels::shapes(d);
  if (!part.final_mixer || !part.lm_head || part.lm_head.way.out != mqb::loader::Form::Int8Rows ||
      part.lm_head.N != card.vocab)
    throw std::runtime_error("q4_prompt_head: card " + std::to_string(rank) +
                             " holds no final mixer or no int8 share of lm_head");
  const Q4HcOffsets o = q4_hc_offsets(d, false);
  const auto* const H = static_cast<const uint8_t*>(kept);
  const uint8_t* const pending = H + size_t(d.hc_n()) * 2;
  const uint8_t* const inj = pending + size_t(d.hidden) * 4;
  // decode's final mixer at M 1 over the row: its H with what is pending folded in, or (R_last: the MTP head's pass
  // folded it) the row as it is
  const std::string fold = R_last             ? kernels::residual::hc_combine_norm_variant(1, HcSrc::None, 0, true, sh)
                           : cards > 1 && !i8_sums ? kernels::residual::tp_head_fold_variant(sh)
                           : d.dense()        ? kernels::residual::hc_combine_norm_variant(1, HcSrc::Slices, 1, true, sh)
                                              : kernels::residual::hc_combine_norm_variant(1, HcSrc::Y, 0, true, sh);
  cx.launch(kc(fold, "residual_hyper_combine_norm"), d.hc, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(R_last ? R_last : H), PtrArg(R_last ? R_last : pending),
             PtrArg(R_last ? b.inj.ptr() : static_cast<const void*>(inj)), PtrArg(at(part.final_mixer, o.norm)),
             PtrArg(b.xn.ptr())});
  cx.launch(kc(kernels::residual::hc_down_i8_variant(1, false, false, sh), "residual_hyper_down_i8"), o.down_n / 16, 1, 1,
            {PtrArg(at(part.final_mixer, o.down)), PtrArg(b.xn.ptr()), PtrArg(b.down_f32.ptr())});
  cx.launch(kc(kernels::residual::hc_up_mix_variant(1, false, true, sh), "residual_hyper_up_mix"), d.hidden / 16, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(b.down_f32.ptr()), PtrArg(at(part.final_mixer, o.up)), PtrArg(b.xn.ptr()),
             PtrArg(b.x.ptr()), PtrArg(b.inj.ptr())});
  const mqb::blocks::Matrix lm = matrix(part.lm_head);
  mqb::blocks::StepLinear{.w = lm, .rule = mqb::blocks::StepLinear::Rule::OneRow}
      .record(mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx), 1, b.x.ptr(), b.logits.ptr());
  const mqb::blocks::BestId best = mqb::blocks::BestId::of(1, 1, card.vocab, card.vocab_used, cards > 1, rank);
  best.parts(mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx), b.logits.ptr(), b.argmax_part.ptr(), 1);
  best.pick(mqb::prefill::block_kernels(kc), mqb::prefill::block_launches(cx), b.control.ptr(), b.argmax_part.ptr());
  mqb::prefill::profile_wait(cx, Phase::kHead);
}

std::unique_ptr<mqb::prefill::Int8State> prepare_pf_int8(l0::Context& ctx, mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc,
                                                    const Q4DevicePart& part, const model::Qwen4ExpDesc& card,
                                                    uint32_t rows) {
  auto q = std::make_unique<mqb::prefill::Int8State>(ctx, pf_int8_max_k(card), rows);
  for (uint32_t l = part.first; l < part.end; ++l) {
    const Q4Layer& L = part.layer(l);
    for (const mqb::loader::Slot* w : {card.is_qsa(l) ? &L.qsa_qkvg : &L.gdn_qkvz, card.is_qsa(l) ? &L.qsa_o : &L.gdn_out}) {
      require(*w && w->way.out == mqb::loader::Form::Columns && (w->way.bits == 4 || card.forms.int8()),
              "layer " + std::to_string(l) + "'s dense linears are not int4 layout 0 (or the W8A16 export's int8 "
              "layout 4): the int8 prompt pass rotates those only");
      q->scales(cx, kc, matrix(*w));
    }
  }
  return q;
}

void moe_counts_flush() {
  MoeCounts& mc = moe_counts();
  if (!mc.path || mc.used == 0) return;
  if (std::FILE* f = std::fopen(mc.path, "ab")) {
    std::fwrite(mc.buf, 4, mc.used, f);
    std::fclose(f);
  }
  mc.used = 0;
}

}  // namespace model::qwen4
