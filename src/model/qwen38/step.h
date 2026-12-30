#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

#include "l0/memory.h"
#include "model/settings.h"
#include "model/qwen38/weights.h"
#include "model/qwen38/buffers.h"
#include "model/qwen38/attn.h"
#include "model/qwen_vision/chunk_rows.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/prefill/prefill_backend.h"

namespace mqb::prefill {
class Int8State;
}  // namespace mqb::prefill
namespace model::q38 {

   // mqb/prefill/int8.h, h8 path

// **A request's images (`media`, qwen_vision::ChunkRows - every walk below takes one per chunk or run).** The prompt pass reads the
// chunk's rotary positions (t, h, w) through the attention writers' _MR builds and replaces the embedding gather's
// rows that are image tokens with the media's rows, on the in-order list before the first layer. The engines always
// pass a `media`: a text request's staging (RowStage::stage with no mqb::media_tower::Placed) holds the index positions, so the
// writers are the _MR builds for every request. A null `media` runs the plain builds at index positions, bitwise what
// the _MR builds do with that identity table. A pass's runs each their own; a two-card walk gives each card its own
// staging of the same chunk.
//
// Every walk appends to the L0 list alone: the caller has uploaded the ids into `s.ids` and set each run's
// `Control::{pos, n_active}` (after a `wait()`, because the list is asynchronous).
//
// `q` is the int8 path's state and must be non-null iff `backend` is L0Int8. Every int4 linear's column scales must
// already be in it: `Int8State::scales` on a new weight waits on the host, which a recorded chunk must never contain.
//
// `kv` is kv_k_mem / kv_v_mem's layout (PersistentBuffers::kv_lay): at int8 the
// FA layers write the int8 rows and scales through attention_step_prep_kv8, then widen the raw
// integers once and run flash with the original scale arithmetic.
//
// `taps` (a drafter that taps the model): after the input fold of layer s (`resid` = layer s - 1's
// output) the chunk's rows r0 .. C - 1 of every tap whose site is s go to `dst` laid out [row - r0][tap][hidden]
// bf16 (one 2D copy per tap: Context::copy_2d), i.e. the prefill's taps of the positions the drafter's ring will
// read. Null (the default) is the walk above, unchanged. A tap of the LAST layer's output is not built here (its
// fold is step_head's, last row only).
struct PrefillTaps {
  void* dst = nullptr;
  const std::vector<std::vector<uint32_t>>* sites = nullptr;   // model::q38::tap_sites(desc, layers)
  uint32_t n_taps = 0;
  uint32_t r0 = 0;
};
//
// `slot`: the request the run belongs to - its GDN state and conv ring
// (one whole-model state / ring each, in place of gdn_state_mem / conv_ring_mem, which then only size-check the
// layout) and its KV range from `kv_base` (every layer's rows and scales moved there, KvLayout::at_base: the
// attention writes and reads the request's positions only). Null: the buffers' own. `pages` set (the request's KV page
// table, its first entry), the KV range is
// paged - the attention's paged twins (model/qwen38/attn.h) over each layer's whole cache; kv_base moves no
// pointer then.
struct PrefillSlot {
  void* gdn_state = nullptr;
  void* conv_ring = nullptr;
  uint32_t kv_base = 0;
  const void* pages = nullptr;
  // the page table's positions (a KV page pool's sequences each own a region of kv_pages(cap) entries, so
  // kv_base + pos may pass the allocation's max_len); 0: max_len.
  uint32_t positions = 0;
};
// ONE prompt pass over several requests' rows. A run is one request's rows [row0, row0 + rows) of the pass, at its
// positions pos .. pos + rows - 1, its own state (`slot`) and its
// Control `ctrl` (pos / n_active set by the caller, as above); `taps` of the run's rows, r0
// counted from the run's first row. The caller has uploaded every run's ids into `s.ids` at its row0. The runs are
// contiguous from row 0 in order, together at most the chunk cap, each slot at most once but for a prompt's parts
// (pass_error).
//
// The embedding, every linear, norm and residual fold run ONCE over all the pass's rows; each
// layer's GDN chain and attention (prep, attention, gate; at int8 its widening) run once a run, one run after the
// other on the in-order list, on the run's row slice - every per-run kernel is bounded by its run's rows, so a run
// reads and writes only its own rows and state. A run's results are bitwise its alone chunk's where the pass's width
// takes the same kernel class as the run's own (the linears are row-independent within a class); otherwise they
// differ by the other class's bf16 rounding.
// Runs of one pass that follow each other may be a prompt's rows and the rows behind them: each goes on from the state
// the one before leaves. `state_at` (a snapshot point at the run's end) is called behind the run's rows of every GDN layer with the
// layer's ordinal: it appends the copies of that layer's state and ring, which the next run rewrites.
struct PassRun {
  uint32_t row0 = 0, rows = 0, pos = 0;
  void* ctrl = nullptr;
  const PrefillSlot* slot = nullptr;
  const PrefillTaps* taps = nullptr;
  const qwen_vision::ChunkRows* media = nullptr;
  const std::function<void(uint32_t gdn)>* state_at = nullptr;
};
// What step_pass refuses about a pass's runs over `layers` layers and `max_len` positions, null where it takes them.
inline const char* pass_error(std::span<const PassRun> runs, uint32_t max_len, uint32_t layers) {
  for (size_t i = 0; i < runs.size(); ++i) {
    const PassRun& r = runs[i];
    if (r.rows == 0 || r.ctrl == nullptr) return "a run without rows or Control";
    if (r.row0 != (i == 0 ? 0 : runs[i - 1].row0 + runs[i - 1].rows)) return "the runs are not contiguous in order";
    if (size_t(r.pos) + r.rows + (r.slot ? r.slot->kv_base : 0) >
        size_t(r.slot && r.slot->positions ? r.slot->positions : max_len))
      return "a run's pos + rows exceeds its slot's positions";
    if (r.taps && !(r.taps->dst && r.taps->sites && r.taps->sites->size() == size_t(layers) + 1 && r.taps->sites->back().empty()))
      return "a run's taps do not cover every layer, or tap the final norm's fold";
    for (size_t j = 0; j < i; ++j) {
      if (runs[j].ctrl == r.ctrl) return "two runs with one Control in a pass";
      // the rows behind a snapshot point right after those up to it: they go on from the state left there
      const PassRun& b = runs[i - 1];
      const bool goes_on = b.slot == r.slot && b.state_at != nullptr && r.pos == b.pos + b.rows;
      if (runs[j].slot == r.slot && !goes_on) return "two runs of one slot in a pass";
    }
  }
  return nullptr;
}
void step_pass(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m, uint32_t max_len,
               std::span<const PassRun> runs, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem,
               l0::Mem& kv_v_mem, const model::q38::KvLayout& kv, mqb::prefill::PrefillBackend backend, mqb::prefill::Int8State* q)
  pre((q != nullptr) == (backend == mqb::prefill::PrefillBackend::L0Int8))
  pre(!runs.empty() && runs.front().row0 == 0)
  pre(size_t(runs.back().row0) + runs.back().rows <= s.chunk_cap());
// A chunk between cards (`--parallel tp`): one card's
// chunk as 2 x layers UNITS, so the units of two chunks in flight can interleave with the crossings between them.
// Unit u is layer u / 2's mixer (u even) or MLP (u odd), on the card's slice (model::tp_card_desc):
//
//   u == 0   embedding_prompt of io.ids into io.resid, then layer 0's leading norm (residual_prompt_fold SP0 +
//            residual_prompt_norm into x)
//   u > 0    cards_prompt_fold of the previous unit's two halves - io.p0 card 0's, io.p1 card 1's (this card's own
//            output and the landing buffer the peer's crossing filled) - into io.resid, then residual_prompt_norm with
//            the unit's norm: the layer's input norm into x (mixer) or its post-attention norm into mixer_out (MLP)
//   then     the unit's body - walk_layers' launches for that half-layer at the card's shapes (step.cc mixer_body /
//            mlp_body) - its row-parallel linear (out_proj, o_proj, down) writing this card's half as the bf16 words
//            that cross into io.own_b where tp_half_bf16(C), else fp32 into io.own (both [pad256(C)][hidden]), which
//            the caller rounds into io.own_b (tp_pack: the same words). They must survive until the next unit's fold.
//
// Only io.resid, io.own and io.own_b outlive a unit; every other scratch buffer is dead between units, so the chunks
// in flight share one PrefillScratch. The fold replaces one card's residual_prompt_fold, so a unit differs from one card only in the
// row-parallel linears' K split (judged, not bitwise; both cards compute the same bits). L0 backends, flash
// attention, bf16 or int8 KV; `ctrl` holds the chunk's pos / n_active. The caller orders the crossings. A pass of
// several runs (PassRun, at the card's shapes) takes the fold, the norm and the linears over every run's rows, a mixer
// unit's GDN chains and attention once a run on its rows and slot.
// A unit's two halves as both cards fold them, card 0's first: bf16 rows, or with their scales `s` int8 rows
// (mqb/fiber/ubers_meer_fiber.h: a scale a row and 64 columns). `from`: the halves from row `row` on.
struct TpHalves {
  const uint8_t* p[2] = {nullptr, nullptr};
  const float* s[2] = {nullptr, nullptr};
  bool int8() const { return s[0] != nullptr; }
  explicit operator bool() const { return p[0] && p[1]; }
  TpHalves from(size_t row, size_t hidden) const {
    TpHalves h = *this;
    for (int i = 0; i < 2; ++i) {
      h.p[i] += row * hidden * (int8() ? 1 : 2);
      if (int8()) h.s[i] += row * (hidden / mqb::fiber::UbersMeerFiber::kI8Group);
    }
    return h;
  }
};
struct TpUnitIo {
  const void* ids = nullptr;   // unit 0: the chunk's C ids
  void* resid = nullptr;       // bf16 [C][hidden]
  float* own = nullptr;        // fp32 [pad256(C)][hidden]: this card's half of the unit's row-parallel output
  uint16_t* own_b = nullptr;   // bf16 [pad256(C)][hidden]: the same half rounded, what crosses and what folds
  TpHalves halves;             // u > 0: the previous unit's
  // A chunk whose fold and norm the cards split by rows (step_tp_glue): where the unit's normed rows are, in place of
  // the scratch's x / mixer_out and of the int8 state's rows - bf16 [pad256(C)][hidden], and int8
  // [pad256(C)][hidden] with a scale a row. Each card writes its own rows there, the other cards' cross into them.
  uint16_t* normed = nullptr;
  uint8_t* normed_q = nullptr;
  float* normed_s = nullptr;
};
// A unit recorded whole, or in two parts with another chunk's launches between them: First is the products that read
// the unit's normed rows (qkv||z and a||b, q||k||v, gate||up; unit 0 with its embedding and norm before them), Rest
// everything behind them. Nothing recorded between the two may write the scratch's partials, a||b rows, x or
// mixer_out, or the int8 state.
enum class TpPart { Whole, First, Rest };
// What unit `unit`'s norm writes for a chunk of C rows: bf16 rows, int8 rows with their scales, or both (the input
// norm of a GDN layer where it quantises: a||b reads the bf16 rows).
struct TpNormed {
  bool bf16 = false, int8 = false;
};
// `every_chunk`: PrefillScratch::int8_every_chunk.
TpNormed tp_normed(const model::ModelDesc& d, uint32_t unit, uint32_t C, mqb::prefill::PrefillBackend backend, bool every_chunk);
// The start of unit `unit` > 0 over the rows [row0, row0 + rows) of a chunk of C rows alone: the fold of the previous
// unit's halves into io.resid's rows and the unit's norm into those rows of io.normed / io.normed_q, io.normed_s (as
// tp_normed says). The kernels and each row's bits are step_tp_unit's; the rest of the unit is its First and Rest
// parts, which read io.normed*.
void step_tp_glue(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m, uint32_t C,
                  uint32_t unit, uint32_t row0, uint32_t rows, const TpUnitIo& io,
                  mqb::prefill::PrefillBackend backend = mqb::prefill::PrefillBackend::L0, mqb::prefill::Int8State* q = nullptr);
void step_tp_unit(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m, uint32_t max_len,
                  std::span<const PassRun> runs, uint32_t unit, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem,
                  l0::Mem& kv_k_mem, l0::Mem& kv_v_mem, const model::q38::KvLayout& kv, const TpUnitIo& io,
                  mqb::prefill::PrefillBackend backend = mqb::prefill::PrefillBackend::L0, mqb::prefill::Int8State* q = nullptr, TpPart part = TpPart::Whole);
// After the last unit of the prompt's last chunk: the last row's fold (halves / resid_row at that row), the final
// norm, the card's int8 vocabulary half of lm_head (the tensor-parallel linear_step_int8 binary) and cards/step.cl's argmax over it, whose ids
// start at `id_base` with `vocab_used` real rows - the winner's id and value into ctrl (out_token / out_value,
// cur_token, pos += n_active). The caller joins the two cards' winners.
// `normed_row` non-null when the last row's fold and final norm were already run (step_tp_final, with the
// MTP head): the fold and the norm are skipped and lm_head reads it (halves / resid_row unused).
// Whether a unit of C rows writes its half as bf16 itself: the GEMMs' bf16 store takes chunks past the small forms'.
bool tp_half_bf16(uint32_t C);
// The unit's half `own` (rows [0, C), fp32) rounded into `out` (bf16, the same pitch): what crosses and what folds.
void tp_pack(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const float* own, uint16_t* out, uint32_t C);
void step_tp_head(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m, void* ctrl,
                  const TpHalves& halves, void* resid_row, uint32_t vocab_used, uint32_t id_base,
                  const void* normed_row = nullptr);

// the MTP head's KV for a TP card's chunk. The head is whole on each card, so its front runs at the head's own shapes (`head`: the one-card descriptor) in the
// card's scratch. step_tp_final first: the last unit's two halves folded into every row of
// `resid` and the final norm of every row into `hid` rows 1..C (step_mtp_kv's step 1 with the TP fold). Then
// step_tp_mtp_kv: step_mtp_kv's steps 2-5 over the pairs (hid[r], ids[r]) at positions pos - 1 + r (pos 0: rows
// 1..C-1) in passes of at most tp_mtp_kv_pass(s) rows - the card's pf_q holds a row of half the head's q heads - each
// pass on its own head Control hctl[p] (the host sets pos = the pass's first position, n_active its rows, before the
// pair is appended), its bf16 linears dequantised through `slab` (bf16
// [10240][1024] at least: the card's own slab is [8704][1024]). `kv` is the head's layer on this card; `pages` a
// sequence slot's KV page table (the layer whole), as step_mtp_kv's.
void step_tp_final(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m,
                   const TpHalves& halves, void* resid, uint16_t* hid, uint32_t C);
inline uint32_t tp_mtp_kv_pass(const model::q38::PrefillScratch& s) { return s.chunk_cap() / 2; }
void step_tp_mtp_kv(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m,
                    const model::ModelDesc& head, void* const* hctl, l0::Mem& slab, const uint32_t* ids, uint32_t pos,
                    uint32_t C, uint16_t* hid, const model::q38::KvLayer& kv, const void* pages = nullptr);

// The tail only the LAST chunk runs: the final norm on the last row, `lm_head`
// at M = 1 through the EXISTING decode binary, and the two argmax stages --
// the `Control` handoff. `last_row` is the row of the last chunk that holds the
// final position.
//
// `normed_row`: non-null when the final norm of the last row has already been
// written there (step_mtp_kv normalises every row); the two norm launches are skipped
// and lm_head reads it. Null is the walk above, unchanged.
void step_head(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m,
               void* ctrl, uint32_t last_row, const void* normed_row = nullptr);
// behind a pass, the MTP head's K/V for the chunk.
// First the main model's final norm on EVERY row r into `hid` row 1 + r (bf16
// [chunk_cap + 1][5120]; row 0 is h_{pos-1}, the caller's copy of MtpBuffers::hh row 0).
// Then the head over the pairs (hid[r], ids[r]) = (h_{pos-1+r}, x[pos+r]) at positions
// pos - 1 + r, r < C - the previous chunk's last position is filled here, the chunk's
// own last position by the next chunk or the first draft/verify. At pos = 0 there is
// no h_{-1}: rows 1..C-1 only, at positions 0..C-2. Only the K/V are computed (fc,
// input_layernorm, the k||v slabs of q||k||v, attention_step_prep), which is all a later draft
// reads. `hctl` must hold pos = max(pos, 1) - 1 and n_active = the row count (the
// caller sets both, like Control before the pass). L0 backends only (linear_prompt_bf16).
// `kv` is the head's one layer (MtpBuffers::kv_lay.layer(...)): bf16, or the
// int8 rows and scales, written by attn_prep_chunk. `pages` a slot's KV page table (the
// layer whole), as PrefillSlot's.
// `row0` / `ids` (a pass's run, step_pass): the run's rows start at row0 of the pass's scratch, its ids at `ids`
// (null: s.ids). `normed`: step 1 already ran (step_mtp_norm) - a pass norms every run's rows before any run's head
// pass writes the scratch.
void step_mtp_kv(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s,
                 const model::q38::Weights& m,
                 void* hctl, uint32_t pos, uint32_t C, uint16_t* hid, const model::q38::KvLayer& kv,
                 const void* pages = nullptr, const uint32_t* ids = nullptr, bool normed = false);
// step_mtp_kv's step 1 alone: the final norm of the pass's rows [row0, row0 + C) into hid rows 1..C.
void step_mtp_norm(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, model::q38::PrefillScratch& s, const model::q38::Weights& m, uint32_t row0,
                   uint32_t C, uint16_t* hid);
// Rows step_mtp_kv runs the head over.
inline uint32_t mtp_kv_rows(uint32_t pos, uint32_t C) { return pos == 0 ? C - 1 : C; }

// on a dense model's one-card walk (and a tp card's unit) l0-int8's linears (the
// MLP's, and the mixer's: walk_layers, step_tp_unit) take the bf16 l0 walk on a chunk of at most the settings' prompt.int8_bf16_rows rows
// - linear_prompt_int4, or the slab walk with linear_prompt_bf16_short - instead of the h8 walk, whose per-chunk rotated int8
// rebuild of every weight costs a full chunk's time whatever the rows (tools/probe/probe_int8_short.cc). Not
// bitwise: those rows' MLP is bf16 math. The chunk is then l0's launch for launch. With `every_chunk`
// (PrefillScratch::int8_every_chunk, `--deterministic`) every chunk keeps the h8 walk: a request's rows fall in chunks of other sizes alone, beside other
// requests in one pass and on a prefix cache hit, and the bf16 rule would give the same rows bf16 math in one and int8
// in another.
inline constexpr std::string_view kInt8Linears = "linears";   // FamilyInfo::int8_products: every int4 linear of a layer
inline mqb::prefill::PrefillBackend dense_mlp_backend(mqb::prefill::PrefillBackend b, uint32_t C, uint32_t cards, bool every_chunk) {
  return b == mqb::prefill::PrefillBackend::L0Int8 && C <= model::kQwen38.prompt.int8_bf16_rows->at(cards).rows && !every_chunk ? mqb::prefill::PrefillBackend::L0 : b;
}

}  // namespace model::q38
