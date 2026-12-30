#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "model/qwen4/weights.h"
#include "model/qwen4/buffers.h"
#include "model/qwen4/chunk_units.h"
#include "model/qwen4/sizes.h"
#include "model/qwen4/qwen4exp.h"
#include "model/qwen_vision/chunk_rows.h"
#include "mqb/blocks/control.h"
#include "mqb/experts/ahead.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"

// Qwen3.8-Flash-Next's prefill - one chunk of at most kPfC positions (or kPfCWide, the
// scratch's rows; past kPfC the int4 slabs dequantise in the block-store form and the slab GEMMs run N-fastest,
// both bit-identical to the plain pair, so a 4096-row chunk is two 2048-row chunks bitwise) through every layer on the
// Level Zero list, no host
// wait inside it. The walk, per chunk:
//
//   the embedding  embedding_prompt (the chunk's ids; layer 0's combine _E repeats the rows into the 4 streams)
//   a gated res.   residual_hyper_combine_norm (M = C: folds what is pending - _E / _S1 / _Y / _X) · the down||inject slab from
//                  its int8 form, {10240, 336} (residual_hyper_slab_i8, one 512-column slab) + linear_prompt_bf16 · residual_hyper_up_mix _D512_Q8 (M = C)
//   GDN layer      HC · qkv||z: 16 slabs (linear_unpack_int4_1024 int4 layout 0 | linear_unpack_bf16) + linear_prompt_bf16 (past 1024 rows
//                  linear_prompt_bf16_T0_B16: bf16 partials) · a||b
//                  linear_prompt_rows_bf16 (hidden 2560) · the recurrent block (Qwen3.8's GDN binaries, the head delta_prompt_head_SIG_OB; the
//                  front / head _PB on bf16 partials) ·
//                  out_proj 3 slabs (linear_unpack_int4 | linear_unpack_bf16) + linear_prompt_bf16 · HC · the MoE
//   QSA layer      HC · q||gate||k||v 13 slabs + linear_prompt_bf16 · the indexer bf16 slab {2560, 640} + linear_prompt_bf16 (pitch 768) ·
//                  attention_prompt_prep_q16 _Q24KV2 (q / k (1 + w) norms, partial RoPE, every row's K / V at its position) ·
//                  sparse_attention_select_prep _PF (M = C: the query heads, every block the chunk completes - its older raw keys from
//                  the tail ring) · sparse_attention_select_ring (the last 8 raw keys) · [sparse rows: sparse_attention_select_score + sparse_attention_select
//                  (decode's code at M = C)] · [rows <= 2050: attention_prompt _Q24KV2]
//                  · [rows >= 2051: sparse_attention_prompt over each row's own list] · attention_prompt_gate (attention_prompt_composed _Q24KV2) ·
//                  o_proj 3 slabs + linear_prompt_bf16 · HC · the MoE
//   the MoE        the router pf_gemv_bf16 {2560, 528} · experts_step_table_route (decode's binary on grid (1, C)) · experts_prompt_table_sort ·
//                  experts_prompt_table_gather_routed · gate||up experts_prompt_int4 SiLU _SHX (the shared expert's rows from x) · down
//                  experts_prompt_int4 · experts_prompt_table_combine (y: the next combine folds it)
//   the PLE layer  (before its attn side) combine _Y_NN (materialise H) · embedding_ngram_step_gather _PF (the
//                  chunk's ids, the id ring before pos) · key||value 13 bf16 slabs + linear_prompt_bf16 · embedding_ngram_prompt_gate ·
//                  embedding_ngram_prompt_conv · embedding_ngram_prompt_ring; its attn side's combine is _X
//
// **The rounding chains**, everywhere a decode kernel's twin exists, ARE that kernel's: the HC, the indexer prep /
// score / select, the route, the PLE gather and block (cut in three launches), the combine (experts_step_table_down's epilogue
// over sorted rows), the GDN gate (delta_prompt_head _SIG = residual_step_gated_head _SIG). What differs from decode is where the
// linears' sums are formed (DPAS over bf16 slabs against the GEMVs' split-K orders), the GDN's chunked recurrence
// against the step, and the attention's walks (flash tiles against decode's waves) - so prefill's state is decode's
// to a cosine bar, its routes and selections decode's except near-ties.
namespace mqb::prefill {
class Int8State;
}
namespace model::qwen4 {

// Every allocation prefill_sizes names, exactly those (allocated by the first prefill: a
// decode-only engine holds none). One per device, at `rows` chunk rows (kPfC or kPfCWide: Q4LoadedModel::pf_rows).
struct Qwen4ExpPrefillScratch {
  Qwen4ExpPrefillScratch(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kPfC);
  l0::Mem H, xn, x, down_f32, inj, partials, slab, idx_f32, idx_q, scores, lists, diag, q16, o, attn_out, ab, gdn, logits,
      routes, hdr, tiles, row_tok, pair_row, xg, h, y, ple_ids, cnt, items;
  const model::Qwen4ExpDesc& desc;
  uint32_t max_len;
  uint32_t rows;   // a chunk's most rows: every [rows] stride of the walk, the M = rows binaries
  // desc.pf_int8: the device's int8 walk state, owned beside the scratch (its bytes are
  // pf_int8_bytes', not prefill_sizes'); the column scales of every int4 dense linear the walk runs are computed
  // (prepare_pf_int8) before the first chunk is appended. Null: the l0 walk.
  mqb::prefill::Int8State* i8 = nullptr;
  size_t bytes() const;
};
// `bytes` (mixer_slab_plan's, or 0: none) of the part's mixer slabs, made now by the walk's own slab kernels: bf16, or
// with `i8` (the int8 walk's state, its scales computed: prepare_pf_int8) the rotated int8 columns of each slab.
void prepare_mixer_slabs(l0::Context& ctx, mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc,
                         Q4DevicePart& part, size_t bytes, mqb::prefill::Int8State* i8 = nullptr);
// `bytes` (hc_slab_plan's, or 0: none) of the part's hyper-connection slabs, made now from the int8 blocks by the
// walk's own slab kernels (residual_hyper_slab_i8, residual_hyper_up_slab_i8): the same words a chunk would unpack. In the int8 pass the up
// linears' int8 weights beside them, whatever `bytes` is.
void prepare_hc_slabs(l0::Context& ctx, mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, const model::Qwen4ExpDesc& d,
                      Q4DevicePart& part, size_t bytes);
// The int8 walk's state for device `part`'s layers at the scratch's rows, with every one of its four int4 dense linears'
// column scales computed now (linear_prompt_int8_colmax, one wait each: outside any chunk).
std::unique_ptr<mqb::prefill::Int8State> prepare_pf_int8(l0::Context& ctx, mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc,
                                                    const Q4DevicePart& part, const model::Qwen4ExpDesc& card,
                                                    uint32_t rows);
static_assert(mqb::blocks::gpu_state::buffers_problem<l0::Mem, Qwen4ExpPrefillScratch, PrefillSizes>().empty(),
              mqb::blocks::gpu_state::buffers_problem<l0::Mem, Qwen4ExpPrefillScratch, PrefillSizes>());

// A chunk's (a run's) PLE q rows the host reads from the drive (--n-gram-location ssd): host rows [C][16][160], and the
// event its gather waits for on the device, signalled once they are there (null: they are there already).
struct Q4PleRows {
  const void* rows = nullptr;
  ze_event_handle_t ready = nullptr;
  Q4PleRows() = default;
  Q4PleRows(const void* r, ze_event_handle_t e = nullptr) : rows(r), ready(e) {}
};

// One request's rows of a chunk: C rows at its position pos, rows [row0, row0 + C) of the chunk. A request whose rows
// hold a snapshot point has a run up to it and one behind it.
struct Q4PfRun {
  uint32_t row0 = 0, pos = 0, C = 0;
  Qwen4ExpBuffers* b = nullptr;              // the request's buffers on this card: its KV pages, GDN state and rings
  const mqb::blocks::Control* ctl = nullptr; // host memory: pos and n_active the run's
  const uint32_t* ids = nullptr;
  Q4PleRows ple = {};                        // --n-gram-location ssd: its staged PLE q rows
  // The MTP head's pass over the rows, on the head's card: the head's K/V for every position the model has, one behind
  // it (pos - 1 .. pos + C - 2), under its own Control. Of every run or of none
  Qwen4ExpMtpBuffers* head = nullptr;
  const mqb::blocks::Control* head_ctl = nullptr;
  // The drafter's taps of the rows from tap0 on, bf16 [row][tap][hidden]; null: none
  void* taps = nullptr;
  uint32_t tap0 = 0;
  // Its pictures and rotary positions, where the shape set's binaries read them (kernels::shapes_of's mrope);
  // else no positions
  model::qwen_vision::ChunkRows media{};
  // It ends its prompt: its last row as the head reads it goes to this place of Q4PromptCard::kept (q4_last_row_bytes
  // each) - the residual row, what is not folded into it yet and its inject weights -, so that later chunks have the
  // scratch while the head waits
  static constexpr uint32_t kGoesOn = UINT32_MAX;
  uint32_t last_at = kGoesOn;
};
size_t q4_last_row_bytes(const model::Qwen4ExpDesc& d);
// B70_MOE_COUNTS=<file>: the MoE blocks' expert row counts this call's walks recorded (card 0's, one card's), appended
// to <file>; call once the call's lists have drained. Nothing without the variable.
void moe_counts_flush();


// What a card records every chunk of a call with. Several cards: the shapes are the card's (model::q4_tp_card: its
// halves of the GDN and QSA heads, of every expert, its K half of out_proj / o_proj), the hyper-connections, the router
// and route, the indexer and selection and the PLE run on both cards on the same bits, or split by rows between them.
struct Q4PromptCard {
  mqb::prefill::Context* cx = nullptr;
  mqb::prefill::KernelCache* kc = nullptr;
  Qwen4ExpPrefillScratch* s = nullptr;
  const Q4LoadedModel* m = nullptr;
  const model::Qwen4ExpDesc* desc = nullptr;   // the card's shapes
  uint32_t cards = 1, rank = 0;
  bool overlap = false;    // the crossings run on the cards' copy engines, beside the next unit's compute
  // The call's rows R (every [rows] pitch and the M builds): the scratch's, or fewer. A short prompt then writes only the
  // bytes a narrower scratch has, and the experts lent past them stay (mqb/experts/lend.h)
  uint32_t rows = 0;
  void* kept = nullptr;    // the places of the prompts' last rows (Q4PfRun::last_at)
  // The layers a drafter taps, and the call's staging of them on this card; null: none. The first card takes them: under
  // the row split every card taps its own rows and sends them
  const std::vector<uint32_t>* tap_layers = nullptr;
  void* tap_rows = nullptr;
  // The copy has an MTP head, on the last card. There: bf16 [rows + 1][hc x hidden], row 0 the row before the chunk
  // (mtp_prefill_R_bytes); and among several cards, whose scratch is at the card's widths, the pass's own rows for
  // q||gate||k||v's k||v columns (fp32, also fh) and the attention prep's q16
  bool head = false;
  l0::Mem *head_R = nullptr, *head_part = nullptr, *head_q16 = nullptr;
  // An int3 layer's rotation kernels between the cards: the card's first-failure record, a wait's rounds of loads (0: its
  // form's, tp::spin_rounds)
  uint32_t* state = nullptr;
  uint32_t spin_limit = 0;
};

// A chunk in flight's own buffers on a card. One card: the scratch's residual rows, inject weights and x, no others.
// Several cards end every row-parallel unit in a crossing (model/qwen4/exchange.h). A unit is out_proj / o_proj, the GEMM
// over the card's K half, or a MoE block, whose partial is rounded once to bf16. The partial goes into slice `rank` of
// slot u & 1, crosses into the same slice of the other card's, and the next combine folds both slices with one rounding,
// card 0's first, so both cards hold the same H. Two slots: the peer's copy of unit u lands only after its own unit u,
// which waited for this card's copy of unit u - 1, which follows this card's fold of unit u - 2, the slot's last read.
struct Q4Lane {
  float* fold[2] = {nullptr, nullptr};   // fp32 [2][rows][hidden] a slot (a MoE block's bf16 in its first half)
  uint16_t* yf = nullptr;                // bf16 [tmax x 32][hidden]: the down GEMM's rows
  void *H = nullptr, *inj = nullptr;     // bf16 [rows][hc x hidden], fp32 [rows][hc]
  // bf16 [rows][hidden] and the operands made of it (pf_x_rows): every chunk's own, so a chunk's x outlives the next
  // chunk's gated residual
  void* x = nullptr;
  // One layer's selection rows [rows][kListRow], which every QSA layer uses in turn: the peer copies into them only after
  // its wait for this card's crossing of a unit between, which follows this card's attention. Null: the scratch's, a
  // layer each. `packed`: the rows this card sends as their blocks alone (sparse_attention_select_pack)
  void *lists = nullptr, *packed = nullptr;
  void* routes = nullptr;     // u32 [rows][kRouteWords]: where the peer's route rows land under the row split
  void* ple_ring = nullptr;   // bf16 [prompts][16][hc x hidden]: where a prompt's PLE convolution ring lands
  // u32 [routed rows][64]: the block across the cut of an int3 layer's SwiGLU rotation. A chunk whose MoE block runs whole
  // uses it as a mailbox, empty from its first unit on: each card's kernel puts into the peer's and takes its own
  uint32_t *rot_box = nullptr, *peer_rot_box = nullptr;
};

// One chunk: its runs back to back, one request's or several requests' side by side. The embedding, the
// hyper-connections, every linear, the router and the MoE run once over the chunk's rows; what reads or writes a
// request's own state runs a run at a time, in order: the PLE prologue, the GDN chain, the attention prep, the indexer,
// the attention, the head's pass. Runs that are one request's consecutive pieces go through an attention layer as one.
// A run leaves the KV rows [pos, pos + C), the compressed keys and tail rings, the GDN state and conv rings and the PLE
// rings; its bits are those of the same rows in a chunk of their own where both are in the same GEMM classes (above or at
// most mqb::prefill::kPfSmallMaxRows rows).
struct Q4PromptChunk {
  const Q4PromptCard* card = nullptr;
  const Q4Lane* lane = nullptr;
  std::span<const Q4PfRun> runs{};
  const mqb::blocks::Control* ctl = nullptr;   // the first run's with every row active
  // Several cards. `rctl`: ctl for the rows this card scores and selects, where the indexer is split by rows
  // (tp_split_rows): their selection rows cross into the same rows of the peer's. `split`: the gated residuals are split
  // by rows too: each card folds, norms and up-mixes its rows only (tp_cut), routes them, and the cards exchange those
  // rows' x and route rows before each block; the PLE block runs over a card's rows and the kTpPleHalo before them, under
  // `pctl` (two a run, written by the walk)
  const mqb::blocks::Control* rctl = nullptr;
  mqb::blocks::Control* pctl = nullptr;
  bool split = false;
  bool turned_apart = false;   // the int3 layers' experts run in two units: the rotation's words cross on the copy engine, not through the mailbox
  const mqb::experts::View* ring = nullptr;    // the host-memory experts read ahead, or null (read in place)
  // Called once run h's part of layer l is recorded (`ple`: its n-gram state; l the layers' count: the head's pass): the
  // state the run leaves there lies in its buffers until the next run's same part. `owner`: this card computed the run's
  // last row (of the n-gram state's convolution ring the owner's rows are the run's)
  std::function<void(uint32_t h, uint32_t l, bool ple, bool owner)> after{};
};

// One card's walk over one chunk. One card: whole(), the chunk in one go. Several: the units chunk_units() names, in their
// order, whatever launches of other chunks stand between them.
//
// Each unit begins with the wait for the rows the chunk's unit before sent and ends in its own crossing, on the card's
// copy-engine list (Q4PromptCard::overlap). Block u's half of the sums crosses behind it and the next residual folds both.
// With Q4PromptChunk::split a card folds, norms and up-mixes its own rows only and sends their x (tp_hc); the block
// waits for the peer's. A QSA mixer whose indexer is split by rows sends its selection rows and attends behind the
// peer's; an int3 layer's MoE sends its half of the rotation block that lies across the cut and rotates behind the
// peer's (ChunkUnit::Part::First and Rest), or has its kernels exchange the words (whole). The same arithmetic either way, so the same bits.
class Q4ChunkWalk {
 public:
  explicit Q4ChunkWalk(const Q4PromptChunk& chunk);
  ~Q4ChunkWalk();
  Q4ChunkWalk(Q4ChunkWalk&&) noexcept;
  Q4ChunkWalk& operator=(Q4ChunkWalk&&) noexcept;
  void whole();
  // `at`: this card at the chunk's crossings.
  void unit(const ChunkUnit& now, mqb::fiber::UbersMeerFiber::Exchange::At& at);
  // Several cards: the chunk's last commands, behind every chunk's units.
  void tail(mqb::fiber::UbersMeerFiber::Exchange::At& at);
 private:
  struct Walk;
  std::unique_ptr<Walk> w_;
};
// The kernel that turns an int3 layer's rows in two parts is built.
bool rotation_parts(const Q4LoadedModel& m);
// Where a buffer of a chunk's crossings (model/qwen4/exchange.h) lies on the card the three are of.
void* q4_cross_base(const Q4PromptCard& card, const Q4Lane& lane, uint32_t buffer);
// The prompt pass's list on a card, by measurement (two cards, l0-int8, 32k): with a group's launches side by side
// Qwen4-35B-A3B's pass gains 0.2 % (0.7 % at 4k), Flash-Next's loses 0.4 %.
mqb::prefill::Context::Groups pf_groups(const model::Qwen4ExpDesc& d);

// The tail behind a prompt's last chunk: decode's final mixer over the last row a walk kept (Q4PfRun::last_at) at `kept` (its
// H, the pending partials and inject weights), lm_head and the two argmax stages, decode's binaries, so the first id is
// chosen as every later one; on one card or on card `rank` of several, which leaves its share's best id and value. The
// caller sets the device's Control (pos: the row's, n_active 1). `R_last` (the MTP head's card): the head's pass
// materialised the rows, so the mixer reads that row of R with nothing pending (combine _X). `i8_sums`: the kept row
// holds the two halves added, folded by combine _Y.
void q4_prompt_head(mqb::prefill::Context& cx, mqb::prefill::KernelCache& kc, const Q4LoadedModel& m,
                    const Q4DevicePart& part, Qwen4ExpBuffers& b, const void* kept, const void* R_last,
                    const model::Qwen4ExpDesc& card, uint32_t cards, uint32_t rank, bool i8_sums);

}  // namespace model::qwen4
