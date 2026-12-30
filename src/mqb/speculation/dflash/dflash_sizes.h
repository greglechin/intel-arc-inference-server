#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "kernels/drafter/kernels.h"
#include "mqb/blocks/gpu_state.h"
#include "kernels/drafter/dims.h"
#include "mqb/blocks/gpu_state.h"
#include "mqb/blocks/list_rows.h"
#include "mqb/speculation/kinds/dflash/bytes.h"
#include "mqb/speculation/kinds/dflash/dflash.h"
#include "mqb/serve/memory_plan.h"

// the DFlash drafter's device buffers as device-free arithmetic - the one formula DFlashBuffers
// allocates by (mqb/speculation/kinds/dflash) and the memory planner counts (mqb::serve::DrafterPlan:
// `--max-len auto` subtracts the drafter's weights, ring, taps and scratch before it sizes the KV cache). Host only
// (tests/mqb/speculation/dflash_plan_test.cc).
//
// Rows: the block's M = kernels::drafter::kM (8: anchor + up to 7 drafts) and the head's R = M - 1. `head_rows` is what
// the draft list's head GEMV produces per row: the target's lm_head rows.
//
//   dctl, out    the control block and the readback (shared): mqb/speculation/dflash/dflash_control.h
//   rope         fp32 [max_len + M][head_dim]: cos | sin halves at every position a block row can reach
//   ring_k/_v    bf16 [layers][slots][kv heads][head_dim]: a sliding layer's slots = its window (the ring), a full
//                layer's = max_len (no published drafter of the dense hybrid has one)
//   taps         bf16 [kTapRows][taps x target hidden]: the projection's input rows (the verify lists write them)
//   resid, h     fp32 [M][hidden]; x bf16 [M][hidden] (every norm's output and its GEMV copy)
//   xa           bf16 [M][max(hidden, q_n, inter)]: the conv's / attention's / SiLU's GEMV input
//   gout         fp32 [S][M][N]: the largest block linear output (int4 grid split-K, otherwise S=1)
//   co           fp32 [S][M][kproj_n] (DFlash 2): a conv's kernel projection (one live at a time)
//   q            fp32 [M][q_n], then its bf16 split [M / 8][q heads][head_dim / 16][3][8][16] (drafter_prep_qkv writes
//                both; the DPAS part reads the split: q_bytes); kb, vb fp32 [M][kv_n] (the block's own K / V - never
//                the ring's)
//   part         fp32 [q heads][ring / 64][M][head_dim + 2]: drafter_attn_part's blocks
//   kv           fp32 [layers][S][M][2 kv_n]: the projection's k || v rows
//   logits       fp32 [R][head_rows]; tpart fp32 [R][ceil(head_rows / 4096)][16][2]; cand u32 / unary fp32 [R][16]
//   hid          fp32 [S][M][selector rank] (DFlash 2; DSpark: [M][Markov rank] of ones - its walk is drafter_select V2's)
//   candidate    u32 [R][80] with the candidate head (64 or 80 used); tpart then holds up to top80 per chunk
//   rowsum       fp32 [hidden / 64][R rounded up to 8] with the candidate head past 8 head rows: the 2-bit pass's row
//                sums (kernels::linear::gemm_sm_rowsum)
namespace mqb::speculation::dflash {

// q's bytes at `rows` rows (a multiple of 8): the fp32 rows and drafter_prep_qkv's hi, mid, lo bf16 split of them.
inline size_t q_bytes(size_t rows, size_t q_n) { return rows * q_n * (4 + 3 * 2); }
// the ring a session snapshot holds (ring_snapshot_bytes: ring_k, then ring_v), each claimed by one member.
enum class DFlashSnap : uint32_t { RingK, RingV };
using DfSnap = blocks::gpu_state::Snapshot<DFlashSnap>;
// One sequence's session - DFlashSession's allocations, and the first sequence's in DFlashBuffers.
struct SessionSizes {
  [[=blocks::gpu_state::state, =blocks::gpu_state::zero_on_reset, =blocks::gpu_state::NotSnapshotted("set_draft_params writes K, T and the seed before a draft")]]
  size_t dctl = 0;
  [[=blocks::gpu_state::state, =blocks::gpu_state::zero_on_reset, =blocks::gpu_state::NotSnapshotted("each draft writes its readback")]] size_t out = 0;
  [[=blocks::gpu_state::state, =blocks::gpu_state::zero_on_reset, =DfSnap{DFlashSnap::RingK}]] size_t ring_k = 0;
  [[=blocks::gpu_state::state, =blocks::gpu_state::zero_on_reset, =DfSnap{DFlashSnap::RingV}]] size_t ring_v = 0;
  [[=blocks::gpu_state::state, =blocks::gpu_state::zero_on_reset, =blocks::gpu_state::NotSnapshotted("the verify list writes them before the projection reads")]]
  size_t taps = 0;
  size_t total() const { return blocks::gpu_state::bytes(*this); }
};
// DFlashBuffers' allocations: a session's (the base) and the draft list's (one allocation of each name).
// A session's tap rows: the 16-row lists' (a block of 16, one request's draft trees).
inline constexpr uint32_t kTapRows = blocks::ListRows::kWideM;
struct DFlashSizes : SessionSizes {
  [[=blocks::gpu_state::constant]] size_t rope = 0;   // uploaded once at construction
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t resid = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t h = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t x = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t xa = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t gout = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t co = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t q = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t kb = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t vb = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t part = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t kv = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t logits = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t tpart = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t cand = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t unary = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t hid = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t candidate = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t rowsum = 0;
  // DSpine: the last bridge's raw rows x norm_w (bf16), its packed q | s | v rows and rms (the walk's), the base logits
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t ds_raw = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t ds_packed = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t ds_rms = 0;
  [[=blocks::gpu_state::scratch, =blocks::gpu_state::zero_on_reset]] size_t ds_base = 0;
  // DSpine: the target's draft tree list's saved GDN states (kTreeSlots of the dense hybrid's 48 heads' 128 x 128
  // fp32 slices, every layer's in turn - TapVerify::tree_scratch)
  [[=blocks::gpu_state::scratch]] size_t ds_tree = 0;
  size_t total() const { return SessionSizes::total() + blocks::gpu_state::bytes(*this); }
};
// with several sequence slots only (DFlashBuffers::add_sessions): the batched draft's row table ([rows + 8 blocks] u32
// of the widest list: 32 + 8 x 4, past kSeqs slots 64 + 8 x 8, past kSeqsWide 64 + 8 x 16), the rows projection's table
// (the same up to kSeqsWide slots; past them two of 64 + 8 x 8, one a half of the projection) and
// the row lists' taps (`taps`' rows at the 32-row lists' ListRows::kWideRowsM, past kSeqsWide slots the
// 64-row list's kSeqsRowsWide). The host writes the
// tables before each batched list and the row lists write the taps before the projection reads them.
struct RowsSizes {
  [[=blocks::gpu_state::scratch]] size_t seqs = 0;
  [[=blocks::gpu_state::scratch]] size_t proj_seqs = 0;
  [[=blocks::gpu_state::scratch]] size_t rows_taps = 0;
  size_t total() const { return blocks::gpu_state::bytes(*this); }
};
static_assert(blocks::gpu_state::sizes_problem<SessionSizes, DFlashSnap>().empty(), blocks::gpu_state::sizes_problem<SessionSizes, DFlashSnap>());
static_assert(blocks::gpu_state::sizes_problem<DFlashSizes, DFlashSnap>().empty(), blocks::gpu_state::sizes_problem<DFlashSizes, DFlashSnap>());
static_assert(blocks::gpu_state::sizes_problem<RowsSizes, DFlashSnap>().empty(), blocks::gpu_state::sizes_problem<RowsSizes, DFlashSnap>());
static_assert(blocks::gpu_state::snapshot_problem<DFlashSnap, SessionSizes, DFlashSizes, RowsSizes>().empty(),
              blocks::gpu_state::snapshot_problem<DFlashSnap, SessionSizes, DFlashSizes, RowsSizes>());

// The drafter's RoPE table: [rows][head_dim] fp32, cos in the first half, sin in the second, angle = pos x
// theta^(-2j / head_dim) in double, rounded once (tools/oracle/dflash_ref.py rope(); tests/kernels/dflash_ref.h
// rope_table is the same arithmetic - dflash_plan_test holds the two bitwise).
std::vector<float> rope_table(double theta, uint32_t head_dim, uint32_t rows);
// What kernels that compute the angles read instead: theta^(-2j / head_dim), fp32 [head_dim / 2].
std::vector<float> inv_freq(double theta, uint32_t head_dim);

// Every slot count of the ring for layer l: the window, or max_len for a full-attention layer.
uint32_t ring_slots(const DFlashDesc& d, uint32_t layer, uint32_t max_len);
// `rows`: the draft scratch's rows (resid .. candidate) - the block's kM, or the batched pass's
// seqs_rows() beside several sequences; a session's terms and the RoPE table stay at the block's.
DFlashSizes sizes(const DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows, uint32_t max_len,
                  DraftFormat format = DraftFormat::Int8, bool candidate_head = false,
                  uint32_t rows = kernels::drafter::kM);
// the batched draft's widest list beside several sequences - four blocks of kM rows for the int4
// drafter with the candidate head (its binaries), one block for the other forms; `eight`: eight blocks (a tp card's
// eight requests in one pass, the card-expert MoE's drafter).
inline uint32_t seqs_rows(DraftFormat f, bool candidate_head, bool eight = false) {
  return f == DraftFormat::Int4G64 && candidate_head
             ? (eight ? kernels::drafter::kSeqsRowsWide : kernels::drafter::kSeqsRows)
             : kernels::drafter::kM;
}
// The row tables and the row lists' taps of a drafter beside several sequence slots (0 for one).
RowsSizes rows_sizes(const DFlashSizes& s, uint32_t seqs);

// The planner's term (mqb/serve/memory_plan.h DrafterPlan): the weights (dflash_weight_bytes) plus the buffers,
// split into what max_len does not move and what it adds per position (the RoPE rows; a full layer's ring rows).
serve::DrafterPlan drafter_plan(const DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows,
                         DraftFormat f, bool candidate_head = false);

// The draft list's and the projection list's launch counts, which the captures assert on themselves.
// draft: drafter_prep_embed; per layer 16 (DFlash 2: norm, kernel projection, conv prepare, q||k||v, qkv prep, attention part
// + reduce, o, conv finish, norm, kernel projection, conv prepare, gate||up, SiLU, down, conv finish) or 12 (v1: no
// kernel projections, no conv prepare, an add for each finish); the final norm, the head, top-16 x 2, (v2) the
// selector projection, the walk. The dense hybrid's drafter: 87. project: fc, hidden_norm, per layer the k||v GEMV, the store
// (one launch for every layer): 3 + layers = 8.
size_t draft_launches(const DFlashDesc& d, bool candidate_head = false);
size_t project_launches(const DFlashDesc& d);

// what a session snapshot adds with a drafter - its whole ring, ring_k then ring_v
// (sizes(...).ring_k + ring_v: 41,943,040 B for the dense hybrid's drafter, whatever max_len - every layer slides). The
// prefix store's entries grow by it.
size_t ring_snapshot_bytes(const DFlashDesc& d, uint32_t max_len);
// The drafter's name in the prefix store's keys (the drafter's key): FNV-1a 64 over the descriptor's shapes and taps,
// the weight format and `norms` (the drafter's hidden_norm and final_norm weights as loaded - two checkpoints of one
// shape differ there), and `packed` - an int4 drafter's own packed linears (an AutoRound export) against int4 quantised
// at load, two forms of one format. Never 0 (0 means "no drafter" to mqb::mnemosyne::store_root).
uint64_t drafter_key(const DFlashDesc& d, DraftFormat f, const void* norms, size_t norm_bytes,
                     bool packed = false);

struct DFlashCtl;
// The one way to set a draft's K, temperature and seed in the control block (before a replay, under the drain rule):
// K must be 1 .. 7, and a DFlash (v1) drafter drafts greedily only - its sampled q is a softmax over the whole head,
// which the 16-candidate readback cannot carry, so T != 0 is refused here (std::invalid_argument naming v1) rather
// than drafted greedily under a sampled request's acceptance (DFlash's sampled rule would read the wrong q).
void set_draft_params(DFlashCtl& c, const DFlashDesc& d, uint32_t k, float temperature, uint64_t seed);

}  // namespace mqb::speculation::dflash
