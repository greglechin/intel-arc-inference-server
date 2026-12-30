#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "common/enum_reflect.h"
#include "model/qwen4/qwen4exp.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/serve/memory_plan.h"
#include "mqb/fiber/ubers_meer_fiber.h"
#include "mqb/fiber/ubers_meer_sums.h"
#include "mqb/blocks/experts.h"
#include "mqb/blocks/gpu_state.h"
#include "mqb/experts/pool_loans.h"
#include "mqb/experts/tier.h"

// The device memory of Qwen4-35B-A3B and Qwen3.8-Flash-Next as device-free arithmetic: the weights (the loader's one
// formula, model/qwen4/layout.h), the persistent state, the decode and the prompt pass's scratch, the MTP head's buffers,
// the K/V pool, the crossings of two cards and the routed experts' budget. model/qwen4/plan.cc makes a start's plan of
// them. Host only (tests/model/qwen4/qwen4exp_plan_test.cc).
//
// **Routed experts that do not all fit** (a long context, or int4 experts: 64.17 GB at g64 against ~62 GB usable on two
// B70s) go to pinned host memory, the expert-offload tier; `require_fits` refuses a plan by bytes, naming the parts.
namespace mqb::fiber::tp {
struct Layout;   // mqb/fiber/tp_protocol.h
}  // namespace mqb::fiber::tp

namespace model::qwen4 {
namespace gs = mqb::blocks::gpu_state;

// snapshot runs' tensors (the snapshot section below): each is claimed by exactly one sizes member's
// gpu_state::Snapshot annotation, which is how the engines find a run's allocation.
enum class SnapTensor : uint32_t {
  Kv [[=common::Name("kv")]],
  IdxKeys [[=common::Name("idx_keys")]],
  IdxTail [[=common::Name("idx_tail")]],
  GdnState [[=common::Name("gdn_state")]],
  ConvRing [[=common::Name("conv_ring")]],
  PleIds [[=common::Name("ple_ids")]],
  PleRing [[=common::Name("ple_ring")]],
  MtpKv [[=common::Name("mtp_kv")]],
  MtpIdxKeys [[=common::Name("mtp_idx_keys")]],
  MtpIdxTail [[=common::Name("mtp_idx_tail")]],
  MtpHidden [[=common::Name("mtp_hidden")]],
  KvScale [[=common::Name("kv_scale")]],
  MtpKvScale [[=common::Name("mtp_kv_scale")]]
};
using Snap = gs::Snapshot<SnapTensor>;

// One device's persistent state at max_len (zeroed by reset):
//   kv          bf16 [its QSA layers][max_len][2 kv heads][256], K and V    2048 B a position a layer
//               (d.kv8: the rotated int8 codes [its QSA layers][K | V][max_len][2][256], 1024 B)
//   kv_scale    d.kv8 only: fp16 [its QSA layers][K | V][max_len][2 kv heads], the codes' scales  8 B a position a
//               layer (attention/cache_int8.h; one 64-byte line with a bf16 cache)
//   idx_keys    packed int4 [its QSA layers][max_len / 4][72 B]            the compressed indexer keys, 18 B a
//                                                                          position a layer
//   idx_tail    bf16 [its QSA layers][8][128]                              the raw keys of the open block, slot
//                                                                          p % 8 (8, not 4)
//   gdn_state   fp32 [its GDN layers][48][128][128]                        3,145,728 B a layer
//   conv_ring   bf16 [its GDN layers][16][10240]                           Qwen3.8's ring (delta_step reads it)
//   ple         u32 [16] id ring + bf16 [16][10240] conv ring              with the PLE layer: slot
//                                                                          p % 16 (the history is 2 ids and 9
//                                                                          rows; 16-slot rings are embedding/ngram_step.cl's
//                                                                          addressing, planned [2] + [9])
// An empty group (no QSA / no GDN layer, no PLE layer) still allocates one 64-byte line.
inline constexpr uint32_t kConvRing = 32;   // = PersistentDims::kConvRing (Qwen3.8's delta_step ring)
inline constexpr uint32_t kIdxTail = 8;     // the open block's raw keys (kernels::sparse_attention::kTailSlots)
inline constexpr uint32_t kPleRing = 16;    // the PLE id and conv rings (kernels::embedding::kPleRing)
// the members' annotations are the plan's groups, reset's zeroing and the snapshot's allocations
// (mqb/blocks/gpu_state.h); Qwen4ExpBuffers holds one allocation of each name.
struct PersistentSizes {
  [[=gs::state, =gs::zero_on_reset,
    =gs::NotSnapshotted("load_state writes pos, n_active and gdn_pend; the prefill after a restore the pending id")]]
  size_t control = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::Kv}]] size_t kv = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::KvScale}]] size_t kv_scale = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::IdxKeys}]] size_t idx_keys = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::IdxTail}]] size_t idx_tail = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::GdnState}]] size_t gdn_state = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::ConvRing}]] size_t conv_ring = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::PleIds}, =Snap{SnapTensor::PleRing}]] size_t ple = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PersistentSizes, SnapTensor>().empty(), gs::sizes_problem<PersistentSizes, SnapTensor>());
PersistentSizes persistent_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len);
// One position's K (or V) row over the kv heads - bf16 1024 B, int8 512 B - and its scales (int8: 4 B; bf16: 0).
size_t kv_row_bytes(const model::Qwen4ExpDesc& d);
size_t kv_scale_row_bytes(const model::Qwen4ExpDesc& d);
// A compressed key's slot in the indexer cache: the packed int4 key alone (nibbles, then two fp32 scales: 72 B).
size_t idx_key_slot_bytes(const model::Qwen4ExpDesc& d);
size_t gdn_state_bytes_per_layer(const model::Qwen4ExpDesc& d);   // 3,145,728
size_t conv_ring_bytes_per_layer(const model::Qwen4ExpDesc& d);   // 327,680
size_t ple_state_bytes(const model::Qwen4ExpDesc& d);             // 16 x 4 + 16 x 10240 x 2
// The PLE state's layout inside its allocation: the id ring at 0, the conv ring at ple_conv_off (64-aligned).
inline constexpr size_t kPleConvOff = 64;

// --- the decode list ----------------------------------------------------------------------------
inline constexpr uint32_t kM = 1;   // decode builds M = 1 (verify adds M = 2..4)
// The QSA selection row (kernels::qwen4exp: kListMax / kListRow / kCountWord; a row's blocks alone, kListPacked: the
// tp prompt pass's crossing of it), the route row, the slices.
inline constexpr uint32_t kListMax = 2052, kListRow = 2064, kCountWord = 2052, kListPacked = 512;
inline constexpr uint32_t kRouteWords = 32, kAttnTgt = 32, kAttnPart = 258, kPleConsts = 35;
// One device's decode scratch, sized for kM rows and the whole descriptor (every device holds the whole set:
// the lists are per device and scratch is per list; the per-layer rows - routes, selections, diagnostics - are
// indexed by absolute layer / QSA index):
//   H, xn        bf16 [M][10240]        the 4-stream residual (materialised by the combines), the HC norm's output
//   x            bf16 [M][2560]         a block's input (up_mix's), the embedding row (embedding_step's)
//   partials     fp32 [max S x N][M]    the dense GEMVs' output (q||gate||k||v S2 x 13312 at most), the mixers'
//                                       split-K slices the next combine folds
//   down_f32     fp32 [M][336]          the HC down||inject GEMV (and the final mixer's 320)
//   inj          fp32 [M][4]            the pending inject weights (up_mix writes, the next combine reads)
//   ab, gdn_o    fp32 [M][128], fp32 [M][48][128]    a||b, delta_step's output
//   idx_f32, idx_q   fp32 [M][640], fp32 [M][4][128] the indexer GEMV, the roped query heads
//   scores       fp32 [M][max_len / 4]  a row's block scores (the term that scales: 1 MiB at 262144), then u32
//                [M][kSelCandRow]      the deep select's candidates (sparse_attention_select_cand, 65.7 KB a row)
//   list         u32 [qsa layers][M][kListRow]  every QSA layer's selection (positions, count) - the gate S rows
//   diag         fp32 [qsa layers][M][2]        the 512th / 513th scores
//   attn_q, attn_gate  fp32 [M][24][256]  attention_step_prep's
//   attn_part    fp32 [24][kAttnTgt][M][258]  flash's slices
//   attn_out     bf16 [M][6144]         the mixer's output into out_proj / o_proj (GDN: residual_step_gated_head's)
//   logits_r     fp32 [M][528]          the router GEMV (+ the shared gate)
//   routes       u32 [layers][M][32]    every layer's route row (the routing diagnostic)
//   moe_h, y     bf16 [M][11][640] (a dense model: the MLP's h [M][I]), bf16 [M][2560]; with int3 experts moe_h
//                then holds x_rot bf16 [M][2560] (the routed slots' rotated gate||up input) at x_rot_offset
//   ple_e, ple_kv, ple_ids   bf16 [M][2560], fp32 [M][12800], u64 [M][16]   the PLE gather / projections / ids
//   ple_consts   u64 [35]               the hash constants (multipliers, sizes, offsets)
//   logits, argmax_part   fp32 [M][248320], fp32 [M][243][2]
struct ScratchSizes {
  [[=gs::scratch]] size_t H = 0;
  [[=gs::scratch]] size_t xn = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t down_f32 = 0;
  [[=gs::scratch]] size_t inj = 0;
  [[=gs::scratch]] size_t ab = 0;
  [[=gs::scratch]] size_t gdn_o = 0;
  [[=gs::scratch]] size_t idx_f32 = 0;
  [[=gs::scratch]] size_t idx_q = 0;
  [[=gs::scratch]] size_t scores = 0;
  [[=gs::scratch]] size_t list = 0;
  [[=gs::scratch]] size_t diag = 0;
  [[=gs::scratch]] size_t attn_q = 0;
  [[=gs::scratch]] size_t attn_gate = 0;
  [[=gs::scratch]] size_t attn_part = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t logits_r = 0;
  [[=gs::scratch]] size_t routes = 0;
  [[=gs::scratch]] size_t moe_h = 0;
  [[=gs::scratch]] size_t y = 0;
  [[=gs::scratch]] size_t ple_e = 0;
  [[=gs::scratch]] size_t ple_kv = 0;
  [[=gs::scratch]] size_t ple_ids = 0;
  [[=gs::constant]] size_t ple_consts = 0;   // the hash constants, written once at construction
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<ScratchSizes, SnapTensor>().empty(), gs::sizes_problem<ScratchSizes, SnapTensor>());
// x_rot's bytes into moe_h (int3 experts): after the [rows][11][moe_inter] SwiGLU rows of `card`'s width.
inline size_t x_rot_offset(const model::Qwen4ExpDesc& card, uint32_t rows) {
  return size_t(rows) * (card.top_k + 1) * card.moe_inter * 2;
}
// `rows`: kM (1) without the MTP head, kVerifyRows (4) with it - every M-strided term x rows.
ScratchSizes scratch_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kM);

// The rows a head's slot of the attention's output holds at a walk of `rows` rows. The dense attention writes whole blocks
// of kPfHeadBlock rows (kernels::attention::kPfFlashRpw). In a chunk of several prompts the rows behind a prompt's end are
// the next one's, whose own launch writes them last: it begins once this one is done, as the prompt's list is in order or
// has a barrier ahead of each command, and no launch of the attention stands in a group (Context::group). Those behind the
// chunk's last prompt stay in the head's slot, where nothing reads them, and in the last head's inside the walk's bytes.
inline constexpr uint32_t kPfHeadBlock = 8;
inline uint32_t pf_head_rows(uint32_t rows) { return rows + kPfHeadBlock; }

// --- the prefill chunk ------------------------------------------------------------------------------
// One chunk of at most kPfC positions (= kernels::kPfC, checked in model/qwen4/prompt.cc): every allocation
// Qwen4ExpPrefillScratch makes on a device, as device-free arithmetic.
// or of at most kPfCWide - the scratch's chunk rows (`rows` below: kPfC or kPfCWide) are the ask's
// (CopyAsk::chunk_rows), and every [kPfC] term below is [rows]. A 4096-row chunk reads each missed expert once a chunk, not
// twice, and its slab GEMMs run the N-fastest order (each activation block read once a slab, not once a wave).
inline constexpr uint32_t kPfC = 2048, kPfCWide = 4096;
// The widest scratch a planner may take (8192 or 16384 rows, kPfCMax): pf_wide_rows rounds an asked chunk past kPfC up to
// the scratch widths the kernels that bake M are built at (4096, 8192, 16384).
inline constexpr uint32_t kPfCMax = 16384;
inline uint32_t pf_wide_rows(uint32_t C) { return C <= kPfC ? kPfC : C <= kPfCWide ? kPfCWide : C <= 8192 ? 8192 : kPfCMax; }
// A chunk with fewer rows than the settings' experts.copy_from_rows reads its missed experts in place. Under tp only a
// pair's two chunks use the ring (they share each copy), and only as pf_ring_staged says: a chunk alone reads in place
// at every length.
// A pair uses the ring when its two chunks' rows together reach that number (a chunk alone: C1 = 0) - the copy is paid
// once for both.
inline bool pf_ring_staged(const model::Qwen4ExpDesc& d, uint32_t C0, uint32_t C1) {
  return C0 + C1 >= model::q4_settings(d).experts->copy_from_rows;
}
inline constexpr uint32_t kPfTm = 32;                          // the grouped GEMM's tile rows (experts_prompt_bf16 TM)
inline constexpr uint32_t kPfSlab = 1024;                      // a whole slab of a dense linear
inline constexpr uint32_t kPfDenseLast = 2050;                 // the last position with <= 2051 visible (dense flash)
// The dense linears' slab walk over N columns: slabs of kPfSlab and one tail of pad256(N - n0) (linear_unpack_int4 /
// linear_unpack_bf16 zero-fill its padding); the output row pitch pad256(N).
inline uint32_t pf_pad256(uint32_t n) { return (n + 255) / 256 * 256; }
inline uint32_t pf_slab_width(uint32_t N, uint32_t n0) { return N - n0 >= kPfSlab ? kPfSlab : pf_pad256(N - n0); }
inline uint32_t pf_ld(uint32_t N) { return pf_pad256(N); }
// The rows of a chunk at `pos` with at most 2051 visible positions (p <= 2050): QSA is exactly causal attention there
// so rows [0, dense) run flash and rows [dense, C) the sparse flash over their own lists.
inline uint32_t pf_dense_rows(uint32_t pos, uint32_t C) {
  return pos > kPfDenseLast ? 0u : (C < kPfDenseLast + 1 - pos ? C : kPfDenseLast + 1 - pos);
}
// A chunk whose select is the deep one (sparse_attention_select_cand + sparse_attention_select_from_cand): a short chunk whose last row sees at
// least kSelDeep blocks.
bool pf_select_deep(uint32_t pos, uint32_t C);
// The scratch bytes of the recurrent layer's block (mqb::blocks::PromptDelta) over C rows -
// its rows (xb), the ring's last ones (seed), the gates and beta, the factors A2, w and u, the state's output (o)
// The prompt pass's GDN walk (model/qwen4/prompt.cc gdn_rows) calls the block on at most the settings'
// prompt.recurrent_call_rows rows at a time, each call its rows' qkv||z, a||b and y at its position, the scratch reused.
inline constexpr uint32_t kGdnChunk = 64;   // mqb::blocks::PromptDelta::kRows
struct GdnScratchSizes {
  size_t xb = 0, seed = 0, g = 0, beta = 0, A2 = 0, w = 0, u = 0, o = 0;
  size_t total() const { return xb + seed + g + beta + A2 + w + u + o; }
};
GdnScratchSizes gdn_scratch_sizes(uint32_t C);
// The grouped GEMMs' padded tile count of a C-row chunk (experts/prompt_table.cl's header has the bound): 1200 at C = 2048.
mqb::blocks::ExpertShape expert_shape(const model::Qwen4ExpDesc& d);
uint32_t pf_tiles(const model::Qwen4ExpDesc& d, uint32_t C);
// The multi-work-group sort's work-item bound (MI = kernels::experts::pf_moe::kItemM rows an item) -
// the fused GEMMs' grid; 856 at C = 2048.
uint32_t pf_items(const model::Qwen4ExpDesc& d, uint32_t C);
// pf_items padded to a multiple of the int8 down's WGM (its item pairs; see pf_items_padded's comment there)
uint32_t pf_items_padded(const model::Qwen4ExpDesc& d, uint32_t C);
// Qwen4ExpPrefillScratch's allocations on one device (kPfC rows each; every device holds the whole set - the walk is
// per device, the per-layer rows are indexed by absolute layer / QSA index):
//   H, xn      bf16 [kPfC][10240]                the 4-stream residual (materialised by the combines), the HC norm
//   x          bf16 [kPfC][2560]                 a block's input (up_mix's), the embedding rows, the PLE's e rows;
//                                                under the fp32 operands its fp32 rows and int8 operands after (PfXRows)
//   down_f32   fp32 [kPfC][512]                  the HC down||inject GEMM (pitch pf_ld(336))
//   inj        fp32 [kPfC][4]                    the pending inject weights
//   partials   fp32 [kPfC][16384]                the slab GEMMs' output (qkv||z, q||gate||k||v, out / o, the PLE kv)
//   slab       bf16 [6144][1024]                 one slab of the widest K x 1024 (the HC down's 10240 x 512 fits)
//   idx_f32    fp32 [kPfC][768]                  the indexer GEMM (pitch pf_ld(idx_n): 768 at 4 heads, 1280 at 8)
//   idx_q      fp32 [kPfC][4][128]               the roped indexer queries
//   scores     fp32 [kPfC][first_len / 4]        every row's block scores - the term that scales (268 MB at 131072)
//   lists      u32  [qsa layers][kPfC][2064]     every QSA layer's selection rows of the LAST chunk (16.9 MB a layer)
//   diag       fp32 [qsa layers][kPfC][2]        their 512th / 513th scores
//   q16        bf16 [kPfC][24][256]              attention_prompt_prep_q16's q
//   o          fp32 [24][pf_head_rows(kPfC)][256]  the flash / sparse attention output (pf_o's layout)
//   attn_out   bf16 [kPfC][6144]                 the gated mixer output (GDN's gated head, QSA's attention_prompt_gate)
//   ab         fp32 [kPfC][128]                  a||b
//   gdn        the recurrent block's scratch (gdn_scratch_sizes)
//   logits     fp32 [kPfC][528]                  the router GEMV
//   routes     u32  [layers][kPfC][32]           every layer's route rows of the LAST chunk
//   hdr, tiles, row_tok, pair_row                the sort's header, tile table [tmax][2], row tokens [tmax x 32],
//                                                pair rows [kPfC][10]
//   xg         bf16 [tmax x 32][2560]            the gathered A, then the down GEMM's y (also the PLE gate's gated /
//                                                gn rows: 2 x [kPfC][10240] fit)
//   h          bf16 [tmax x 32][640]             the gate||up GEMM's SiLU output
//   y          bf16 [kPfC][2560]                 the MoE block's output (the next combine folds it)
//   cnt, items u32 [kPfC / 64][512], [items][4]  experts_prompt_sort's block counts and work items
//   ple_ids    u64  [kPfC][16]                   the PLE row ids of the chunk's rows
// Qwen4ExpPrefillScratch holds one allocation of each name; every one is written for a chunk before it is read.
struct PrefillSizes {
  [[=gs::scratch]] size_t H = 0;
  [[=gs::scratch]] size_t xn = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t down_f32 = 0;
  [[=gs::scratch]] size_t inj = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t slab = 0;
  [[=gs::scratch]] size_t idx_f32 = 0;
  [[=gs::scratch]] size_t idx_q = 0;
  [[=gs::scratch]] size_t scores = 0;
  [[=gs::scratch]] size_t lists = 0;
  [[=gs::scratch]] size_t diag = 0;
  [[=gs::scratch]] size_t q16 = 0;
  [[=gs::scratch]] size_t o = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t ab = 0;
  [[=gs::scratch]] size_t gdn = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t routes = 0;
  [[=gs::scratch]] size_t hdr = 0;
  [[=gs::scratch]] size_t tiles = 0;
  [[=gs::scratch]] size_t row_tok = 0;
  [[=gs::scratch]] size_t pair_row = 0;
  [[=gs::scratch]] size_t xg = 0;
  [[=gs::scratch]] size_t h = 0;
  [[=gs::scratch]] size_t y = 0;
  [[=gs::scratch]] size_t ple_ids = 0;
  [[=gs::scratch]] size_t cnt = 0;
  [[=gs::scratch]] size_t items = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PrefillSizes, SnapTensor>().empty(), gs::sizes_problem<PrefillSizes, SnapTensor>());
PrefillSizes prefill_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kPfC);
// The int8 prompt pass's operands from the producers' fp32 values (mqb/prefill/fp32_operands.h): `op` on for this
// model - an l0-int8 MoE model; q4_int3 also with int3 layers. By default every operand is on (served f32 judge, rejected
// ids against the bf16 rows': Qwen4-35B-A3B one card 29 / 35, Flash-Next int4 tp 9 / 9, int3 tp 8 / 9), but
// Qwen4-35B-A3B's head, gate and expert_h under tp (`tp`: 38 / 35, rows 42.2 and 31.0 bf16 ulp below the f32 top; its
// mixer_x and expert_x alone 32 / 32).
bool pf_fp32(const model::Qwen4ExpDesc& d, uint32_t op, bool tp = false);
// A chunk's x rows (the scratch's x, a later chunk's own) at `rows` rows: x bf16 [rows][hidden], then under
// the fin's fp32 operands, byte offsets from x: its fp32 rows xf [rows][hidden]; the int8 operand q [rows][max(Kq,
// hidden)] with its scales s [rows][hidden / 64] fp32 - the mixer's (rotated, Kq = the hidden in whole 1024 blocks,
// one scale a row: linear_prompt_int8_quant _F32) or the experts' (a scale a 64-column group: the fin's FIN_Q64), one after the
// other; an int3 layer's rotated rows qr [rows][hidden] and their scales sr [rows][hidden / 64] (experts_rotate_int3_x_quant). Under
// tp's row split each card writes its rows of q, s, qr and sr and sends them with x's (they cross; xf does not: the
// peer's rows of it hold a GDN layer's a||b rows, tp_ab_at).
struct PfXRows {
  size_t xf = 0, q = 0, s = 0, qr = 0, sr = 0, bytes = 0;
};
PfXRows pf_x_rows(const model::Qwen4ExpDesc& d, uint32_t rows);
inline size_t pf_route_at(uint32_t layer, uint32_t rows = kPfC) { return size_t(layer) * rows * kRouteWords * 4; }
inline size_t pf_list_at(uint32_t qsa_index, uint32_t rows = kPfC) { return size_t(qsa_index) * rows * kListRow * 4; }
inline size_t pf_diag_at(uint32_t qsa_index, uint32_t rows = kPfC) { return size_t(qsa_index) * rows * 2 * 4; }
// Only a walk with its own MoE scratch can defer the combine to the next layer.
inline bool pf_fold_moe(const model::Qwen4ExpDesc& d, uint32_t l, uint32_t end) {
  return !d.dense() && l + 1 < end && l + 1 != d.ple_layer;
}
// `--prefill-backend l0-int8` (desc.pf_int8): the four int4 dense linears (GDN qkv||z and out_proj,
// QSA q||gate||k||v and o_proj) on the rotated int8 walk. pf_int8_max_k: the widest rotated K among them (a tp card's
// at the card's shapes) - prefill::Int8State's max_k. pf_int8_bytes: what a prefilling device holds for it at `rows` chunk
// rows - Int8State's int8 rows, row scales and rotated weight slab, the signs at each rotated K and every layer's
// per-column scales (ws and its inverse, fp32; all of the descriptor's layers), and the residuals' up linears in int8
// (hc_up_i8_bytes); 0 without desc.pf_int8. The walk's launches a linear: one quantiser, then a requant + linear_prompt_int8 a 1024-column slab.
// The groups of products it multiplies in int8 (FamilyInfo::int8_products): the four mixer linears, the residuals' up
// linear, the routed experts.
inline constexpr std::string_view kInt8Mixers = "mixers", kInt8Residuals = "residuals", kInt8Experts = "experts";
uint32_t pf_int8_max_k(const model::Qwen4ExpDesc& d);
size_t pf_int8_bytes(const model::Qwen4ExpDesc& d, uint32_t rows);
// A device's prefill scratch + the int8 walk's (pf_int8_bytes): what `prefill` plans into DevicePlan::prefill_scratch.
size_t prefill_state(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kPfC);

// --- the MTP head, the verify and draft lists ------------------------------------------------------
// With the head loaded:
//   - every device's decode scratch holds kVerifyRows rows (the verify lists run at M = k + 1 <= 4): the M-strided
//     terms of scratch_sizes x 4, the per-layer rows (routes, selections, diagnostics) strided by 4 rows;
//   - every device holds gdn_pend (Qwen3.8's deferred GDN commit; three state slots a layer, 340 MB at 36
//     GDN layers, before it): the verify's rows' recurrence inputs, LAYER-major ([its GDN layers][2 parities][one
//     layer's pending rows], gdn_pend_layer_bytes) - delta_step_defer_M<M>_G1 bakes ONE layer's rows as PEND_PAR, so no
//     layer count is baked. A verify writes no per-row state; commit(j) leaves rows 0..j for the next launch to replay
//     into the state (Control::gdn_pend), and the engine replays them first (its flush list) wherever the state is
//     read: a snapshot, a prefill;
//   - the PLE layer's device holds the verify's PLE rows (gated, gn bf16 [4][10240]: embedding_ngram_step_block is M = 1 only, so
//     a verify at M > 1 runs embedding_ngram_prompt's gate / conv / ring at C = 4 - cut of the same chain);
//   - the last device holds the head's buffers (MtpSizes): its Control (the head runs one position behind the main
//     model: draft step i at pos - 1 + i), its KV [K | V][max_len][512] bf16, compressed keys, 8-slot tail ring, its
//     selection row (draft step 0's, which later steps reuse), the R rows hh [1 + 4][10240] bf16 (row 0
//     R_{pos-1}, rows 1 .. M the last verify's pre-mixer H), the fusion's rows (xe [4][2560], xh [4][10240] bf16; fe
//     [4][2560], fh [16][2560] fp32) and the draft logits rows [3][vocab] fp32.
// The plan carries all of it.
inline constexpr uint32_t kMaxDraft = 3;                  // drafts an iteration: verify at M <= 4
inline constexpr uint32_t kVerifyRows = kMaxDraft + 1;    // the verify lists' rows (the drafter's scratch rows)
// The 16-row verify list (prompt lookup's long runs, one card): with the head loaded the decode scratch, the
// head's R and fusion rows and the PLE rows hold kWideRows rows.
inline constexpr uint32_t kWideRows = 16;
// The DFlash drafter's verify rows: up to kDfRows - 1 = 7 drafts a round - the 4-row lists, then the 8-row lists at
// M = 5..8 (the 16-row list's form: their ring writes in the commit list). With the drafter the decode scratch, the PLE
// rows and the indexer rows hold kDfRows rows.
inline constexpr uint32_t kDfRows = 8;
// A step over more than 4 requests is one kTpRows-row list a card: request r's kVerifyRows rows at r x 4, the requests
// that do not step idle in it.
inline constexpr uint32_t kTpRows = 32;   // kernels::kTpRows
// ... and over more than 8 (two cards) one of kTpRows64 rows, its rows as the 32-row list's.
inline constexpr uint32_t kTpRows64 = 64;   // kernels::kTpRows64
// The positions a list over several requests is recorded to reach: kRowsReach, doubled up to the
// context until it covers `end`.
inline constexpr uint32_t kRowsReach = 16384;
inline uint32_t rows_reach(uint32_t least, uint32_t end, uint32_t max_len) {
  while (least < end) least *= 2;
  return std::min(least, max_len);
}
// The head's pre_fc_norm_hidden is one RMS over the 4 x 2560 values, and its draft steps past the first attend by the
// first one's selection.

// Qwen4ExpMtpBuffers holds one allocation of each name.
struct MtpSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("draft() writes pos, n_active and the token before each chain")]]
  size_t hctl = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpKv}]] size_t kv = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpKvScale}]] size_t kv_scale = 0;   // d.kv8: its scales
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpIdxKeys}]] size_t idx_keys = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpIdxTail}]] size_t idx_tail = 0;
  [[=gs::scratch]] size_t list = 0;
  [[=gs::scratch]] size_t diag = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::MtpHidden}]] size_t hh = 0;   // the snapshot holds row 0
  [[=gs::scratch]] size_t xe = 0;
  [[=gs::scratch]] size_t xh = 0;
  [[=gs::scratch]] size_t fe = 0;
  [[=gs::scratch]] size_t fh = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t routes = 0;
  size_t persistent() const { return gs::per_sequence_bytes(*this); }   // zeroed by reset
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<MtpSizes, SnapTensor>().empty(), gs::sizes_problem<MtpSizes, SnapTensor>());
// `rows`: the verify rows the head's R and fusion rows hold (kWideRows with the 16-row list).
MtpSizes mtp_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kVerifyRows);
// one GDN layer's pending rows at d's heads, delta/step.cl's DEFERRED PR = 64 rows: kf bf16 [64][k heads][128],
// v bf16 [64][v heads][128], {decay, beta} fp32 [64][v heads] - 1,073,152 B at 16 / 48 heads, 536,576 at the tp card's
// 8 / 24 (kernels::delta::gdn_pend_layer_bytes; model/qwen4/record.cc holds them equal).
size_t gdn_pend_layer_bytes(const model::Qwen4ExpDesc& d);
// gdn_pend on a device: its GDN layers x 2 parities x gdn_pend_layer_bytes (a 64-byte line when it has none).
size_t gdn_pend_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p);
// The verify's PLE rows with the PLE layer: gated, gn bf16 [rows][10240] each (0 without it).
size_t ple_verify_bytes(const model::Qwen4ExpDesc& d, uint32_t rows = kVerifyRows);
// With the MTP head, a device's verify state (Qwen4ExpBuffers' gdn_pend, ple_gated, ple_gn): the pending GDN
// rows and the PLE rows, read only after the verify that wrote them (save_state refuses a pending verify).
struct VerifySizes {
  [[=gs::state, =gs::KeptOnReset("read only after a verify wrote them; Control::gdn_pend is 0 after reset"),
    =gs::NotSnapshotted("save_state replays them into gdn_state first; load_state sets Control::gdn_pend to 0")]]
  size_t gdn_pend = 0;
  [[=gs::state, =gs::KeptOnReset("read only after the verify that wrote them"),
    =gs::NotSnapshotted("save_state refuses a pending verify")]]
  size_t ple_gated = 0;
  [[=gs::state, =gs::KeptOnReset("read only after the verify that wrote them"),
    =gs::NotSnapshotted("save_state refuses a pending verify")]]
  size_t ple_gn = 0;
  // The 16-row list's indexer rows, fp32 [its QSA layers][kWideRows][640]: the commit list writes the accepted rows'
  // raw keys into each layer's tail ring from them (0 without the list).
  [[=gs::state, =gs::KeptOnReset("read only after the verify that wrote them"),
    =gs::NotSnapshotted("save_state refuses a pending verify")]]
  size_t wide_idx = 0;
};
static_assert(gs::sizes_problem<VerifySizes, SnapTensor>().empty(), gs::sizes_problem<VerifySizes, SnapTensor>());
static_assert(gs::snapshot_problem<SnapTensor, PersistentSizes, ScratchSizes, MtpSizes, VerifySizes>().empty(),
              gs::snapshot_problem<SnapTensor, PersistentSizes, ScratchSizes, MtpSizes, VerifySizes>());
VerifySizes verify_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t rows = kVerifyRows);

// --- several requests on the KV page pool (`--max-num-seqs` 2 and up) ------------------------------------------
// With d.seqs > 1 the requests share ONE KV page pool a device (mqb/mnemosyne/kv_pool.h: pages of kKvPage positions, the
// same page numbers on every device of the placement - one host pool and one page table a request drive them all):
// the device's QSA layers' K / V (int8: their scales) and compressed indexer keys, and on the MTP head's device the
// head's, at pool_pages x kKvPage rows each - a page holds kKvPage / 4 = 512 blocks of keys. A request keeps every
// other part of the state its own (its Control, the open block's tails, the GDN states and conv rings, the PLE
// rings, the head's Control, tail and R rows, its verify rows), its decode scratch and lists; its lists read
// the pool through its page table (the paged binaries, kernels::pool_variants). persistent_sizes and
// mtp_sizes then size a request's own K / V and keys as one 64-byte line. One request (seqs 1) keeps a
// contiguous KV, allocation for allocation.
// The pool's pages: d.pool_pages, or one request's context, kv_pages(max_len), shared by the requests - any one may
// grow into every free page, and one that finds none finishes with "length" (b70-serve's scheduler takes the pages
// before each call). Each pool byte is an expert cache byte. The page table: u32 [seqs][kv_pages(max_len)]
// (a request's entry i is the page of its positions [i kKvPage, (i + 1) kKvPage)).
// The settings' requests_a_card requests a card, a tp pair twice as many - each engine's cap (replica: an engine a
// card, that many each).
// Where one request has the pool to itself (pages_of) its lists are the contiguous binaries over the same memory; else they
// read the K/V through its page table. Nothing but the choice of a binary hangs on it.
// The pages the pool starts with: d.pool_pages, else one request's context - with d.pool_seg a whole number of
// segments (rounded up).
uint32_t pool_pages(const model::Qwen4ExpDesc& d, uint32_t max_len);
// The most the pool grows to: pool_pages and every segment it may borrow (d.pool_borrow of d.pool_seg pages).
inline uint32_t pool_ceiling(const model::Qwen4ExpDesc& d, uint32_t max_len) {
  return pool_pages(d, max_len) + d.pool_seg * d.pool_borrow;
}
// The positions the prompt scratch's score rows hold: what a request reaches in the pages the pool starts with. Past them
// a chunk scores its rows in parts. With d.pool_long the decode lists' score rows are the pool's (`scores`), at the
// whole length and once a card, in place of a buffer in every request's and every row list's scratch.
inline uint32_t first_len(const model::Qwen4ExpDesc& d, uint32_t max_len) {
  return d.pool_long ? uint32_t(std::min<uint64_t>(max_len, uint64_t(d.pool_pages) * mqb::mnemosyne::kKvPage)) : max_len;
}
// The pool's allocations on a device (Qwen4ExpPool holds one of each name): its QSA layers' (`kv`, `kv_scale`,
// `idx_keys`), the head's (`mtp_*`, its device only) and the page table; zeroed page by page when a request gives
// pages back (its rows below its written bound), never by a reset of the whole engine.
struct PoolSizes {
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t kv = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t kv_scale = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t idx_keys = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t mtp_kv = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t mtp_kv_scale = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t mtp_idx_keys = 0;
  [[=gs::state, =gs::KeptOnReset("the host pool writes a request's entries before a step reads them"),
    =gs::NotSnapshotted("the host page pool rewrites the table")]]
  size_t page_table = 0;
  // d.pool_long: the RoPE table of the pool's positions, and the decode lists' score rows, fp32
  // [pool_long][max_len / 4], with the deep select's candidates behind them (a list's first scoring stands behind a
  // barrier, which the list before it has ended at). Without it neither is allocated.
  [[=gs::kv, =gs::KeptOnReset("a table of constants, written as its pages join the pool"),
    =gs::NotSnapshotted("constants")]]
  size_t rope = 0;
  [[=gs::scratch]] size_t scores = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PoolSizes, SnapTensor>().empty(), gs::sizes_problem<PoolSizes, SnapTensor>());
// The card's pool at pool_pages(d, max_len) (`pages`: at that many instead), its rows pool_rows'; `head` the MTP head's
// descriptor where the card holds it (its KV is one card's whole even on a tp card), null elsewhere. Every member one
// 64-byte line it does not use. Throws std::invalid_argument above kMaxSeqs requests.
PoolSizes pool_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                     const model::Qwen4ExpDesc* head = nullptr, uint32_t pages = 0);
// The pool's rows of a layer (`pages` x kKvPage; pool_rows: at pool_ceiling, the layout leaves room for every page it
// may borrow) - its K, V and scales' row count; its keys' blocks a quarter.
inline uint32_t pool_rows_at(uint32_t pages) { return pages * mqb::mnemosyne::kKvPage; }
inline uint32_t pool_rows(const model::Qwen4ExpDesc& d, uint32_t max_len) {
  return pool_rows_at(pool_ceiling(d, max_len));
}

// --- the pool's growth into the expert cache ---------------------------------------------------------------------
// The pool's tensors are reserved address ranges at its ceiling (mqb/mnemosyne/kv_elastic.h): each is slices a page fills
// pool_page_bytes of - per QSA layer of the device its K and V, with --kv-cache int8 their scales, its indexer keys;
// then the head's (`head` as pool_sizes), then with d.pool_long the RoPE table - in that order (Qwen4ExpPool's slices).
std::vector<size_t> pool_page_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                    const model::Qwen4ExpDesc* head = nullptr);
// The pool's loans, over every card's tensors: one card, or both tp cards with the head's on card 1.
mqb::experts::Segment pool_seg(const model::Qwen4ExpDesc& d, bool tp, bool mtp);
// With lists of draft trees: the key of the block each row of such a list completes, [its QSA layers][kTreeKeys] slots
// behind the last layer's in idx_keys. A kept row's goes from there to its page. Whole pages of the virtual memory, so a
// pool that grows maps them once, behind its ceiling.
inline constexpr uint32_t kTreeKeys = 64;   // the rows of the widest list
size_t tree_keys_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p);
// The scratch's per-layer row offsets at `rows` rows a layer (1 without the head, kVerifyRows with it).
inline size_t route_at_r(uint32_t layer, uint32_t rows) { return size_t(layer) * rows * kRouteWords * 4; }
inline size_t list_at_r(uint32_t qsa_index, uint32_t rows) { return size_t(qsa_index) * rows * kListRow * 4; }
inline size_t diag_at_r(uint32_t qsa_index, uint32_t rows) { return size_t(qsa_index) * rows * 2 * 4; }

// The rows of a chunk of C at `pos` the head's pass computes: it runs one position behind.
inline uint32_t mtp_prefill_rows(uint32_t pos, uint32_t C) { return pos == 0 ? C - 1 : C; }
// The prefill's R rows for the head pass on the last device: bf16 [kPfC + 1][10240] (row 0 R_{pos-1}).
inline size_t mtp_prefill_R_bytes(const model::Qwen4ExpDesc& d, uint32_t rows = kPfC) {
  return size_t(rows + 1) * d.hc_n() * 2;
}

// --- prefix-cache snapshots --------------------------------------------------------------
// The STATE at position p is everything the next token reads that is not a per-position block:
// every GDN layer's recurrent state and its conv ring's rows of p - 3 .. p - 1 (delta_step's window), the
// PLE layer's id history p - 1, p - 2 (embedding_ngram_step_gather's) and its conv rows p - 9 .. p - 1 (embedding_ngram_step_block's dilated
// taps read p - 9, p - 6, p - 3), and per QSA layer the open block's raw keys (positions 4 floor(p / 4) .. p - 1,
// at most 3: the tail ring's slots p % 8). The BLOCKS are per position: the QSA layers' K / V rows and the
// compressed keys of the complete blocks [begin / 4, floor(end / 4)). With the MTP head the state
// adds the head's open-block raw keys - the head runs one position behind (its KV at position q is the head on
// (R_q, t_{q+1}), so at main position p it holds positions [0, p - 1): its tail is 4 floor((p - 1) / 4) .. p - 2 -
// and R_{p-1}, the main model's pre-mixer 4-stream H of position p - 1 (the next draft step's and the next head
// pass's input: Qwen3.8's `hh` row, Engine::state_bytes); the blocks add the head's K / V and keys, last.
//
// The HOST layouts (every layer in layer order; the head last):
//   state  [GDN layers: fp32 state 3,145,728 B][GDN layers: conv rows p-3, p-2, p-1, 3 x 20,480 B]
//          [PLE ids p-1, p-2: u32 x 2 (EOS 248044 before 0)][PLE conv rows p-9 .. p-1: 9 x 20,480 B]
//          [QSA layers: raw keys 4 floor(p/4) .. p-1, padded to 3 rows of 256 B]
//          (mtp) [the head's raw keys 4 floor((p-1)/4) .. p-2, padded to 3 rows][R_{p-1}: 20,480 B]
//   kv     [QSA layers: K rows [begin, end) then V rows, 1024 B a row each][QSA layers: keys of blocks
//          [begin/4, floor(end/4)), 72 B each] (mtp) [the head's K, V, then its keys - last]
// 115,651,592 B of state at the real 48 layers (derived: 36 x 3,145,728 + 36 x 61,440 + 8 + 184,320 + 12 x 768;
// + 21,248 with the head) and 24,792 B a position of blocks (12 x (2048 + 18); + 2,066 with the head).
//
// A run is one contiguous range of one device allocation (`tensor`, `offset` into it), in host order:
//   Kv / IdxKeys / IdxTail / GdnState / ConvRing   the device's kv, idx_keys, idx_tail, gdn_state, conv_ring (offset
//                                                  from the allocation's start: the layer's slice + the row)
//   PleIds / PleRing   the device's `ple` allocation (the id ring at 0, the conv ring at kPleConvOff)
//   MtpKv / MtpIdxKeys / MtpIdxTail / MtpHidden   the head's (the last device): [K | V][max_len][512] bf16,
//                                                  [max_len / 4][128], [8][128], R_{p-1} [10240] bf16
//   GdnState with the MTP head: the engine replays the rows the last commit left into the state before save_state
//   reads it (flush); load_state clears them (Control::gdn_pend).
// `zero` runs are positions before 0: save_state writes the cold run's history to the host (zeros; the PLE ids as
// EOS 248044 - embedding_ngram_step_gather reads a missing predecessor as EOS), load_state copies the host's bytes back into
// those slots (the kernels never read them: every read of a position before 0 is masked by p >= q). `pad` runs are
// host-only filler (the tails' rows past the open block): zeros on save, nothing written on load.
// (SnapTensor, the runs' tensors, is declared before PersistentSizes: each sizes member names the tensors it holds.)
struct SnapRun {
  SnapTensor tensor = SnapTensor::Kv;
  size_t offset = 0, bytes = 0;   // within the device allocation
  bool zero = false;              // positions before 0: the cold history on the host
  bool pad = false;               // host-only filler: no device range
};
inline constexpr uint32_t kSnapTailRows = 3;   // the open block's raw keys (idx_compress - 1)
size_t state_snapshot_bytes(const model::Qwen4ExpDesc& d, bool mtp);
// `begin` a multiple of 4 (the prefix cache's begin is a multiple of kBlock 2048): KV rows of [begin, end) and the
// keys of the complete blocks [begin / 4, floor(end / 4)).
size_t kv_snapshot_bytes(const model::Qwen4ExpDesc& d, uint32_t begin, uint32_t end, bool mtp)
  pre(begin <= end && begin % d.idx_compress == 0);
std::vector<SnapRun> state_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t pos, bool mtp);
// --- the planner ---------------------------------------------------------------------------------------
// One device's plan in memory_line()'s components: model = weights + RoPE; kv = KV + indexer keys + tails;
// decode_state = control + GDN state + conv ring + PLE state + the decode scratch + the crossing under tp.
struct DevicePlan : mqb::serve::MemoryComponents {
  uint32_t device = 0, first = 0, end = 0;   // its layers [first, end)
  size_t weights = 0, rope = 0, state = 0, scratch = 0, link = 0;
  bool mtp = false;                          // the MTP head's weights are in `weights` (the last device)
  // apply_tier: its layers' routed experts in VRAM / all of them, and the non-resident ones'
  // bytes (in pinned host memory, not in `weights`)
  uint32_t vram_experts = 0, routed_experts = 0;
  size_t host_experts = 0;
};
// The bytes of the four int4 mixer linears' slabs made at load, layers [first, end) of a device
// (Q4DevicePart::mixer_weights): bf16, or under the int8 pass the rotated int8 columns linear_prompt_int8_requant writes.
size_t mixer_slab_bytes(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end);
std::array<size_t, model::kQ4TpCards> reserve_mixer_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                 std::vector<DevicePlan>& plan,
                                                 const std::array<size_t, model::kQ4TpCards>& capacity);
// The bytes of the hyper-connection slabs made at load, layers [first, end) of a device (Q4DevicePart::hc_slabs): each
// layer block's down slab and up hi||lo slab in bf16. Without them a chunk walked past prefill::kPfSmallMaxRows rows (or
// row-split) unpacks both from the int8 form again; at most prompt.direct_rows rows take them too. Reserved after the mixer
// slabs. The int8 pass has no up slab (hc_up_i8_bytes).
size_t hc_slab_bytes(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end);
// The int8 pass's up linears, column-scaled int8 made at load, part of pf_int8_bytes: that pass multiplies by them at every
// row count and on every card, whatever memory is left, so a row rounds alike in a chunk of any length and at every
// context, number of requests and drafter.
size_t hc_up_i8_bytes(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end);
std::array<size_t, model::kQ4TpCards> reserve_hc_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                              std::vector<DevicePlan>& plan,
                                              const std::array<size_t, model::kQ4TpCards>& capacity);
// Each device's mixer and hyper-connection slab bytes in `plan` (those with a prefill scratch): what reserve_mixer_slabs
// and reserve_hc_slabs take where the room is there. The planner takes them off the cards before the experts when it keeps
// the slabs resident.
std::array<size_t, model::kQ4TpCards> resident_slab_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                          const std::vector<DevicePlan>& plan);
// Whether every device's plan fits its capacity.
bool fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes);
// Throws std::runtime_error naming the bytes and each device's capacity when the plan does not fit.
void require_fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes);

// --- the routed experts (mqb/experts/tier.h) ----------------------------------------------------------------------
// What the plan (a card each; every expert counted in its weights) leaves the routed experts of the layers on `device_bytes`
// a card. The MTP head's experts count with the rest (resident). Under p.tp a card holds half of every expert, and the
// reads are a card's: the hyper-connections, router, indexer and PLE whole, the rest halved. A token's reads leave out
// the K/V and the indexer's keys, which grow with the context. The int3 layers are held whole first: the CPU computes
// int4 experts only.
mqb::experts::Budget expert_budget(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, const std::vector<DevicePlan>& plan,
                                   const std::array<size_t, model::kQ4TpCards>& device_bytes);
// The experts that lie in host memory; `card`: the card's descriptor, whose expert is a half under tp.
size_t host_bytes(const mqb::experts::Tier& t, const model::Qwen4ExpDesc& card);
// The plan with a tier: each device's weights (and model) less its layers' non-resident experts' blocks; each device
// adds the read ahead's two buffers, each its layers' most misses.
void apply_tier(std::vector<DevicePlan>& p, const model::Qwen4ExpDesc& d, const mqb::experts::Tier& t);

// --- tensor parallel (`--parallel tp`) -----------------------------------------------------------------
inline constexpr uint32_t kTpOutSlices = 4;   // kernels::cards::kTpOutS
// The two landings a card's lists of up to `rows` rows cross through (the other card writes them), kVerifyRows or a wide
// list's 16, 32 or 64: out_proj / o_proj's one slice and the MoE's part, each with its counters (its send's and its
// sum's alike), and the slots the narrow lists' MoE sums, fp32 [rows][11][hidden].
struct Landings {
  size_t mixers = 0, mixers_ctr = 0, experts = 0, experts_ctr = 0, slots = 0;
};
Landings landings_of(const model::Qwen4ExpDesc& one, uint32_t rows);
// out_proj / o_proj's landing layout in a list of `M` rows: the send-folded linear_rows's one slice, a chunk a work-group's
// 32 columns, at its _tp builds' TP_MROWS - 16 up to 16 rows (the plain step's and the verify lists' link too), 32, 64.
mqb::fiber::tp::Layout tp_out_layout(const model::Qwen4ExpDesc& one, uint32_t M = kWideRows);
// The MoE link's landing layout: the 11 slots' partials (experts_step_table_down's chunks), or on a dense model its down's slices
// in out_proj's layout (the send-folded linear_step_int4's chunks: the MLP's crossing keeps its own link, as the MoE's).
mqb::fiber::tp::Layout tp_moe_layout(const model::Qwen4ExpDesc& one);
// a card's prefill beyond its scratch (prefill_sizes at the card's shapes): the two fold slots, fp32
// [2][2][kPfC][hidden] (a slot's slice r is card r's partial of a row-parallel unit), and the down GEMM's fp32 rows
// [tmax x 32][hidden] (model/qwen4/prompt.h, Q4Lane). kTpPfChunks chunks in flight, each its fold slots, every chunk past the first its residual rows bf16 [kPfC][10240] and inject
// weights fp32 [kPfC][4]; and its selection rows of one QSA layer, u32 [kPfC][kListRow] (the indexer split by rows,
// below). Four, not two: the read ahead copies a layer's host experts once for all the chunks in flight, and the one
// copy engine carries those copies and every crossing; each copy serves 8192 rows. ~130 MB a chunk a card.
inline constexpr uint32_t kTpPfChunks = 4;
// The most routed rows the sort leaves for a chunk of C rows (hdr[1]'s bound: pf_tiles less the shared expert's rows).
inline uint32_t pf_routed_rows(const model::Qwen4ExpDesc& d, uint32_t C) {
  return (pf_tiles(d, C) - (C + kPfTm - 1) / kPfTm) * kPfTm;
}
// A MoE block in two parts on a tp card: what stays between them, byte offsets into the
// scratch's xg at a walk of `rows` rows, past the [rows][hc_n] fp32 rows the other chunks' gated residuals and the PLE
// block write there in between (they write h too). T = pf_tiles x 32 sorted rows: `h` the SwiGLU rows [T][moe_inter]
// (fp32 under q4_int3, else bf16); `hq` their int8 rows [T][moe_inter] then the scales [T][moe_inter / 64] (l0-int8);
// `send`, with int3 layers, the card's words of the rotation block that lies across the cut, u32 [T][64]. `end`: at most prefill_sizes'
// xg at the same rows.
struct PfRotKeep {
  size_t h = 0, hq = 0, send = 0, end = 0;
};
PfRotKeep pf_rot_keep(const model::Qwen4ExpDesc& card, uint32_t rows);
// The model has int3 layers and the two parts' rows fit the walk's xg (up to 8192 rows)
bool pf_rot_two_parts(const model::Qwen4ExpDesc& card, uint32_t rows);
// The model has experts, and what a block keeps between its two parts fits the walk's xg
bool pf_moe_two_parts(const model::Qwen4ExpDesc& card, uint32_t rows);
// A card's allocations of the prompt pass beside its scratch, one of each name, every one written for a chunk before it is
// read. Several cards: the chunks' fold slots, the down GEMM's rows, the later chunks' residual rows, inject weights,
// selection rows and x, what lands from the other card, and on the head's card its pass's own rows at one card's widths.
// The card with the MTP head: its pass's R rows (mtp_prefill_R_bytes).
struct PfDevSizes {
  [[=gs::scratch]] size_t fold = 0;
  [[=gs::scratch]] size_t yf = 0;
  [[=gs::scratch]] size_t H1 = 0;
  [[=gs::scratch]] size_t inj1 = 0;
  [[=gs::scratch]] size_t lists1 = 0;
  [[=gs::scratch]] size_t packed = 0;
  [[=gs::scratch]] size_t x1 = 0;
  [[=gs::scratch]] size_t route_rows = 0;
  [[=gs::scratch]] size_t ple_ring = 0;
  [[=gs::scratch]] size_t rot_box = 0;
  [[=gs::scratch]] size_t mtp_R = 0;
  [[=gs::scratch]] size_t mtp_part = 0;
  [[=gs::scratch]] size_t mtp_q16 = 0;
};
static_assert(gs::sizes_problem<PfDevSizes, SnapTensor>().empty(), gs::sizes_problem<PfDevSizes, SnapTensor>());
// `head`: the card that holds the MTP head.
PfDevSizes pf_dev_sizes(const model::Qwen4ExpDesc& one, uint32_t cards, uint32_t rows, bool head);
// The chunk's partial sums cross as int8 rows (mqb/fiber/ubers_meer_fiber.h): on `l0-int8` every chunk of
// Qwen4-35B-A3B. With B70_TP_I8_SUMS=1 on `l0` the chunks past 1024 rows (a shorter one's halves are fp32).
bool tp_i8_sums(const model::Qwen4ExpDesc& d, uint32_t C);
// A fold slot under it, byte offsets of [rows][hidden] rows, `rows` the walk's: card r's half bf16 (a card holds its own
// there and, in the other's place, the two halves added), and `part` as it crosses (tp_i8_sum). 6.125 of the slot's 8
// bytes a value and row.
struct TpI8Slot {
  size_t half[2], part[2];
};
// How a card's half of a unit's sum lies as int8 rows, in a walk of `rows` rows.
mqb::fiber::UbersMeerSums tp_i8_sum(const model::Qwen4ExpDesc& d, uint32_t rows);
TpI8Slot tp_i8_slot(const model::Qwen4ExpDesc& d, uint32_t rows);
// The indexer split by rows (model/qwen4/prompt.h, Q4PromptChunk::rctl): on a chunk with sparse rows and at least the
// settings' prompt.selection `min_rows` rows, card 0 scores and selects rows [0, tp_rows_cut(C)), card 1 the rest, and
// each sends its selection rows to the peer as their blocks alone (sparse_attention_select_pack / sparse_attention_select_unpack: 2 KB a row of the list's
// 8 KB; with no copy engine the whole rows) - the same kernels on fewer rows, so the lists are bitwise the replicated
// walk's. On a chunk from that setting's `from` positions on, or past kPfCWide rows.
inline bool tp_split_rows(const model::Qwen4ExpDesc& d, uint32_t pos, uint32_t C) {
  const model::Selection& s = model::q4_settings(d).prompt.selection->at(2);
  return C >= s.min_rows && pf_dense_rows(pos, C) < C && (pos >= s.from || C > kPfCWide);
}
// A set of chunks in flight whose walk takes the kernels' second binaries for "short" sets
// (kernels::variant_for): a walk of `rows` kPfC whose first chunk, C rows at position `pos`, holds fewer rows than the
// settings' prompt.short_calls or starts at its position or later - the few new ids behind a cached prompt. A wider walk
// takes each variant's own binary.
inline bool tp_short_set(const model::Qwen4ExpDesc& d, uint32_t rows, uint32_t pos, uint32_t C) {
  const model::ShortCalls& s = model::q4_settings(d).prompt.short_calls->at(2);
  return rows <= kPfC && (C < s.rows || pos >= s.from);
}
// The most rows a card selects of a chunk of at most `rows` (tp_rows_cut's either side): the packed rows' pitch a chunk
inline uint32_t tp_packed_rows(uint32_t rows) { return rows / 2 + 128; }
// Past 1024 rows the cut is the multiple of 256 nearest C / 2 (the gated residuals' row split, tp_rsplit_rows: card
// 0's up-mix GEMM pads its M to whole 256-row tiles, so its rows must fill them; card 1's padding lands past C)
// The engine's two models are built on one threshold (their settings files).
static_assert(model::kQwen4.prompt.row_split.at(2).tile_rows == 1024 &&
              model::kFlashNext.prompt.row_split.at(2).tile_rows == 1024);
// The cards that share a copy in this engine's tensor-parallel walk.
inline constexpr uint32_t kTpCards = 2;
// A chunk of C rows of model `d` as `cards` cards cut it, of any length (the indexer's rows split from prompt.selection's min_rows
// rows on, the gated residuals from the settings' min_rows: tp_rsplit_rows): the grid of the model's settings.
inline mqb::fiber::UbersMeerFiber tp_cut(const model::Qwen4ExpDesc& d, uint32_t cards, uint32_t C) {
  return {cards, mqb::fiber::UbersMeerFiber::grid(model::q4_settings(d).prompt.row_split, cards), C};
}
// Card 1's first row of it (0: the chunk is too short to cut).
inline uint32_t tp_rows_cut(const model::Qwen4ExpDesc& d, uint32_t C) {
  const mqb::fiber::UbersMeerFiber cut = tp_cut(d, kTpCards, C);
  return cut.split() ? cut.own(1).first : 0;
}
// The rows of a split chunk whose selection card `rank` made: [first, second)
inline std::pair<uint32_t, uint32_t> tp_selected_rows(const model::Qwen4ExpDesc& d, uint32_t C, uint32_t rank) {
  const mqb::fiber::UbersMeerFiber::Rows own = tp_cut(d, kTpCards, C).own(rank);
  return {own.first, own.end()};
}
// Both cards hold the whole a||b, its columns card 0's a and b then card 1's (q4_tp_layer): a card's first column
inline size_t tp_ab_col(const model::Qwen4ExpDesc& card, uint32_t rank) { return size_t(rank) * 2 * card.gdn_v_heads; }
// Where chunk x of C rows (at `rows` rows: pf_x_rows) holds card `rank`'s a||b rows of a GDN layer under l0-int8's row
// split, fp32 [C][kPfAbPitch]: the peer's rows of xf, which no fin writes. Byte offset from x
inline size_t tp_ab_at(const model::Qwen4ExpDesc& d, uint32_t rows, uint32_t C, uint32_t rank) {
  return pf_x_rows(d, rows).xf + (rank == 0 ? size_t(tp_rows_cut(d, C)) * d.hidden * 4 : 0);
}
// The PLE block under the row split (Q4PromptChunk::pctl): card 0 over its rows, card 1 over its rows and the
// kTpPleHalo before them - its first rows' conv reads the gated rows 3, 6 and 9 back, whose gather reads the ids 1 and 2
// back; the rows' H from card 0
inline constexpr uint32_t kTpPleHalo = 11;
// --- the prompt pass's chunk rows --------------------------------------------------------------------------
// The spare VRAM is the expert cache, so the 4096-row chunk's larger scratch is experts out of VRAM: 1.0-1.2 GB a card
// at 32768 on one card (390-450 of 8,200-9,900 cached experts), 1.35-1.5 GB under tp. Most of it is lent back to the
// tier between prefills (mqb/experts/lend.h: the working rows, the read ahead's
// buffers, tp's fold slots and down rows - pf_lend_bytes), so DECODE loses only the rest: the score, selection, route
// and diagnostic rows, H, the ids and the head pass's R rows - 0.38-0.52 GB a card at 32768 (145-197 experts),
// 0.40-0.57 under tp, more with the context (the score rows).
// Which width a start takes stands in the settings (prompt.cut's `width` and `wider`, model/chunk_width.h).
// The bytes of a device's prefill the tier borrows between prefills at `rows` (Units::lend, + the read ahead's two
// buffers of `ring` bytes; under tp, `tp_one` = the whole descriptor: + the pair's fold slots and down rows; past
// kPfC rows not under tp, + the prompt-only rows' tails).
size_t pf_lend_bytes(const model::Qwen4ExpDesc& c, uint32_t max_len, uint32_t rows, const model::Qwen4ExpDesc* tp_one,
                     size_t ring);
inline constexpr uint32_t kPfCLong = 8192;   // the long scratch
// A decode step projected (mqb::experts::token_ms) over the residents it sees: the budget's room and the bytes a prompt
// scratch of `rows` rows lends the experts between prompts, filled in the rank of `counts` (the routing profile; null: id
// order, every expert alike). `cpu`: the host computes a share of the experts in its memory. Only one card's step counts
// that share: a card's half expert at one row costs the CPU more than the link there.
double lent_step_ms(const model::Qwen4ExpDesc& d, mqb::experts::Budget b, uint32_t max_len, uint32_t rows,
                    const std::vector<uint32_t>* counts, bool cpu);
// The widest prompt-pass scratch (kPfC, kPfCWide, 8192, kPfCMax) whose binaries `built` reports, every narrower one's
// too (kPfC always: prepare_prefill names a missing one). A shape set is built at fewer widths than Flash-Next
// (the add_<folder>_shape_set lines of src/kernels/<folder>/CMakeLists.txt), and the planner picks no wider.
// `tp`: a tensor-parallel card's list; `ple_bf16_scale`: the n-gram table's scale form (bf16: its staged gather too).
uint32_t pf_widest_built(const model::Qwen4ExpDesc& d, bool tp, bool ple_bf16_scale,
                         std::function_ref<bool(const std::string&)> built);
// The scratch rows an asked --prefill-chunk C past kPfC plans (pf_wide_rows), refused past `widest`.
uint32_t pf_asked_rows(uint32_t C, uint32_t widest);
}  // namespace model::qwen4
