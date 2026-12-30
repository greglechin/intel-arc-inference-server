#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "model/qwen38/desc.h"
#include "mqb/blocks/gpu_state.h"
#include "mqb/blocks/list_rows.h"
#include "mqb/mnemosyne/kv_form.h"

// The byte size of every allocation of Qwen3.8 that the model and a max_len decide, as
// device-free arithmetic. There is ONE
// source for each size: the buffer constructors in buffers.cc and int8.cc allocate
// exactly what these functions return, and mqb/serve/memory_plan.h adds them up before
// anything is allocated. The planner keeps no copy of the formulas: a copy that differed
// would plan a context that does not fit.
//
// The constants the sizes are built from live here for the same reason: the buffer
// classes in buffers.h inherit them from the `*Dims` bases below, so
// `DecodeScratch::kAttnBlock` and `DecodeScratch::sizes()` are still spelled the way
// every call site has always spelled them, and this header needs no Level Zero.
namespace model::q38 {
namespace gs = mqb::blocks::gpu_state;

// the allocations a saved chat's state and K/V are read from. Each is claimed
// by exactly one sizes member's gpu_state::Snapshot annotation below.
enum class EngineSnap : uint32_t {
  KvK, KvV, GdnState, ConvRing, HeadKvK, HeadKvV, HeadHidden
};
using EngSnap = gs::Snapshot<EngineSnap>;
using mqb::mnemosyne::KvCache;
using mqb::mnemosyne::default_kv_cache;

// One FA layer's cache, either form: the K and V rows, and at int8 their scales (null at
// bf16). Pointers only - device-free.
struct KvLayer {
  void* k = nullptr;
  void* v = nullptr;
  void* ks = nullptr;   // int8: fp16 bits [max_len][kv-heads]
  void* vs = nullptr;
  bool int8() const { return ks != nullptr; }
};

// The layout of ONE K (or V) allocation of `layers` FA layers - the main cache
// (PersistentBuffers::kv_k, fa_layers) or the MTP head's (MtpBuffers::kv_k, 1):
//
//   rows    [layers][max_len][kv_heads][256]   bf16 (2 B) or int8 (1 B)
//   scales  [layers][max_len][kv_heads]        fp16, int8 only, after EVERY layer's rows
//
// At bf16 the scale region is empty. At int8 a position of one layer is
// kv_heads x (256 + 2) B: 1032 B on the dense hybrid against 2048.
struct KvLayout {
  KvCache form = KvCache::Bf16;
  uint32_t max_len = 0, kv_heads = 0, head_dim = 0, layers = 0;

  size_t row_bytes() const {   // one position of one layer's K (or V) rows
    return size_t(kv_heads) * head_dim * (form == KvCache::Int8 ? 1 : 2);
  }
  size_t scale_row_bytes() const { return form == KvCache::Int8 ? size_t(kv_heads) * 2 : 0; }
  size_t pos_bytes() const { return row_bytes() + scale_row_bytes(); }
  size_t layer_rows() const { return size_t(max_len) * row_bytes(); }
  size_t layer_scales() const { return size_t(max_len) * scale_row_bytes(); }
  size_t rows_offset(uint32_t layer) const { return size_t(layer) * layer_rows(); }
  size_t scales_offset(uint32_t layer) const {
    return size_t(layers) * layer_rows() + size_t(layer) * layer_scales();
  }
  size_t bytes() const { return size_t(layers) * (layer_rows() + layer_scales()); }
  // Layer `layer`'s pointers inside the K and V allocations at `k_base` / `v_base`.
  KvLayer layer(void* k_base, void* v_base, uint32_t layer) const;
  // a layer's pointers moved to position `base` - the rows by base rows, the scales by base scale rows - so
  // a kernel that indexes positions from the pointers it is given reads and writes [base, base + n) (a sequence
  // slot's KV range). base 0 is `l` itself.
  KvLayer at_base(KvLayer l, uint32_t base) const;
};
KvLayout kv_layout(uint32_t max_len, const model::ModelDesc& desc, uint32_t layers, KvCache kv);

// --- PersistentBuffers ---------------------------------------------------------------

// PersistentBuffers holds one allocation of each name; the annotations are its plan group, reset and snapshot.
struct PersistentSizes {
  [[=gs::state, =gs::zero_on_reset,
    =gs::NotSnapshotted("load_state writes gdn_live, gdn_pend, pos and n_active; the prefill after it the pending id")]]
  size_t control = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::GdnState}]] size_t gdn_state = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::ConvRing}]] size_t conv_ring = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::KvK}]] size_t kv_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::KvV}]] size_t kv_v = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PersistentSizes, EngineSnap>().empty(), gs::sizes_problem<PersistentSizes, EngineSnap>());

struct PersistentDims {
  static constexpr uint32_t kConvRing = 32;   // ring depth >= M + 3 (the 16-row verify)
  // kv_k / kv_v are kv_layout(max_len, desc, fa_layers, kv).bytes() each.
  static PersistentSizes sizes(uint32_t max_len, const model::ModelDesc& desc,
                               KvCache kv = default_kv_cache());
};

// --- DecodeScratch -------------------------------------------------------------------

// DecodeScratch holds one allocation of each name.
struct DecodeScratchSizes {
  [[=gs::scratch]] size_t resid = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t ab_out = 0;
  [[=gs::scratch]] size_t norm_sumsq = 0;
  [[=gs::scratch]] size_t gdn_o = 0;
  [[=gs::scratch]] size_t attn_q = 0;
  [[=gs::scratch]] size_t attn_gate = 0;
  [[=gs::scratch]] size_t attn_part = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<DecodeScratchSizes, EngineSnap>().empty(),
              gs::sizes_problem<DecodeScratchSizes, EngineSnap>());

// kWideM: the one-card wide verify list's rows, the row dimension the decode scratch and one sequence's hh rows are
// sized for; every other list (rows, TP, taps, drafts) stays at kM. kDeepM: the one-card deep verify lists' (32 and 64
// rows): what one sequence's hh rows are sized for, and the decode scratch where those lists are built (Lists::scratch_rows).
// kWideRowsM: the row lists across sequences (16 and 32 rows beside 2..8) with a proposer: the scratch of such an
// engine, its row tables, the rows' hh and tap rows.
struct DecodeScratchDims : mqb::blocks::ListRows {
  // KV positions per `attention_step` work-group. Decode attention v1
  // (attention/step.cl's attention_step / attention_step_reduce) is the
  // test-only reference attn_v2_test grades v2 against (and attn_test grades it), at
  // max_len 4096 / 131072, and this is its block size. It is the ONE home for the number on the host: `attn_part`
  // below is strided by `max_len / kAttnBlock` blocks, the list launches
  // `attention_step` with exactly that many, and it is the `_B64` half of both
  // compiled variant names (`kernels::attention::attn_decode_variant`), so a value here
  // that no compiled binary matches throws when a list is recorded instead of striding
  // `attn_part` at one size while the kernel writes it at another.
  //
  // **One home on the host, three in the tree - and the only thing binding them
  // needs a GPU.** The same 64 also lives in `src/kernels/CMakeLists.txt`
  // (`ATTN_BLOCK`, which compiles it into the kernel and into the binary's
  // name) and in `tests/kernels/attn_ref.h` (`attn_ref::kBlock`, which the
  // reference walks blocks with). Nothing checks the three against each other
  // at compile time: the guard is the missing-binary throw described above, and
  // that throw fires when a list is recorded - it needs a device, a loaded model and a
  // built kernel set, so a CPU-only build or a host-side review sees a
  // disagreement not at all. `kNormGroups` below has exactly the same shape
  // (here, CMake's `FOLD_G`/`NORM_G`, and `residual/step.cl`'s own `#define FOLD_G 20`
  // fallback).
  //
  // 64: a smaller block costs `attention_step_reduce` more than it saves in `attention_step`, and doubles `attn_part`.
  static constexpr uint32_t kAttnBlock = 64;
  // decode attention v2's work-groups per kv head, TGT in
  // src/kernels/attention/step_walk.cl and `_T32` in its variant name. v2 walks a row of L keys in
  // blocks of max(64, roundup64(ceil(L / 32))) positions, so no row has more than 32
  // partials: v2 needs [24][32][M][258] floats whatever max_len is, which is how
  // `attn_part` is sized.
  static constexpr uint32_t kAttnV2Blocks = 32;
  // **residual_step_fold_norm's two-stage grid**. Stage A
  // (`residual_step_fold`) runs this many work-groups over the hidden row and writes
  // one fp32 sum-of-squares each; stage B (`residual_step_norm`) folds exactly
  // these, in ascending index order, into the rms. It is the ONE home for the
  // number: `norm_sumsq` below is sized from it, the decode step's list
  // launches both grids from it AND puts it in both variant names
  // (`kernels::residual::prep_res_fold_variant`), so a change here that no compiled
  // binary matches throws when a list is recorded instead of reducing the wrong count.
  //
  // 20 at kHidden = 5120 is one element per lane in a 256-lane work-group:
  // 320 subgroups against the single-work-group kernel's 16, which is the axis
  // a norm launch scales on.
  static constexpr uint32_t kNormGroups = 20;

  static DecodeScratchSizes sizes(uint32_t max_len, const model::ModelDesc& desc, uint32_t rows = kWideM);
};

// --- PrefillScratch ------------------------------------------------------------------

// The eager members (what `PrefillScratch::bytes()` sums) and the four lazy ones, each
// at the size its accessor allocates on first use. Which lazy ones a session builds is
// a property of the backend and the attention path, not of this struct: see
// `prefill_lazy_bytes` in mqb/serve/memory_plan.h.
// the lazy ones (the base) and the eager ones, PrefillScratch's allocations of these names. Every one is
// scratch: no prefill kernel reads what it has not written in that chunk.
struct PrefillLazySizes {
  [[=gs::scratch]] size_t slab = 0;
  [[=gs::scratch]] size_t pf_s = 0;
  [[=gs::scratch]] size_t pf_p = 0;
  [[=gs::scratch]] size_t kv8_raw = 0;   // exact, unscaled bf16 K/V for one layer
  [[=gs::scratch]] size_t pf_split = 0;  // the split flash's span partials for one sequence's deepest short chunk
};
struct PrefillScratchSizes : PrefillLazySizes {
  [[=gs::scratch]] size_t ids = 0;
  [[=gs::scratch]] size_t resid = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t ab_out = 0;
  [[=gs::scratch]] size_t norm_sumsq = 0;
  [[=gs::scratch]] size_t gdn_o = 0;
  [[=gs::scratch]] size_t mixer_out = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  [[=gs::scratch]] size_t gdn_xb = 0;
  [[=gs::scratch]] size_t gdn_seed = 0;
  [[=gs::scratch]] size_t gdn_g = 0;
  [[=gs::scratch]] size_t gdn_beta = 0;
  [[=gs::scratch]] size_t gdn_A2 = 0;
  [[=gs::scratch]] size_t gdn_w = 0;
  [[=gs::scratch]] size_t gdn_u = 0;
  [[=gs::scratch]] size_t pf_q = 0;
  [[=gs::scratch]] size_t pf_attn = 0;
  [[=gs::scratch]] size_t pf_o = 0;
  [[=gs::scratch]] size_t pf_rowsum = 0;
  size_t eager() const { return gs::bytes(*this); }   // this struct's own members, not the lazy base's
};
static_assert(gs::sizes_problem<PrefillLazySizes, EngineSnap>().empty(),
              gs::sizes_problem<PrefillLazySizes, EngineSnap>());
static_assert(gs::sizes_problem<PrefillScratchSizes, EngineSnap>().empty(),
              gs::sizes_problem<PrefillScratchSizes, EngineSnap>());

// The dense hybrid's GDN heads: 16 / 48 on one card, 8 / 24 on a tensor-parallel one. Both run the prompt pass's bundled GDN
// forms (prefill::gdn_calls).
bool prefill_gdn_bundle(const model::ModelDesc& desc);
// The prompt pass's GDN a||b on the dense GEMM (prefill::ab_on_gemm): the dense hybrid at those heads.
bool prefill_ab_on_gemm(const model::ModelDesc& desc);
// the persistent linear_prompt_bf16 B slabs of layers [first, last) - every GDN layer's a||b, bf16
// [hidden][pf_route_slab_pitch(N)] (PrefillScratch::gemm_slab; the dense hybrid 48 x 2.5 MiB). 0 when prefill_ab_on_gemm
// is false.
size_t route_slab_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last);

struct PrefillScratchDims {
  // Every per-chunk buffer is sized by the scratch's rows, the least power of two from kRowsLeast to kRowsMost that holds
  // the copy's widest chunk (rows()). A site that bounds a chunk asks the scratch it writes (PrefillScratch::chunk_cap(),
  // Int8State::chunk_cap()).
  static constexpr uint32_t kRowsLeast = 2048, kRowsMost = 16384;
  static constexpr uint32_t kGdnChunk = 64;          // the FLA intra-chunk size
  static constexpr uint32_t kNormGroups = DecodeScratchDims::kNormGroups;
  // The prompt flash attention's one span (prefill/attn.h kFoldSpan) and the most rows a split chunk has: the split's
  // partials (pf_split) hold every span of [0, max_len) for a chunk of kSplitMaxRows rows.
  static constexpr uint32_t kFoldSpan = 2048, kSplitMaxRows = 128;
  static_assert(kRowsLeast % kGdnChunk == 0, "the scratch must hold a whole number of 64-position GDN chunks");

  static uint32_t rows(uint32_t chunk);   // the scratch's, for chunks of up to `chunk`
  static PrefillScratchSizes sizes(uint32_t max_len, const model::ModelDesc& desc, uint32_t chunk_cap);
};

// --- MtpBuffers -------------------------------------------------------------

// MtpBuffers holds one allocation of each name. The pending GDN rows and the deep
// lists' chain scratch (ChainSizes below) are allocations of their own.
struct MtpSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("draft() writes the head's pos, n_active and token")]]
  size_t hctl = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::HeadKvK}]] size_t kv_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::HeadKvV}]] size_t kv_v = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::HeadHidden}]] size_t hh = 0;   // the snapshot holds row 0
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("each draft chain writes it before reading it")]]
  size_t dh = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("each draft writes its row's entries before they are read")]]
  size_t logits = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<MtpSizes, EngineSnap>().empty(), gs::sizes_problem<MtpSizes, EngineSnap>());

struct MtpDims {
  static constexpr uint32_t kVerifyRows = 4;   // K <= 3 drafts + the pending token
  static constexpr uint32_t kMaxK = kVerifyRows - 1;
  // kernels::delta::kGdnConvXLayerBytes (kernels/kernels.h)
  static constexpr size_t kGdnConvXLayer = size_t{48} * 10240 * 2;
  // `kv`: the head's KV follows the main cache's form, one layer.
  // `seqs`: the requests; `shared`: the most rows of a list they share, 0 where every list is one request's own (hh_rows).
  static MtpSizes sizes(uint32_t max_len, const model::ModelDesc& desc, KvCache kv = default_kv_cache(),
                        uint32_t seqs = 1, uint32_t shared = 0)
    pre(seqs >= 1);   // the body asserts seqs <= SlotDims::kMaxTpSeqs (below)
  // a tensor-parallel card's: the
  // head's KV layer at the head's own (`head`: the one-card descriptor - the MTP head is whole on each card); `seqs`
  // and `shared` as sizes'.
  static MtpSizes tp_sizes(uint32_t max_len, const model::ModelDesc& card, const model::ModelDesc& head, KvCache kv,
                           uint32_t seqs = 1, uint32_t shared = 0);
  // MtpBuffers::hh's rows. Without shared lists: kDeepM + 1 (row 0 = h_{pos-1}, rows 1..M the verify rows' hidden, of the
  // longest chain). With them: each sequence's kM + 1 rows (sequence q's from row q x (kM + 1)), then the row lists'
  // saved hidden rows (`shared` since the rows' post-final-norm `x`), the head's input rows (`shared`, gathered from the
  // two regions before by embedding_step) and the row draft list's chain rows (kM: model::q38::build_draft_rows' dh).
  static uint32_t hh_rows(uint32_t seqs, uint32_t shared);
};

// --- a tap drafter's verify state (DFlash) --------------------------------------
//
// With a drafter the verify lists run up to M = 8 rows (K <= 7 drafts + the pending id).
struct TapVerifyDims {
  static constexpr uint32_t kRows = 8;
};

// --- the deep verify lists' chain scratch ------------------------------------
//
// The lists of 32 and 64 rows (DecodeScratchDims::kDeepM) chain a run's rows through a GDN state and the conv rows 16..
// (kernels::delta::gdn_conv_x_layer_bytes at the model's conv channels a layer).
struct ChainSizes {
  [[=gs::scratch]] size_t gdn_x = 0;
  [[=gs::scratch]] size_t conv_x = 0;
};
static_assert(gs::sizes_problem<ChainSizes, EngineSnap>().empty(), gs::sizes_problem<ChainSizes, EngineSnap>());
static_assert(gs::snapshot_problem<EngineSnap, PersistentSizes, DecodeScratchSizes, MtpSizes>().empty(),
              gs::snapshot_problem<EngineSnap, PersistentSizes, DecodeScratchSizes, MtpSizes>());
ChainSizes deep_chain_sizes(const model::ModelDesc& desc);

// Where the verify list copies each tap: for every site s in [0, layers] the indices t into `layers` whose
// tapped layer is s - 1 - copied after the input fold of layer s (layer s - 1's output), or for s == layers
// after the final norm's fold (the last layer's output). Throws std::invalid_argument unless `layers` is
// non-empty, strictly ascending and every entry < desc.layers. Host only (tests/model/qwen38/dflash_engine_host_test).
std::vector<std::vector<uint32_t>> tap_sites(const model::ModelDesc& desc, const std::vector<uint32_t>& layers);

// --- prefill::Int8State (the h8 path) ----------------------------------------

// The three scratch buffers Int8State's constructor allocates for its `max_k` (the
// MLP intermediate: down's K), and - separately, because they are built per weight
// on first use - the rotated column scales: ws and 1/ws, fp32 [N] each, for every
// h8 linear of every layer (lm_head excluded: it is never an h8 linear). Both are
// what `Int8State::bytes()` counts. The per-K sign tables (`signs_f32`, `sign_bits`:
// K x 4 + K / 8 bytes for each of the 3-4 distinct K, ~0.1 MB) are NOT in bytes() and
// so are not here either; they are inside the reserve (memory_plan.h).
//
size_t int8_scale_bytes(const model::ModelDesc& desc);
// the same for layers [first, last) only - one pipeline stage's linears, which is
// what that device's Int8State holds (int8_scale_bytes(desc) is the whole range).
size_t int8_scale_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last);
// The `max_k` Int8State is built with: the widest int4 K the h8
// walk runs - the MLP intermediate (down's K).
uint32_t prefill_int8_max_k(const model::ModelDesc& desc);

}  // namespace model::q38
