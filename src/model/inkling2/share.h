#pragma once
// What one card holds of Inkling 2 Mini: its part of the heads and of the experts' width, the memory of its weights,
// its requests' state and its scratch, and the launches' way to the binaries and the weights. The recorders of the
// decode lists (decode.cc) and of the prompt pass (prompt.cc) read it; nothing here records a layer.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "model/inkling2/tensors.h"
#include "model/inkling2/inkling2.h"
#include "model/model_family.h"
#include "mqb/blocks/best_ids.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/blocks/linear.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/blocks/batch_rows.h"
#include "mqb/blocks/control.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/prefill/fp32_operands.h"
#include "mqb/speculation/tapped_rows.h"

namespace model::inkling2 {

using D = Inkling2Desc;
inline constexpr size_t kF32 = sizeof(float), kBf16 = sizeof(uint16_t), kWord = sizeof(uint32_t);
inline const std::string kRoot(kInkling2Prefix);

// A request's rows in a step (its pending id and seven drafts), a step's rows, and the requests a card holds.
inline constexpr uint32_t kRows = 8, kStepRows = 16;
// The window visits keep their keys in a ring of kRing positions a request, read back kWindowRows behind the next one.
inline constexpr uint32_t kRing = 4096, kWindowRows = D::window - 1;
// The attention's key blocks a kv head; a deep step's key spans fill the same partial sums.
inline constexpr uint32_t kPartitions = 32;
// The rows a convolution reads behind its own: a history's rows.
inline constexpr uint32_t kHistory = D::conv_taps - 1;
// The best ids a row gives a sampler.
inline constexpr uint32_t kBest = 64;
// A prompt chunk's rows; its attention takes them in parts, which the ring holds with their window; the experts' tile,
// the columns a linear unpacks at once, and the rows of a chunk that is one chunk however it could be cut.
// The widest prompt chunk the kernels take. The attention reads a chunk in pieces of kPromptAttentionRows, the experts in
// tiles, the linears in slabs, whatever its rows.
inline constexpr uint32_t kPromptRowsMost = 16384;
inline constexpr uint32_t kPromptAttentionRows = 2048, kPromptExpertTile = 32, kPromptSlab = 1024;
// The prompt GEMM of 16 rows by 64 columns: some of its linears are no whole tiles of 128 columns.
inline constexpr const char* kNarrowTile = "linear_prompt_bf16_short_A2_B2_S2";
static_assert(kPromptAttentionRows + kWindowRows <= kRing);
// The rows a drafter reads: the hidden row behind four visits, side by side (the last one behind the final norm).
inline constexpr std::array<uint32_t, 4> kTapVisits{5, 23, 41, D::visit_count};
inline constexpr size_t kTapRow = kTapVisits.size() * D::hidden * kBf16;

// Card `rank` of the `cards` that share a copy: an equal part of every visit's heads (with their caches, rings and k
// and v histories) and of every expert's width. The rest of the walk and the head are whole on every card.
struct Part {
  uint32_t rank = 0, cards = 1;
  constexpr bool split() const { return cards > 1; }
  constexpr uint32_t q_heads() const { return D::q_heads / cards; }
  constexpr uint32_t kv_heads() const { return D::kv_heads / cards; }
  constexpr uint32_t q_n() const { return q_heads() * D::head_dim; }
  constexpr uint32_t kv_n() const { return kv_heads() * D::head_dim; }
  constexpr uint32_t rel_n() const { return q_heads() * D::relative_dim; }
  constexpr uint32_t inter() const { return D::inter / cards; }
  // The card's first head: where its rows begin in the per-head tensors every card holds whole.
  constexpr size_t first_q() const { return size_t(rank) * q_heads(); }
  constexpr size_t first_kv() const { return size_t(rank) * kv_heads(); }
};

// The experts as such a card holds them.
constexpr mqb::blocks::ExpertWidths expert_widths(const Part& p) {
  return {.experts = D::experts, .chosen = D::top_k, .hidden = D::hidden, .inter = p.inter(), .split = p.split()};
}

// What a share is made for: CopyAsk's part of the memory.
struct Shape {
  uint32_t requests = 1, max_len = 0, pool_pages = 0, lanes = 1;
  uint32_t prompt_rows = 0;   // the prompt buffers' rows: a chunk's most
  bool kv8 = false;         // the full visits' rows in int8
  bool int8_pass = false;   // the int8 prompt pass
  bool taps = false;        // the lists leave a drafter's rows
  bool own_drafter = false; // ... for the model's own drafter, which lies on the card too
  bool trees = false;       // the lists that verify draft trees
  uint32_t step_rows = kRows;   // the widest step's (lists.h)
  mqb::prefill::Cut cut{};       // of a prompt, on these cards at this pass
  // The images that wait for their save at once: with one lane two, so that a chunk is not held up by the save of the
  // point before it.
  uint32_t images() const { return std::max(lanes, 2u); }
};
Shape shape_of(const CopyAsk& ask, uint32_t cards);
// The rows a drafter reads of a copy of that shape: behind a step's list and a prompt's chunks.
mqb::speculation::TappedSteps::Facts step_taps(const Shape& shape);
mqb::speculation::TappedPrompts::Facts prompt_taps(const Shape& shape);

using Buffer = std::unique_ptr<l0::Mem>;

// The groups of products the int8 prompt pass multiplies in int8 (FamilyInfo::int8_products).
inline constexpr std::string_view kInt8Attention = "attention", kInt8Experts = "experts";
// The buffers, once as their bytes (T: size_t) and once as the allocations (T: Buffer; null where the bytes are 0).
template <class T>
struct WeightsOf {
  T prompt_int8{};      // the int8 prompt pass: the attention's linears rotated, written once at the load
  T prompt_experts{};   // ... on cards that share a copy: the NVFP4 layers' gate and up as rotated s4 blocks
};
template <class T>
struct KvOf {
  T full_k{}, full_v{};               // [full visit][the pool's positions][the card's heads]
  T full_k_scale{}, full_v_scale{};   // int8 rows: fp16 a (position, kv head)
};
template <class T>
struct StateOf {                      // a request's parts one after another
  T ring_k{}, ring_v{};               // [request][window visit][kRing][the card's heads] bf16
  T conv_k{}, conv_v{};               // [request][visit][kHistory][the card's heads] fp32
  T conv_attn{}, conv_mlp{};          // [request][visit][kHistory][hidden] fp32, whole on every card
  T page_table{};                     // [request][pages]
  T words{};                          // Words
  // the model's own drafter's context (mqb::speculation::BlockHead::Memory)
  T draft_window_k{}, draft_window_v{}, draft_full_k{}, draft_full_v{}, draft_tap{};
};
template <class T>
struct ScratchOf {
  T residual{}, block_bank{}, messages{}, controller{}, inputs{}, projections{}, full_taps{}, attention_parts{},
      attn_output{}, routes{}, expert_union{}, expert_hidden{}, expert_output{}, pending_conv{}, logits{},
      argmax_parts{}, head_scratch{}, own_draft{};
  T last_rows{};   // the normed row each request's prompt ended with, for its head
};
template <class T>
struct PromptOf {                     // one lane's
  T residual{}, block_bank{}, messages{}, controller{}, inputs{}, projections{}, conv{}, full_taps{}, attention{},
      linear_slab{}, linear_tail_input{}, linear_tail_output{}, route_logits{}, routes{}, expert_counts{},
      expert_header{}, expert_rows{}, expert_pairs{}, expert_items{}, expert_inputs{}, expert_hidden{},
      expert_output{};
  T int8_rows{}, int8_scales{};       // the int8 pass: a linear's rotated rows and their scales
  T int8_f32{};                       // ... the attention's gated output as fp32 rows, where its quantiser reads them
  T sum_part{}, sum_landing{};        // cards that share a copy: the card's part of a sum and two landings of others'
  T image{};                          // requests' states at snapshot points (state.cc's layout), Shape::images() of them
                                      // over the lanes
};
struct Sizes {
  WeightsOf<size_t> weights;
  size_t loaded = 0;                  // the checkpoint's, its head's 2-bit copy with them
  KvOf<size_t> kv;
  StateOf<size_t> state;
  ScratchOf<size_t> scratch;
  PromptOf<size_t> prompt;            // a lane's
  uint32_t lanes = 1;
  size_t taps = 0;                    // the rows a drafter reads
  FamilyCard::Memory memory() const;
};
// `loaded`: the bytes of the tables' slots (tensors.h).
Sizes sizes(const D& d, size_t loaded, const Shape& shape, const Part& part);

// A request's rows in a chat's stored state (state.cc) lie as one card would hold them, whatever the cards: this is
// where a tensor of the card's rows begins there, and the image's bytes.
struct StateLayout {
  enum Tensor : uint32_t { RingK, RingV, ConvK, ConvV, ConvAttn, ConvMlp, kTensors };
  std::array<size_t, kTensors + 1> begin{};
  // `cards`: the cards whose rows the image holds side by side (1: one card's own, a snapshot's copy on the card).
  StateLayout(const D& d, const Part& part, uint32_t cards);
  size_t bytes() const { return begin[kTensors]; }
};

// The words the decode lists read and write, on the card and in the host's copy alike.
struct KeepWords {   // a row step's keep: the step's rows and, in each run's first row, the rows it keeps
  uint32_t pos = 0, n_active = 0, pad[6] = {};
  mqb::blocks::BatchRow rows[kStepRows];
};
struct Words {
  mqb::blocks::Control own[kMostRequests];                   // a request's own lists
  mqb::blocks::BatchRow own_rows[kMostRequests][kRows];      // ... its rows as a table, where a list reads them so
  mqb::blocks::Control step;                                 // a row step's
  mqb::blocks::BatchRow rows[kStepRows];
  KeepWords keep;
  // Of a step of draft trees, a table row a list row: the step's own, and those its keep reads.
  mqb::draft_tree::TreeRow tree[kStepRows], keep_tree[kStepRows];
};

// The rows before a step's rows that a request owns: its state's place in every buffer.
struct View {
  mqb::blocks::Control* ctl = nullptr;
  size_t ring = 0, conv_kv = 0, conv_h = 0;              // bytes
  const uint32_t* pages = nullptr;
};

using Into = mqb::blocks::Launch;   // a list while it is recorded

// The int8 prompt pass's linears, by name under a layer's prefix, at the card's widths.
struct Int8Linear {
  const char* name;
  uint32_t K, N;
  uint32_t columns() const { return (N + 255) / 256 * 256; }   // the int8 GEMM's work-group
  size_t bytes() const { return size_t(K) * columns() + size_t(columns()) * kF32; }
};
std::array<Int8Linear, 6> int8_linears(const Part& part);

// One card's share.
class Share {
 public:
  // `checkpoint`'s weights have their memory, and are filled by who loads to_load().
  Share(l0::Context& ctx, const D& d, std::shared_ptr<const mqb::loader::Checkpoint> checkpoint, const Shape& shape,
        const Part& part);
  mqb::loader::Table& to_load() { return *to_load_; }

  // Before the first launch, the weights streamed in: the copies of them the card makes for itself.
  void loaded();

  template <class... Args>
  void launch(const Into& into, const std::string& variant, const char* entry, uint32_t group, uint32_t gx, uint32_t gy,
              Args... args) {
    launch_3d(into, variant, entry, group, gx, gy, 1, args...);
  }
  template <class... Args>
  void launch_3d(const Into& into, const std::string& variant, const char* entry, uint32_t group, uint32_t gx,
                 uint32_t gy, uint32_t gz, Args... args) {
    mqb::blocks::run(kernels, into, {variant, entry, group, gx, gy, gz}, args...);
  }
  // A linear's weight.
  mqb::blocks::Matrix matrix(const std::string& name) const;
  // A decode list's linear of `rows` rows.
  void linear(const Into& into, const std::string& name, uint32_t rows, const void* input, void* output);
  // A step's linear whose binary does more than the product; `more`: what it takes behind the product's own arguments.
  template <class... More>
  void fused(const Into& into, const mqb::blocks::Binding& b, const std::string& name, const void* input, void* output,
             const More&... more) {
    mqb::blocks::StepLinear{.w = matrix(name)}.as(kernels, into, b, input, output, more...);
  }

  // A tensor of the release by its name (mtp.safetensors' as that file has them), or the drafter's folded head.
  const mqb::loader::Table::Placed& tensor(const std::string& name) const { return tensors_.at(name); }
  const void* weight(const std::string& name) const { return tensor(name).at; }
  const void* scales(const std::string& name) const { return tensor(name).scales; }
  // Layer l's routed experts in the card's memory, and their form.
  mqb::blocks::ExpertWeights experts(uint32_t l) const;
  // The head's rows ranked: whole on every card.
  static mqb::blocks::BestId best_id(uint32_t rows);
  static mqb::blocks::BestIds best_ids();
  mqb::blocks::CandidateHead candidate_head() const;
  // A per-head tensor every card holds whole, from the card's first head on (`width` fp32 a head).
  const void* head_weight(const std::string& name, size_t first, size_t width) const;
  View view(uint32_t request) const;
  // A visit's rows of a request's caches: a window visit's ring, a full visit's rows of the pool.
  struct Cache {
    void *k, *v, *ks, *vs;   // ks, vs: int8 rows' scales (null: bf16 rows)
  };
  Cache cache(const Inkling2Visit& visit, const View& view) const;
  size_t kv_rows() const;   // the pool's positions
  // Bytes a request in the rings and histories.
  size_t ring_stride() const { return size.state.ring_k / shape.requests; }
  size_t conv_kv_stride() const { return size.state.conv_k / shape.requests; }
  size_t conv_h_stride() const { return size.state.conv_attn / shape.requests; }
  uint32_t pages_a_request() const { return uint32_t(size.state.page_table / kWord / shape.requests); }

  l0::Context& ctx;
  const D desc;
  const Shape shape;
  const Part part;

 private:
  Weights loaded_;
  std::optional<mqb::loader::Table> to_load_;   // the lines over loaded_, until they are filled
  std::map<std::string, mqb::loader::Table::Placed> tensors_;

 public:
  const Sizes size;
  WeightsOf<Buffer> weights;
  KvOf<Buffer> kv;
  StateOf<Buffer> state;
  ScratchOf<Buffer> scratch;
  std::vector<PromptOf<Buffer>> prompt;   // a lane each
  mqb::speculation::TappedSteps step_taps;
  mqb::speculation::TappedPrompts prompt_taps;
  Buffer words_host, pages_host;
  Words& card_words() const { return *state.words->as<Words>(); }
  Words& host_words() const { return *words_host->as<Words>(); }

  // The int8 pass's rotated linears by weight name, and each NVFP4 layer's s4 copy (null: the layer has none).
  struct Rotated {
    const std::byte* data = nullptr;
    uint32_t K = 0, N = 0, columns = 0;
  };
  std::map<std::string, Rotated> rotated;
  std::array<const void*, D::layers> s4_experts{};
  mqb::blocks::KernelSet kernels{ctx, false};

 private:
  void build_candidate_head();
  void rotate_linears();
  void rotate_experts();
};

// The model's own drafter (dspark.cc): its scratch on a copy of `max_len` positions, and what of that is written once;
// every request's context.
size_t own_draft_bytes(uint32_t max_len);
void own_draft_state(StateOf<size_t>& state, const D& d, const Shape& shape, const Part& part);
void upload_own_draft(Share& share);

// The deep steps' attention, by the share's heads and cache form.
std::string deep_attention(const Part& part, bool kv8);

// The kernels that read a row's neighbours along its path in a draft tree have the name of the row step's and this.
inline constexpr const char* kTreeForm = "_TREE";
// The row counts of the lists that verify draft trees, and whether the build holds every kernel of theirs.
inline constexpr std::array<uint32_t, 2> kTreeRows{kRows, kStepRows};
bool trees_built(const Part& part, bool kv8);

inline void* at(const Buffer& mem, size_t offset = 0) { return mem ? mem->as<std::byte>() + offset : nullptr; }

}  // namespace model::inkling2
