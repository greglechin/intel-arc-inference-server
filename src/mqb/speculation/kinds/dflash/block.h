#pragma once
// The block drafter's recorder on one card, once for every checkpoint: its layers over the draft rows, the context's
// projection of kept and of prompt rows, the walk over the candidates. A checkpoint's form (forms.h) reads the
// weights and says, as data and by shape, what they are and which binaries the rows of a list take (Parts). Four parts
// are taken in one of several ways, each by what it reads:
//   a linear of a few rows      mqb::blocks::StepLinear, by the weight's packing (mqb/blocks/linear.h)
//   a linear of a prompt's rows WideLinear (wide.cc), by the weight's packing
//   a row's 16 best ids         Ranking (ranking.cc), by the packing of the model's head
//   the cards' sums added up    CardSum (card_sum.cc), by the landing they cross through
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "kernels/drafter/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/blocks/linear.h"
#include "mqb/speculation/kinds/dflash/recorder.h"
#include "mqb/speculation/kinds/launcher.h"

namespace mqb::speculation::dflash {

inline const void* at(const void* p, size_t bytes) { return static_cast<const uint8_t*>(p) + bytes; }
inline void* at(void* p, size_t bytes) { return static_cast<uint8_t*>(p) + bytes; }

// ---- weights ---------------------------------------------------------------------------------------------------------

struct Layer {
  blocks::StepLinear qkv{}, o{}, gate_up{}, down{};
  blocks::StepLinear down_shared{};   // `down` in the lists over several requests
  blocks::StepLinear kv{};            // qkv's outputs k || v alone
  blocks::StepLinear attn_kproj{}, mlp_kproj{};              // the convolutions' kernels
  const void *attn_base = nullptr, *mlp_base = nullptr;      // fp32 [side][tap][hidden]
  const void *in_norm = nullptr, *post_norm = nullptr;       // fp32 [hidden]
};
// DSpine's code bridge behind each layer.
struct Bridge {
  std::vector<blocks::StepLinear> read{}, write{};
  blocks::StepLinear codes{};
  const void *bias = nullptr, *tg = nullptr, *tsv = nullptr;
};
// This card's share, as its launches bind it. A card that only ranks and walks has no layers.
struct Body {
  blocks::StepLinear fc{};
  std::vector<Layer> layers{};
  const void *hidden_norm = nullptr, *final_norm = nullptr;   // fp32 [hidden]
  const void* qk_norm = nullptr;                              // fp32 [layers][q | k][head dim]
  const void* rope = nullptr;          // the angles' table, or their frequencies where the kernels compute them
  const void* mask = nullptr;          // the mask's row: fp32, or bf16 for an embedding with a norm behind it
  blocks::StepLinear sel_proj{};
  const void *pred = nullptr, *succ = nullptr;                // bf16 [vocab][rank]
  Bridge bridge{};
};

// ---- memory ----------------------------------------------------------------------------------------------------------

// What the lists write between their launches, one for all of them: they run one after the other. Which of them a card
// has is its form's.
struct Scratch {
  std::unique_ptr<l0::Mem> rope, resid, h, x, xa, gout, co, q, kb, vb, part, kv, logits, top, cand, unary, hid, picks,
      rowsum, raw, codes, rms, base, own;
  std::unique_ptr<l0::Mem> ahead;   // a step's rows projected behind it, two steps in turn
};
using Entry = std::pair<std::unique_ptr<l0::Mem> Scratch::*, size_t>;
size_t total(const std::vector<Entry>& all);
// A card's memory as its form takes it, counted.
struct Memory {
  l0::Context& ctx;
  size_t bytes = 0;
  std::unique_ptr<l0::Mem> make(size_t n) {
    bytes += n;
    return std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, n);
  }
  Scratch scratch(const std::vector<Entry>& all) {
    Scratch s;
    for (const auto& [m, n] : all)
      if (n != 0) s.*m = make(n);
    return s;
  }
};

// ---- which kernels ---------------------------------------------------------------------------------------------------

struct Kernel {
  std::string binary{};
  const char* entry = nullptr;
};
// A draft list's binaries, and how its attention over the ring is cut: the lanes and the ring positions of a
// work-group, and the grid's third dimension.
struct DraftKernels {
  std::string prep{}, part{}, reduce{}, select{};
  uint32_t part_lanes = 0, part_positions = 0, part_blocks = 1;
};
struct FollowKernels {
  Kernel norm{};
  std::string store{};
};

// ---- the parts that differ by what they read ---------------------------------------------------------------------------

// Behind a linear cut by its inputs between the cards: both parts of `rows` fp32 rows at `sums` added in card order, so
// each card goes on with the same rows. `slices`: the partial sums an output the linear leaves.
class CardSum {
 public:
  virtual ~CardSum() = default;
  virtual void record(Launcher& launch, l0::CmdList& into, uint32_t rows, void* sums, uint32_t slices) = 0;
};
// cards/step.cl's send and sum through the model's own step landings (Taps::landing); `own`: fp32 [rows][hidden].
std::unique_ptr<CardSum> folded_sum(Taps& taps, uint32_t rank, void* own);
// 16 rows a crossing through a landing of the drafter's (mail_landing): one launch adds and sends, `by_row` with a
// work-group a row, else one for each 256 columns of a row.
std::unique_ptr<CardSum> mailed_sum(const model::CardSeat::Landing& landing, uint32_t hidden, uint32_t rank,
                                    Kernel kernel, bool by_row);
model::LandingAsk mail_landing(uint32_t rows, uint32_t hidden);

// The 16 best ids of each draft row on this card and their logits, into Scratch::cand and unary, by the model's head
// over the final norm's rows (Scratch::x).
class Ranking {
 public:
  virtual ~Ranking() = default;
  // Gives the rows it ranked, where this card goes on with them; null: another card does. `index`: DraftBind's.
  virtual const void* rank(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows, uint32_t index) = 0;
  // The logits of those ids over Scratch::raw, into base (DSpine).
  virtual void base(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows) = 0;
  // Two cards' ids into the best of both inside the list, on the cards that walk.
  virtual void join(Launcher& launch, l0::CmdList& into, const Scratch& t, uint32_t rows) = 0;
};
// An int8 head with a 2-bit copy: the copy picks each row's `candidates` ids, the exact head ranks them.
struct Int8Head {
  uint32_t hidden = 0, rows = 0, candidates = 0;     // `rows`: those this card ranks
  const void *exact = nullptr, *scales = nullptr;    // from the first of them on
  const void* coarse = nullptr;                      // null: the picks are another card's
  std::string pick{}, rerank{}, rerank_base{};
  float mult = 1.0f, cap = 0.0f;                     // the logits' scale and their soft cap
  // Two whole drafters: the lists cross in one row of a sum.
  bool merges = false;
  uint32_t rank = 0;
  float merged_mult = 1.0f;
  Taps* taps = nullptr;                              // whose one-row landing they cross through
  // The layers on one card and the walk on another: the memory on the walk's card that takes a pass's rows and picks,
  // a stride a pass, and the event the layers' card signals behind them.
  void *sent_x = nullptr, *sent_picks = nullptr;
  size_t x_stride = 0, picks_stride = 0;
  std::span<void* const> events{};
};
std::unique_ptr<Ranking> int8_ranking(Int8Head head);
// A head in packed 4-bit groups: every logit of this card's rows, then the best of them. On two cards card 1 sends its
// ids to card 0, which keeps the best 16 of both and walks.
struct Packed4Head {
  blocks::StepLinear exact{};
  uint32_t hidden = 0;
  Kernel first{};                    // the 16 best of each 4,096 logits
  std::string second{};              // ... and of those
  float mult = 1.0f, cap = 0.0f;
  Kernel cross{};                    // card 1's send or card 0's merge; no binary: one card
  bool walks = true;
  model::CardSeat::Landing landing{};
};
std::unique_ptr<Ranking> packed4_ranking(Packed4Head head);
model::LandingAsk ids_landing(uint32_t draft_rows);
uint32_t packed4_top_chunks(uint32_t vocab);

// A linear over a prompt's rows, in card memory nothing reads any more (PromptBind::scratch).
class WideLinear {
 public:
  // The rows a turn takes, and where they lie: the normed rows bf16 [rows][hidden], fc's and k || v's sums fp32.
  struct Room {
    uint32_t rows = 0;
    void *x = nullptr, *fc = nullptr, *kv = nullptr;
  };
  // What a product left: the sums, and the scales the kernel behind it multiplies in (scaled).
  struct Sums {
    const void* scales = nullptr;
    uint32_t scaled = 0;
  };
  virtual ~WideLinear() = default;
  virtual Room room(const PromptBind& b) = 0;
  virtual Sums product(Launcher& launch, l0::CmdList& into, const PromptBind& b, const blocks::StepLinear& w,
                       const void* x, uint32_t rows, void* out) = 0;
};
// Tiled weights, int4 or int8, unpacked a slab of columns at a time.
std::unique_ptr<WideLinear> tiled_wide(l0::Context& ctx, const kernels::drafter::Shape& shape, uint32_t fc_inputs,
                                       bool int4);
// Packed 4-bit weights read as they are, 64 rows a turn.
std::unique_ptr<WideLinear> packed4_wide(const kernels::drafter::Shape& shape, Kernel gemm, Kernel columns);

// ---- the recorder ----------------------------------------------------------------------------------------------------

// What a card does behind its ranking.
enum class Ends : uint8_t {
  Walks,    // the walk is the list's last launch
  Shares,   // it leaves its candidates for the host to join
};
struct Parts {
  Values values{};                         // `drafts` and `follows` name the lists of the two tables below
  Heads heads{};
  kernels::drafter::Shape shape{};          // this card's share: its heads and its MLP
  Body body{};
  Scratch scratch{};
  std::vector<DraftKernels> drafts{};      // Values::drafts, entry for entry
  std::vector<FollowKernels> follows{};    // Values::follows
  Kernel embed{};                          // for a packed 4-bit embedding or one with a norm behind it
  std::string bridge{};                    // DSpine's
  std::string wide_kernels{};              // the prompt rows' norm and store
  std::unique_ptr<CardSum> sum{};          // null: no linear is cut between cards
  std::unique_ptr<Ranking> ranking{};
  std::unique_ptr<WideLinear> wide{};
  Ends ends = Ends::Walks;
  bool gives_rows = true;                  // the selector's projection of the rows is this card's to give (Left::hid)
  bool projects_first = false;             // it is computed before the ranked ids cross, not behind them
  bool of_several = false;                 // Launcher's
  size_t bytes = 0;
  std::shared_ptr<void> weights{};         // what `body` points into
};
std::unique_ptr<Recorder> make_block(l0::Context& ctx, Taps& taps, Parts parts);

}  // namespace mqb::speculation::dflash
