#pragma once
// The weights of Qwen4-35B-A3B and Qwen3.8-Flash-Next on the cards of a copy, as the lists and the prompt pass read them;
// tensors.h names the file's tensors behind each and layout.h the places inside the packed blocks.
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "l0/memory.h"
#include "model/flash_next/ngram/reader.h"
#include "model/flash_next/ngram/table.h"
#include "model/qwen4/layout.h"
#include "model/qwen4/qwen4exp.h"
#include "model/qwen4/sizes.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/experts/part.h"
#include "mqb/experts/tier.h"
#include "mqb/loader/line.h"

namespace model::qwen4 {

using mqb::loader::Slot;

struct Q4Layer {
  Slot hc_attn, hc_mlp;                       // a gated residual each (q4_hc_offsets)
  Slot gdn_qkvz, gdn_ab, gdn_out, gdn_small;  // a delta-net layer: mqb::blocks::DeltaBlock's block
  Slot qsa_qkvg, qsa_idx, qsa_o, qsa_small;   // an attention layer: q4_qsa_small's
  Slot router;                                // the experts' rows, the shared expert's gate behind them
  Slot gate_up, down;                         // the experts that lie on the card, a block each in the order of their ids
  Slot mirror;                                // the others' in host memory: their gate||up blocks, then their down blocks
  Slot shared;                                // the shared expert: gate||up, then down
  Slot ple;                                   // the n-gram layer's (q4_ple_offsets)
  Slot mlp_gate_up, mlp_down;                 // a dense model, in place of the router and the experts
  void* expert_row = nullptr;   // the blocks' addresses on the card, u64 [2][experts]: gate||up, down. Null: every expert
                                // lies on the card in one range (the drafting head's)
  size_t shared_down_offset = 0;
};

struct Q4DevicePart {
  uint32_t device = 0, first = 0, end = 0;    // layers [first, end) lie here: every layer
  std::vector<Q4Layer> layers;                // [layer - first]
  Slot embed;                                 // bf16 [vocab][hidden] in host memory, on card 0's part: every card reads it
  Slot rope;                                  // fp32 [positions][2][32]
  Slot hc_sig;                                // the residual's gate of every bf16 input (q4_hc_sig_table)
  Slot final_mixer;                           // q4_hc_offsets without the inject rows
  Slot lm_head;                               // int8 rows with an fp32 scale each: the card's run of them
  std::unique_ptr<Q4Layer> mtp;               // the drafting head's layer, whole on the last card; null: not loaded
  Slot mtp_fc, mtp_mixer;                     // q4_mtp_fc_offsets; its own final mixer
  // Made after the load for the prompt pass: the mixers' linears unpacked (bf16, or the int8 pass's rotated int8), by the
  // weight's address, and the residuals' (prepare_hc_slabs), by the block's: the down slab [4 x hidden][512], then in the
  // bf16 pass the up linear's hi||lo slab [2 x low][4 x hidden]. Null: no room, each chunk unpacks the same words. The
  // int8 pass multiplies the up linear by hc_up_i8, which is always there: int8 [4 x hidden][low], a scale a column.
  std::unique_ptr<l0::Mem> mixer_slab, hc_slab, hc_up_i8;
  std::unordered_map<const void*, const void*> mixer_weights;
  std::unordered_map<const void*, const uint16_t*> hc_slabs;
  std::unordered_map<const void*, const uint8_t*> hc_ups_i8;
  std::unique_ptr<l0::Mem> expert_table;      // u64 [layers][2][experts] (Q4Layer::expert_row)
  mqb::experts::Part experts;                 // the routed experts as mqb/experts reads them; no layers: a dense model
  // What the table is checked by before the first step (load_check.h): the word at check_off[g] bytes behind the address
  // in entry check_idx[g] is check_words[g], as it was packed. A block's first and last word and one every 1 MiB.
  std::vector<uint32_t> check_idx, check_off;
  std::vector<uint64_t> check_words;
  size_t bytes = 0;                           // on the card, the rotary table and the gate's apart
  size_t rope_bytes = 0;
  const Q4Layer& layer(uint32_t l) const { return layers.at(l - first); }
};

struct Q4LoadedModel {
  Qwen4ExpDesc desc;
  Q4Placement placement;
  std::vector<Q4DevicePart> parts;            // one a card
  Q4PleTable ple;                             // the n-gram table in host memory, its addresses on card 0
  std::shared_ptr<Q4PleReader> ple_reader;    // its rows from the drive; null: they are in `ple`
  std::unique_ptr<l0::Mem> ple_ptrs1;         // the addresses on card 1
  std::array<size_t, kQ4TpCards> mixer_slab_bytes{}, hc_slab_bytes{};
  uint32_t pf_rows = kPfC;     // a prompt chunk's rows
  mqb::experts::Tier tier, tier1;                  // where the experts lie, by card
  size_t mirror_bytes = 0;                    // the experts in host memory, all cards'
};

}  // namespace model::qwen4
