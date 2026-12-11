#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "loader/kolibri1_layout.h"
#include "loader/lm_head_int8.h"
#include "loader/loader.h"   // DeviceWeight - reused, not re-declared
#include "model/kolibri1.h"

// Kolibri-1 on one B70 - the checkpoint's tensors in the layouts
// src/kernels/kolibri/*.cl and the reused gemv / gemv_bf16 / gemv_i8w kernels read
// (loader/kolibri1_layout.h sizes every allocation; loader/kolibri1_repack.h is the host half).
// A loader BESIDE loader::load: their files are untouched; the public
// pieces are reused - resolve_snapshot, QuantConfig::parse, SafetensorsSet,
// assert_quant_invariants, LinearSrc::classify, the int8 lm_head quantiser.
//
// Each layer is repacked from the shards and uploaded straight onto the card, beside the embedding, the
// final norm, lm_head and (a model with a sliding layer) the RoPE table.
namespace loader {

struct KolLayer {
  std::unique_ptr<DeviceWeight> qkv, oproj;        // int4 layout 0 (the desc's S) or bf16 tiled
  std::unique_ptr<l0::Mem> norms;                  // fp32 Kolibri1Desc::norm_floats(), plain w
  std::unique_ptr<DeviceWeight> router;            // bf16 tiled {hidden, router_n}, rows >= experts zero
  std::unique_ptr<l0::Mem> bias;                   // fp32 [router_n], 0 past the experts
  std::unique_ptr<l0::Mem> gate_up, down;          // int4 layout-1 blocks, block e at e x block
  std::unique_ptr<l0::Mem> shared_gate_up, shared_down;   // int4 layout-1 blocks, a routed expert's form
};

struct KolDevicePart {
  std::vector<KolLayer> layers;                    // index = layer
  std::unique_ptr<l0::Mem> embed;
  std::unique_ptr<l0::Mem> final_norm;
  std::unique_ptr<DeviceWeight> lm_head;
  std::unique_ptr<l0::Mem> rope;                   // a model with a sliding layer
  size_t bytes = 0;                                // weights, == kol_weight_bytes (RoPE apart)
  size_t rope_bytes = 0;
  const KolLayer& layer(uint32_t l) const { return layers.at(l); }
};

struct KolLoadedModel {
  model::Kolibri1Desc desc;                        // layers = layers_limit when one was given
  KolDevicePart part;
  uint32_t max_len = 0, trained_max_len = 0;
  bool int8_head = false;
  uint32_t checkpoint_layers = 0;                  // the checkpoint's own count (>= desc.layers)
  size_t unconsumed = 0, read_per_token = 0;       // read_per_token: derived
  size_t subnormal_scales = 0;
  double seconds = 0, lm_head_quant_seconds = 0;
  size_t total_bytes() const;                      // the weights + RoPE
};

// True when `snapshot_dir`'s config.json says model_type "kolibri1" (the CLIs' dispatch).
bool is_kolibri1_checkpoint(const std::string& snapshot_dir);

// Loads the checkpoint (resolve_snapshot rules) onto `ctx`. Before a tensor is read:
// config.json held to model::kolibri1() at its layer count, max_len within the trained 262144
// (else refused), the quantisation invariants, the attention arm from
// the names (kol_attn_form), every name accounted for both ways. `layers_limit` > 0 loads only
// layers [0, layers_limit) (development mode: the real checkpoint truncated to fit one
// card) and makes desc.layers = layers_limit - the later layers' tensors are consumed by design and
// listed in one note line. After: zero unconsumed tensors, and the part's bytes equal to kol_weight_bytes.
KolLoadedModel load_kolibri1(l0::Context& ctx, const std::string& snapshot_or_repo, uint32_t max_len,
                             LmHeadForm lm_head = LmHeadForm::Checkpoint, uint32_t layers_limit = 0);

// The descriptor load_kolibri1 would build, from config.json and the tensor names alone (no
// device): the planner needs it before the load (`--max-len auto`).
model::Kolibri1Desc kolibri1_checkpoint_desc(const std::string& snapshot_or_repo, uint32_t layers_limit = 0);

}  // namespace loader
