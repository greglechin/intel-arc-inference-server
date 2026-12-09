#pragma once
// a Kolibri-1 engine on one card for the card tests (kolibri_decode_test, kolibri_golden_test,
// kolibri_partial_test): the load straight onto the card, the engine.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "l0/context.h"
#include "loader/kolibri1_loader.h"
#include "loader/snapshot.h"
#include "runtime/kolibri/kolibri_engine.h"
#include "runtime/kolibri/kolibri_sizes.h"

namespace kolibri_rig {

struct Options {
  uint32_t max_len = 16384;
  bool int8_head = false;
  uint32_t layers = 0;  // development mode
  bool debug_tap = false;
  runtime::kolibri::TapAt tap_at = runtime::kolibri::TapAt::LayerOut;   // the debug tap's point
  uint32_t prefill_timeout_ms = 120000;   // runtime::PipelineOptions' bound on one prefill wait
};

struct Rig {
  std::unique_ptr<l0::Context> c0;
  std::unique_ptr<runtime::kolibri::KolibriEngine> eng;
};

// The snapshot `arg` resolves to when it is a Kolibri-1 checkpoint, else "" (the caller SKIPs, 77).
inline std::string kolibri_snapshot(const std::string& arg) {
  try {
    const std::string s = loader::resolve_snapshot(arg);
    return loader::is_kolibri1_checkpoint(s) ? s : "";
  } catch (const std::exception&) {
    return "";
  }
}

// The context is opened once per process and reused (the caller keeps the Rig alive across engines).
inline void build(Rig& r, const std::string& snap, const Options& o) {
  r.eng.reset();
  if (!r.c0) r.c0 = std::make_unique<l0::Context>(0u);
  loader::KolLoadedModel m = loader::load_kolibri1(*r.c0, snap, o.max_len,
                                                   o.int8_head ? loader::LmHeadForm::Int8 : loader::LmHeadForm::Checkpoint,
                                                   o.layers);
  runtime::PipelineOptions po;
  po.prefill_timeout_ms = o.prefill_timeout_ms;
  r.eng = std::make_unique<runtime::kolibri::KolibriEngine>(
      *r.c0, std::move(m), o.max_len, runtime::kolibri::DebugTap{o.debug_tap, o.tap_at}, po);
}

// The ids of a whitespace-separated file, each < vocab.
inline std::vector<uint32_t> read_ids(const std::string& p, uint32_t vocab) {
  std::vector<uint32_t> ids;
  FILE* f = std::fopen(p.c_str(), "r");
  if (!f) return ids;
  long long v;
  while (std::fscanf(f, "%lld", &v) == 1)
    if (v >= 0 && v < (long long)vocab) ids.push_back(uint32_t(v));
  std::fclose(f);
  return ids;
}

}  // namespace kolibri_rig
