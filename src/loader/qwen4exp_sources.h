#pragma once
#include <cstddef>
#include <set>
#include <string>

#include "loader/safetensors.h"
#include "model/qwen4exp.h"

// Load-time switches that serve some of the export's weights from a second checkpoint of the same model (b70-serve
// --dense-from / --dense-groups / --dense-form and --experts-from), so a restart can A/B one suspected source of a
// difference. Off - the default - the export alone: q4_overlay is q4_forms and no other file is opened.
//
// --dense-from DIR: the chosen groups' linears of the main layers (`mtp.*` stays the export's) read from DIR's bf16
// `<linear>.weight` in place of the export's `.qweight` / `.scales` / `.qzeros`. Groups (the CPU reference's names):
// gdn = linear_attn.in_proj_qkv / in_proj_z / out_proj, qsa = self_attn.q / k / v / o_proj, shared =
// mlp.shared_expert.gate / up / down_proj. Form int4: each re-rounded at load to int4 g64 by loader::rtn_int4_g64 (the
// rule the MTP head's bf16 experts get; the export's layout, kernels and bytes). Form bf16: the set shows the
// `.weight` tensors and the forms are read from them (q4_forms).
// --experts-from DIR: the main layers' routed experts (`mlp.experts.<e>.{gate,up,down}_proj`) from DIR's GPTQ int4 -
// group 64 or 128 from the scales' shape, zero point 8 (qzeros 0x77777777) and g_idx, when shipped, the identity
// (assert_quant_invariants proves both on the overlaid set). A g128 scale serves both of its g64 groups
// (LinearSrc::classify), so the experts dequantise exactly to DIR's. The MTP head's experts stay the export's.
// Only DIR's files that hold a needed tensor are opened; a needed tensor missing from DIR, or of another dtype or
// shape than the export's (dequantised) one, is refused by name.
namespace loader {

struct Q4Sources {
  std::string dense_from;                           // a resolved snapshot directory (empty: off)
  bool gdn = true, qsa = false, shared = false;     // --dense-groups
  model::Q4Form dense_form = model::Q4Form::Bf16;   // --dense-form
  std::string experts_from;                         // a resolved snapshot directory (empty: off)
  bool on() const { return !dense_from.empty() || !experts_from.empty(); }
  std::string groups() const;   // the chosen groups as --dense-groups spells them
  // What the switches change, for --weights-cache's layout text and the disk prefix cache's namespace (a leading
  // space before each); empty when off.
  std::string text() const;
};

// --dense-groups' comma list (gdn, qsa, shared; at least one, each once) into `s`; throws naming the bad entry.
void parse_dense_groups(const std::string& list, Q4Sources& s);

// The export's tensor set with `s` applied, and what the load needs of it.
struct Q4Overlay {
  model::Q4Forms forms;                 // q4_forms over the set the repack reads
  std::set<std::string> rerounded;      // int4 form: the linears (no suffix) Q4Checkpoint re-rounds from `.weight`
  size_t g_idx = 0;                     // DIR's g_idx tensors taken (an undeclared desc_act's count leaves them out)
  std::string lines;                    // one startup line a switch
};
// The bf16 form's dense groups are applied before the forms are read (the forms read their `.weight` names); the int4
// form's and the experts after (the forms stay the export's int4; a g128 expert can come from DIR only).
Q4Overlay q4_overlay(SafetensorsSet& set, const model::Qwen4ExpDesc& d, const Q4Sources& s);

}  // namespace loader
