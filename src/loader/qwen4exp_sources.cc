#include "loader/qwen4exp_sources.h"

#include <format>
#include <map>
#include <stdexcept>
#include <vector>

#include "loader/quant.h"
#include "loader/qwen4exp_repack.h"
#include "loader/snapshot.h"

namespace loader {
namespace {

using model::Qwen4ExpDesc;

const char* const kGdn[] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"};
const char* const kQsa[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"};
const char* const kShared[] = {"mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                               "mlp.shared_expert.down_proj"};
const char* const kProj[] = {"gate_proj", "up_proj", "down_proj"};

std::string dims(const std::vector<uint64_t>& s) {
  std::string t = "[";
  for (size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
  return t + "]";
}
std::string base_of(const std::string& name) { return name.substr(0, name.rfind('.')); }

// The chosen dense groups from s.dense_from: the export's int4 triplets out, DIR's bf16 `.weight` in.
void dense(SafetensorsSet& set, const Qwen4ExpDesc& d, const Q4Sources& s, Q4Overlay& ov) {
  std::map<std::string, std::vector<uint64_t>> want;   // linear -> the export's dequantised shape [N][K]
  size_t n[3] = {};
  const auto add = [&](const std::string& base, size_t& count) {
    const auto it = set.tensors().find(base + ".qweight");
    if (it == set.tensors().end() || it->second.shape.size() != 2)
      throw std::runtime_error("--dense-from: the export has no int4 '" + base + ".qweight' to replace");
    want[base] = {it->second.shape[1], it->second.shape[0] * 8};
    ++count;
  };
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string lp = Qwen4ExpDesc::layer_prefix(l);
    if (s.gdn && !d.is_qsa(l))
      for (const char* m : kGdn) add(lp + m, n[0]);
    if (s.qsa && d.is_qsa(l))
      for (const char* m : kQsa) add(lp + m, n[1]);
    if (s.shared && d.dense())
      throw std::runtime_error("--dense-groups shared: " + d.name + " has a dense MLP, no shared expert");
    if (s.shared)
      for (const char* m : kShared) add(lp + m, n[2]);
  }
  set.overlay(
      s.dense_from, [&](const std::string& name) { return want.contains(base_of(name)); },
      [&](const std::string& name) { return name.ends_with(".weight") && want.contains(base_of(name)); });
  for (const auto& [base, shape] : want) {
    const auto it = set.tensors().find(base + ".weight");
    if (it == set.tensors().end())
      throw std::runtime_error("--dense-from " + s.dense_from + " has no '" + base + ".weight' (the export's int4 " +
                               base + " is " + dims(shape) + ")");
    if (it->second.dtype != "BF16" || it->second.shape != shape)
      throw std::runtime_error("--dense-from: '" + base + ".weight' in " + s.dense_from + " is " + it->second.dtype +
                               " " + dims(it->second.shape) + ", the export's " + base + " dequantises to " +
                               dims(shape) + " (BF16 wanted)");
    if (s.dense_form == model::Q4Form::Int4) ov.rerounded.insert(base);
  }
  const char* names[3] = {"gdn", "qsa", "shared"};
  for (int g = 0; g < 3; ++g)
    if (n[g] != 0)
      ov.lines += std::format("  {:<12}{:d} linears bf16 from {}, {}\n", names[g], n[g], s.dense_from,
                              s.dense_form == model::Q4Form::Int4 ? "re-rounded to int4 g64 (round to nearest)"
                                                                  : "served bf16");
}

// The main layers' routed experts from s.experts_from (names as the export's: each replaces its namesake).
void experts(SafetensorsSet& set, const Qwen4ExpDesc& d, const Q4Sources& s, Q4Overlay& ov) {
  const QuantConfig qc = QuantConfig::parse(read_json(s.experts_from + "config.json"));
  if (qc.compressed_tensors)
    throw std::runtime_error("--experts-from reads GPTQ `.qweight` / `.scales` experts; " + s.experts_from +
                             " is compressed-tensors");
  std::map<std::string, std::vector<uint64_t>> want;   // linear -> the export's qweight shape [K/8][N]
  for (uint32_t l = 0; l < d.layers; ++l)
    for (uint32_t e = 0; e < d.experts; ++e)
      for (const char* m : kProj) {
        const std::string base = Qwen4ExpDesc::layer_prefix(l) + "mlp.experts." + std::to_string(e) + "." + m;
        const auto it = set.tensors().find(base + ".qweight");
        if (it == set.tensors().end() || it->second.shape.size() != 2)
          throw std::runtime_error("--experts-from: the export has no int4 '" + base + ".qweight' to replace");
        want[base] = it->second.shape;
      }
  const std::string main = d.prefix + "layers.";
  const auto routed = [&](const std::string& name) {
    return name.starts_with(main) && name.find(".mlp.experts.") != std::string::npos;
  };
  set.overlay(s.experts_from, routed, routed);
  bool g64 = false, g128 = false;
  for (const auto& [base, shape] : want) {
    const auto find = [&](const char* suffix) {
      const auto it = set.tensors().find(base + suffix);
      if (it == set.tensors().end())
        throw std::runtime_error("--experts-from " + s.experts_from + " has no '" + base + suffix +
                                 "' (GPTQ int4 experts: .qweight, .scales, .qzeros)");
      return it->second;
    };
    const TensorInfo qw = find(".qweight"), sc = find(".scales");
    find(".qzeros");
    const uint64_t K = shape[0] * 8, N = shape[1];
    if (qw.dtype != "I32" || qw.shape != shape)
      throw std::runtime_error("--experts-from: '" + base + ".qweight' in " + s.experts_from + " is " + qw.dtype +
                               " " + dims(qw.shape) + ", the export's is I32 " + dims(shape));
    const uint64_t rows = sc.shape.size() == 2 ? sc.shape[0] : 0;
    if (sc.dtype != "F16" || sc.shape.size() != 2 || sc.shape[1] != N || (rows * 64 != K && rows * 128 != K))
      throw std::runtime_error("--experts-from: '" + base + ".scales' in " + s.experts_from + " is " + sc.dtype + " " +
                               dims(sc.shape) + " - F16 [" + std::to_string(K / 64) + ", " + std::to_string(N) +
                               "] (g64) or [" + std::to_string(K / 128) + ", " + std::to_string(N) + "] (g128) wanted");
    (rows * 64 == K ? g64 : g128) = true;
    if (set.tensors().contains(base + ".g_idx")) ++ov.g_idx;
  }
  ov.lines += std::format("  experts     the main layers' {:d} routed expert linears GPTQ int4 {} from {}{}; the MTP "
                          "head's stay the export's\n",
                          want.size(), g64 && g128 ? "g64 and g128" : g128 ? "g128" : "g64", s.experts_from,
                          g128 ? ", regrouped exactly to g64 (each g128 scale serves both of its g64 groups)" : "");
}

}  // namespace

std::string Q4Sources::groups() const {
  std::string g;
  for (const auto& [on, name] : {std::pair{gdn, "gdn"}, std::pair{qsa, "qsa"}, std::pair{shared, "shared"}})
    if (on) g += (g.empty() ? "" : ",") + std::string(name);
  return g;
}

std::string Q4Sources::text() const {
  std::string t;
  if (!dense_from.empty())
    t += " dense-from " + dense_from + " groups " + groups() + " form " + model::q4_form_name(dense_form);
  if (!experts_from.empty()) t += " experts-from " + experts_from;
  return t;
}

void parse_dense_groups(const std::string& list, Q4Sources& s) {
  s.gdn = s.qsa = s.shared = false;
  size_t at = 0;
  do {
    const size_t comma = std::min(list.find(',', at), list.size());
    const std::string g = list.substr(at, comma - at);
    bool* flag = g == "gdn" ? &s.gdn : g == "qsa" ? &s.qsa : g == "shared" ? &s.shared : nullptr;
    if (!flag)
      throw std::runtime_error("--dense-groups: '" + g + "' is not a group - a comma list of gdn, qsa, shared");
    if (*flag) throw std::runtime_error("--dense-groups: '" + g + "' is named twice");
    *flag = true;
    at = comma + 1;
  } while (at <= list.size());
}

Q4Overlay q4_overlay(SafetensorsSet& set, const Qwen4ExpDesc& d, const Q4Sources& s) {
  Q4Overlay ov;
  const bool dense_bf16 = !s.dense_from.empty() && s.dense_form == model::Q4Form::Bf16;
  if (dense_bf16) dense(set, d, s, ov);
  ov.forms = q4_forms(set, d);
  if (!s.dense_from.empty() && !dense_bf16) dense(set, d, s, ov);
  if (!s.experts_from.empty()) experts(set, d, s, ov);
  return ov;
}

}  // namespace loader
