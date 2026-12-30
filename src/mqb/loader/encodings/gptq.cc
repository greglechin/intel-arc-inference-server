#include "mqb/loader/encodings/gptq.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "common/bf16.h"
#include "common/kv8.h"

namespace mqb::loader {

void check_align(const void* p, size_t a, const std::string& name) {
  if (reinterpret_cast<uintptr_t>(p) % a != 0)
    throw std::runtime_error("tensor '" + name + "': mmapped data is not " + std::to_string(a) +
                             "-byte aligned - cannot reinterpret_cast");
}

namespace {

// 4 hex digits, so a bad f16 is reported as the bit pattern it actually is.
std::string hex16(uint16_t v) {
  static const char* d = "0123456789ABCDEF";
  return {d[(v >> 12) & 0xF], d[(v >> 8) & 0xF], d[(v >> 4) & 0xF], d[v & 0xF]};
}

// The two-dimensional tensors this file indexes by [0]/[1]. safetensors lets a
// header declare any rank, so the rank is checked before the index rather than
// after the crash.
void check_rank2(const TensorInfo& t, const std::string& name) {
  if (t.shape.size() != 2)
    throw std::runtime_error(name + ": rank " + std::to_string(t.shape.size()) +
                             ", expected 2 (a [K/8][N] or [N][K] matrix)");
}

// bf16 -> f16 when the value survives exactly, else a throw naming where it came from.
// bf16 keeps 8 significant bits, f16 11, so a normal-range value always fits; what can
// fail is the range: above 65504, or below 2^-17 where f16's subnormals run out of bits.
uint16_t bf16_to_f16_exact(uint16_t b, const std::string& name, size_t i) {
  const float f = common::bf16_to_f32(b);
  if (!std::isfinite(f))
    throw std::runtime_error(name + "[" + std::to_string(i) + "] = 0x" + hex16(b) + ", a bf16 " +
                             (std::isnan(f) ? "NaN" : "Inf") + " - the dequant has no guard for it");
  const uint16_t h = common::kv8::f32_to_f16_rne(f);
  if (common::f16_to_f32(h) != f || std::signbit(common::f16_to_f32(h)) != std::signbit(f))
    throw std::runtime_error(name + "[" + std::to_string(i) + "] = 0x" + hex16(b) + " (bf16 " +
                             std::to_string(f) + ") is not exactly representable in f16, the "
                             "scale type the kernels read - refusing to round a scale");
  return h;
}

// One f16 word's NaN / Inf check (the dequant has no guard) and subnormal count.
void check_f16_scale(uint16_t v, const std::string& name, size_t i, size_t& subnormal) {
  const uint32_t exp = (v >> 10) & 0x1Fu, man = v & 0x3FFu;
  if (exp == 0x1Fu)
    throw std::runtime_error(name + "[" + std::to_string(i) + "] = 0x" + hex16(v) + ", an f16 " +
                             (man ? "NaN" : "Inf") + " - the dequant has no guard for it");
  if (exp == 0 && man != 0) ++subnormal;
}

// The g64 expansion of g128 scales [K/128][N]: g64 rows 2j and 2j+1 are g128 row j.
std::shared_ptr<std::vector<uint16_t>> expand_g128(const uint16_t* src, uint32_t K, uint32_t N) {
  auto e = std::make_shared<std::vector<uint16_t>>(size_t(K / 64) * N);
  for (uint32_t j = 0; j < K / 128; ++j) {
    const uint16_t* row = src + size_t(j) * N;
    std::copy_n(row, N, e->data() + size_t(2 * j) * N);
    std::copy_n(row, N, e->data() + size_t(2 * j + 1) * N);
  }
  return e;
}

// GPTQ `dynamic` "+:" rule value: exactly {bits, group_size, sym}, each equal to the top level's (`q` already holds
// the top level's bits / group_size / sym when this runs).
bool restates_top_level(const common::json::Value& v, const QuantConfig& q) {
  if (!v.is_object() || v.obj().size() != 3) return false;
  const common::json::Value *b = v.find("bits"), *g = v.find("group_size"), *s = v.find("sym");
  return b && g && s && b->is_number() && g->is_number() && s->is_bool() && b->num() == double(q.bits) &&
         g->num() == double(q.group_size) && s->boolean() == q.sym;
}

}  // namespace

QuantConfig QuantConfig::parse(const common::json::Value& config_json) {
  const common::json::Value* qcv = config_json.find("quantization_config");
  if (!qcv) throw std::runtime_error("config.json has no quantization_config");
  QuantConfig q;
  q.bits = uint32_t(qcv->at("bits").num());
  q.group_size = uint32_t(qcv->at("group_size").num());
  q.sym = qcv->at("sym").boolean();
  // `desc_act` is GPTQ's key. auto-round's `auto_round:auto_gptq` writer does
  // not emit it - it never permutes - so absence means false. Recorded as
  // inferred; assert_quant_invariants proves every shipped `g_idx` the identity.
  if (const common::json::Value* da = qcv->find("desc_act"); da && !da->is_null()) {
    q.desc_act = da->boolean();
    q.desc_act_declared = true;
  } else {
    q.desc_act = false;
    q.desc_act_declared = false;
  }
  if (const common::json::Value* qm = qcv->find("quant_method")) q.quant_method = qm->str();
  if (const common::json::Value* pf = qcv->find("packing_format")) q.packing_format = pf->str();
  // The label decides nothing about a tensor (that is `classify`), but an
  // unrecognised one means an unrecognised *packing*, and a wrong nibble order
  // is a silently wrong model. Both observed spellings are named; anything else
  // stops here with the value it found.
  if (!q.quant_method.empty() && q.quant_method != "gptq" && q.quant_method != "auto-round")
    throw std::runtime_error("quantization_config.quant_method '" + q.quant_method +
                             "': the engine loads GPTQ int4 in groups of 64 or 128, symmetric ('gptq' or 'auto-round')");
  if (!q.packing_format.empty() && q.packing_format != "auto_round:auto_gptq")
    throw std::runtime_error("quantization_config.packing_format '" + q.packing_format +
                             "' is not 'auto_round:auto_gptq' - the qweight[K/8][N] nibble order "
                             "this loader repacks is that format's");
  if (const common::json::Value* dyn = qcv->find("dynamic")) {
    for (const auto& [rule, val] : dyn->obj()) {
      if (rule.rfind("-:", 0) == 0) {
        ++q.dynamic_rule_count;
        continue;
      }
      // a "+:" rule that is exactly a restatement of the top level changes nothing (AutoRound's GPTQ g128 writer
      // can emit one). Exactly {bits, group_size, sym}, each equal - anything else is the
      // broken-MTP-config pattern (a "+:" rule that CHANGES a module's quantisation) and stays refused.
      if (rule.rfind("+:", 0) == 0 && restates_top_level(val, q)) {
        ++q.dynamic_restating;
        continue;
      }
      throw std::runtime_error(
          "quantization_config.dynamic has a non-exclusion rule '" + rule +
          "' - this is the broken-MTP-config pattern; fix the checkpoint" +
          (rule.rfind("+:", 0) == 0 ? " (a \"+:\" rule is accepted only as an exact restatement of the top level: "
                                      "exactly bits, group_size and sym, each equal to it)"
                                    : ""));
    }
  }
  // auto-round's `extra_config` replaces `dynamic`: a per-module object, not a
  // regex list, so it can be read exactly instead of approximately. `bits: 16`
  // is an exclusion; `bits: 4` is a module the quantiser claims it packed, and
  // for those the group size and symmetry MUST be one the loader implements -
  // g64, or g128 expanded to g64 at load - since an asymmetric module or any
  // other group would dequantise wrong with no other warning. The
  // `+:` hazard `dynamic` guards against has no analogue here: a claim that a
  // module is packed is checked against the shipped tensors by
  // `LinearSrc::classify` at every load site.
  if (const common::json::Value* ec = qcv->find("extra_config")) {
    for (const auto& [module, rule] : ec->obj()) {
      if (!rule.is_object())
        throw std::runtime_error("quantization_config.extra_config['" + module +
                                 "'] is not an object - this loader reads auto-round's per-module "
                                 "form {bits, group_size, sym, ...}");
      const common::json::Value* b = rule.find("bits");
      const uint32_t mb = b ? uint32_t(b->num()) : q.bits;
      if (mb == 16) {
        ++q.extra_excluded;
        continue;
      }
      if (mb != 4)
        throw std::runtime_error("quantization_config.extra_config['" + module + "'] has bits=" +
                                 std::to_string(mb) + " - this loader implements 4 (packed) and "
                                 "16 (left in fp) only");
      const common::json::Value* gs = rule.find("group_size");
      const common::json::Value* sy = rule.find("sym");
      const uint32_t mg = gs ? uint32_t(gs->num()) : q.group_size;
      const bool ms = sy ? sy->boolean() : q.sym;
      if ((mg != 64 && mg != 128) || !ms)
        throw std::runtime_error("quantization_config.extra_config['" + module +
                                 "'] is int4 g" + std::to_string(mg) + " sym=" +
                                 (ms ? "true" : "false") +
                                 ", but the loader implements g64 and g128 symmetric only");
      ++q.extra_quantised;
    }
  }
  if (q.bits != 4 || (q.group_size != 64 && q.group_size != 128) || !q.sym || q.desc_act)
    throw std::runtime_error("unsupported quantization: need int4 g64 or g128 sym desc_act=false, got bits=" +
                             std::to_string(q.bits) + " g=" + std::to_string(q.group_size) +
                             " sym=" + (q.sym ? "true" : "false") +
                             " desc_act=" + (q.desc_act ? "true" : "false"));
  return q;
}

LinearSrc LinearSrc::classify(const SafetensorsSet& set, const std::string& prefix, uint32_t bits) {
  const auto& ts = set.tensors();
  if (bits != 4 && bits != 8) throw std::invalid_argument("LinearSrc::classify: bits " + std::to_string(bits));
  auto qw = ts.find(prefix + ".qweight");
  if (qw != ts.end()) {
    auto sc = ts.find(prefix + ".scales");
    if (sc == ts.end()) throw std::runtime_error(prefix + ": qweight without scales");
    if (qw->second.dtype != "I32") throw std::runtime_error(prefix + ".qweight dtype " + qw->second.dtype);
    // F16 (every checkpoint we have) or BF16 (converted exactly or refused, below).
    const bool bf16_scales = sc->second.dtype == "BF16";
    if (sc->second.dtype != "F16" && !bf16_scales)
      throw std::runtime_error(prefix + ".scales dtype " + sc->second.dtype);
    check_rank2(qw->second, prefix + ".qweight");
    check_rank2(sc->second, prefix + ".scales");
    LinearSrc s;
    s.kind = WKind::Int4;
    s.bits = bits;
    s.K = uint32_t(qw->second.shape[0]) * (32 / bits);
    s.N = uint32_t(qw->second.shape[1]);
    // The scales' row count names the group: K/64 rows is g64, K/128 rows is
    // g128 (the two never coincide for K > 0). Anything else is refused.
    const uint64_t rows = sc->second.shape[0];
    if (s.K % 64 != 0 || sc->second.shape[1] != s.N ||
        (rows != s.K / 64 && !(s.K % 128 == 0 && rows == s.K / 128)))
      throw std::runtime_error(prefix + ".scales shape [" + std::to_string(rows) + "][" +
                               std::to_string(sc->second.shape[1]) + "] matches neither g64 [" +
                               std::to_string(s.K / 64) + "] nor g128 [" +
                               std::to_string(s.K / 128) + "] rows of N=" + std::to_string(s.N));
    check_align(set.data(qw->second), alignof(uint32_t), prefix + ".qweight");
    check_align(set.data(sc->second), alignof(uint16_t), prefix + ".scales");
    s.qweight = reinterpret_cast<const uint32_t*>(set.data(qw->second));
    s.scales = reinterpret_cast<const uint16_t*>(set.data(sc->second));
    if (bf16_scales) {
      // BF16 scales: each value to f16 exactly or a throw naming the tensor and the element
      // (the sign survives: bf16_to_f16_exact compares the sign bit too). The converted copy is the scales the
      // kernels read, owned by the LinearSrc like the g128 expansion.
      const size_t n = size_t(rows) * s.N;
      auto h = std::make_shared<std::vector<uint16_t>>(n);
      for (size_t i = 0; i < n; ++i) (*h)[i] = bf16_to_f16_exact(s.scales[i], prefix + ".scales", i);
      s.scales = h->data();
      s.expanded_scales = std::move(h);
    }
    if (rows != s.K / 64) {
      // g128 onto the g64 kernels: g64 rows 2j and 2j+1 are g128 row j. Every
      // weight keeps its own scale, so the dequant is exact.
      auto e = expand_g128(s.scales, s.K, s.N);
      s.group = 128;
      s.scales = e->data();
      s.expanded_scales = std::move(e);
    }
    s.name = prefix;
    return s;
  }
  auto w = ts.find(prefix + ".weight");
  if (w != ts.end()) {
    if (w->second.dtype != "BF16") throw std::runtime_error(prefix + ".weight dtype " + w->second.dtype);
    check_rank2(w->second, prefix + ".weight");
    LinearSrc s;
    s.kind = WKind::Bf16;
    s.N = uint32_t(w->second.shape[0]);
    s.K = uint32_t(w->second.shape[1]);
    check_align(set.data(w->second), alignof(uint16_t), prefix + ".weight");
    s.weight = reinterpret_cast<const uint16_t*>(set.data(w->second));
    s.name = prefix;
    return s;
  }
  throw std::runtime_error("no qweight or weight for linear '" + prefix + "'");
}

QuantScan assert_quant_invariants(const SafetensorsSet& set) {
  QuantScan scan;
  for (const auto& [name, t] : set.tensors()) {
    if (name.size() > 7 && name.compare(name.size() - 7, 7, ".qzeros") == 0) {
      check_align(set.data(t), alignof(uint32_t), name);
      const uint32_t* p = reinterpret_cast<const uint32_t*>(set.data(t));
      size_t n = set.bytes(t) / 4;
      // int3 (a 3-bit GPTQ stream, each row of [K/g][N x 3 / 32] its N zeros 3 = the sym zero-point 4 stored minus
      // one): three words repeating from each row's start.
      static constexpr uint32_t kZero3[3] = {0xDB6DB6DBu, 0xB6DB6DB6u, 0x6DB6DB6Du};
      const size_t row = t.shape.size() == 2 ? size_t(t.shape[1]) : 0;
      const bool int3 = n != 0 && p[0] == kZero3[0] && row % 3 == 0;
      // int8 (the W8A16 export): four zeros 127 = the sym zero-point 128 stored minus one, a word.
      const bool int8 = n != 0 && p[0] == 0x7F7F7F7Fu;
      for (size_t i = 0; i < n; ++i)
        if (int3 ? p[i] != kZero3[(i % row) % 3] : int8 ? p[i] != 0x7F7F7F7Fu : p[i] != 0x77777777u)
          throw std::runtime_error(name + "[" + std::to_string(i) + "] = " + std::to_string(p[i]) +
                                   (int3   ? ", expected the int3 sym zero-point 4 stream (0xDB6DB6DB, 0xB6DB6DB6, "
                                             "0x6DB6DB6D)"
                                    : int8 ? ", expected 0x7F7F7F7F (int8 sym zero-point 128)"
                                           : ", expected 0x77777777 (sym zero-point 8)"));
    } else if (name.size() > 6 && name.compare(name.size() - 6, 6, ".g_idx") == 0) {
      ++scan.g_idx_tensors;
      check_align(set.data(t), alignof(int32_t), name);
      const int32_t* p = reinterpret_cast<const int32_t*>(set.data(t));
      size_t n = set.bytes(t) / 4;
      // The group comes from the module's own .scales rows (K = n entries
      // here), the same rule `classify` dequantises by, so a g_idx that agrees
      // with a different group than its scales is caught.
      size_t group = 64;
      const auto sc = set.tensors().find(name.substr(0, name.size() - 6) + ".scales");
      if (sc != set.tensors().end() && !sc->second.shape.empty() && sc->second.shape[0] != 0 &&
          n % sc->second.shape[0] == 0)
        group = n / sc->second.shape[0];
      for (size_t i = 0; i < n; ++i)
        if (p[i] != int32_t(i / group))
          throw std::runtime_error(name + "[" + std::to_string(i) + "] = " +
                                   std::to_string(p[i]) + ", expected identity k/" +
                                   std::to_string(group));
    } else if (name.size() > 7 && name.compare(name.size() - 7, 7, ".scales") == 0) {
      // The dequant is scale * (q - 8) with no guard, so a NaN/Inf scale
      // poisons a whole group of 64 weights and there is nowhere downstream
      // that would notice. 0.76 GB of f16, ~0.3 s - cheaper than finding it in
      // a logit. Subnormals are counted, not rejected: they occur in this
      // checkpoint (0x00A8 in layers.10.linear_attn.in_proj_qkv.scales, and
      // more) and they are perfectly meaningful f16 values.
      check_align(set.data(t), alignof(uint16_t), name);
      const uint16_t* p = reinterpret_cast<const uint16_t*>(set.data(t));
      size_t n = set.bytes(t) / 2;
      if (t.dtype == "BF16") {
        // a BF16 scale must survive the exact conversion classify does (or the load throws);
        // the same NaN / Inf / subnormal accounting as the f16 words.
        scan.gptq_bf16_scales = true;
        for (size_t i = 0; i < n; ++i)
          check_f16_scale(bf16_to_f16_exact(p[i], name, i), name, i, scan.subnormal_scales);
        continue;
      }
      for (size_t i = 0; i < n; ++i) {
        const uint32_t exp = (p[i] >> 10) & 0x1Fu, man = p[i] & 0x3FFu;
        if (exp == 0x1Fu)
          throw std::runtime_error(name + "[" + std::to_string(i) + "] = 0x" +
                                   hex16(p[i]) + ", an f16 " + (man ? "NaN" : "Inf") +
                                   " - the dequant has no guard for it");
        if (exp == 0 && man != 0) ++scan.subnormal_scales;
      }
    }
  }
  return scan;
}

}  // namespace mqb::loader
