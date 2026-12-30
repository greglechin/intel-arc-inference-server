#include "model/qwen4/checkpoint.h"

#include <sys/stat.h>

#include <cstring>
#include <format>
#include <stdexcept>
#include <string_view>

#include "mqb/loader/safetensors.h"
#include "mqb/loader/snapshot.h"

namespace model::qwen4 {
using mqb::loader::Checkpoint, mqb::loader::MappedFile, mqb::loader::QuantConfig, mqb::loader::SafetensorsSet;

Q4Forms q4_forms(const Checkpoint& c, const Qwen4ExpDesc& d) {
  const auto& tensors = c.files().tensors();
  // the bits of GPTQ words over K inputs; 0: no such linear
  const auto bits_of = [&](const std::string& linear, uint32_t K) -> uint32_t {
    const auto it = tensors.find(linear + ".qweight");
    return it == tensors.end() || it->second.shape.size() != 2 ? 0 : uint32_t(it->second.shape[0] * 32 / K);
  };
  const auto refuse = [&](const std::string& what) { throw std::runtime_error(c.dir() + ": " + what); };
  const std::string first = Qwen4ExpDesc::layer_prefix(0) + "linear_attn.in_proj_qkv";
  Q4Forms f;
  const uint32_t bits = bits_of(first, d.hidden);
  if (bits != 4 && bits != 8) {
    if (tensors.contains(first + ".weight_packed"))
      refuse("an llm-compressor (compressed-tensors) checkpoint, which the engine does not load: " + first + " has to be GPTQ int4 or int8");
    refuse((tensors.contains(first + ".weight") ? first + " is bf16" : "has no " + first + " the engine reads" + c.files().missing(first + ".qweight")) +
           ": the engine serves the exports whose linears are GPTQ int4 or int8 (urakozz/" + q4_model_name(d) + "-W4A16-g64-AutoRound-GPTQ)");
  }
  f.bits = uint8_t(bits);
  if (!d.dense() && !f.int8()) {
    f.routed_bits.assign(d.layers, 4);
    for (uint32_t l = 0; l < d.layers; ++l)
      if (bits_of(Qwen4ExpDesc::layer_prefix(l) + "mlp.experts.0.gate_proj", d.hidden) == 3) f.routed_bits[l] = 3;
    if (!f.any_int3()) f.routed_bits.clear();
  }
  f.mtp_experts = tensors.contains("mtp.layers.0.mlp.experts.0.gate_proj.qweight") ? Q4Form::Int4 : Q4Form::Bf16;
  return f;
}

Qwen4ExpDesc checkpoint_desc(const std::string& dir, bool kv8, bool pf_int8) {
  const auto c = Checkpoint::open(mqb::loader::resolve_snapshot(dir));
  Qwen4ExpDesc d = qwen4exp_desc(c->config(), q4_forms(*c, qwen4exp_desc(c->config(), Q4Forms{})));
  d.kv8 = kv8;
  d.pf_int8 = pf_int8;
  return d;
}

// The W8A16 export (quantization_config bits 8, the quantizer repo's tools/quantize/quantize_qwen4.sh BITS=8): group
// 64, sym, no int3 rule or rotation, every extra_config entry bits 16 (left bf16) or bits 8 at g64 sym; read as
// parse's int4 form with the bits 8 entries taken out, then bits 8.
namespace {
QuantConfig check_int8_config(const common::json::Value& config) {
  using common::json::Value;
  const Value& qcv = config.at("quantization_config");
  const Value* gs = qcv.find("group_size");
  const Value* sy = qcv.find("sym");
  if (!gs || !gs->is_number() || gs->num() != 64 || !sy || !sy->is_bool() || !sy->boolean())
    throw std::runtime_error("quantization_config is bits 8 but not group_size 64 sym - this engine reads the int8 "
                             "export at g64, symmetric (the quantizer repo's tools/quantize/quantize_qwen4.sh BITS=8)");
  if (qcv.find("expert_rotation"))
    throw std::runtime_error("quantization_config.expert_rotation on a bits 8 export - the rotation belongs to the int3 "
                             "routed experts only");
  Value::Object rules;
  size_t int8 = 0;
  if (const Value* ec = qcv.find("extra_config"); ec && ec->is_object())
    for (const auto& [key, rule] : ec->obj()) {
      const Value* b = rule.is_object() ? rule.find("bits") : nullptr;
      const double mb = b && b->is_number() ? b->num() : 8;
      if (mb == 16) {
        rules.emplace(key, rule);
        continue;
      }
      const Value* rg = rule.is_object() ? rule.find("group_size") : nullptr;
      const Value* rs = rule.is_object() ? rule.find("sym") : nullptr;
      if (mb != 8 || (rg && (!rg->is_number() || rg->num() != 64)) || (rs && (!rs->is_bool() || !rs->boolean())))
        throw std::runtime_error("quantization_config.extra_config['" + key + "'] is not bits 16 nor int8 g64 sym - "
                                 "the int8 export quantises every module it packs at int8 g64 symmetric");
      ++int8;
    }
  Value::Object q = qcv.obj();
  q["bits"] = Value::make_num(4);
  q["extra_config"] = Value::make_obj(std::move(rules));
  Value::Object c = config.obj();
  c["quantization_config"] = Value::make_obj(std::move(q));
  QuantConfig out = QuantConfig::parse(Value::make_obj(std::move(c)));
  out.bits = 8;
  out.extra_int8 = int8;
  return out;
}
}  // namespace

QuantConfig check_config(const common::json::Value& config) {
  using common::json::Value;
  const Value* qcv = config.find("quantization_config");
  if (qcv && qcv->is_object())
    if (const Value* b = qcv->find("bits"); b && b->is_number() && b->num() == 8) return check_int8_config(config);
  const Value* ec = qcv && qcv->is_object() ? qcv->find("extra_config") : nullptr;
  if (!ec || !ec->is_object()) {
    if (qcv && qcv->is_object() && qcv->find("expert_rotation"))
      throw std::runtime_error("quantization_config.expert_rotation without an int3 experts rule in extra_config - the "
                               "rotation belongs to the int3 routed experts only");
    return QuantConfig::parse(config);
  }
  // The int3 rule: taken out of extra_config before parse (which implements 4 and 16), checked here.
  Value::Object rules = ec->obj();
  size_t int3 = 0;
  for (auto it = rules.begin(); it != rules.end();) {
    const Value* b = it->second.is_object() ? it->second.find("bits") : nullptr;
    if (!b || !b->is_number() || b->num() != 3) {
      ++it;
      continue;
    }
    const std::string& key = it->first;
    const Value* gs = it->second.find("group_size");
    const Value* sy = it->second.find("sym");
    if (!key.ends_with("layers.*.mlp.experts.*"))
      throw std::runtime_error("quantization_config.extra_config['" + key + "'] has bits=3 - this engine reads int3 for "
                               "the routed experts only ('<prefix>layers.*.mlp.experts.*')");
    if (!gs || !gs->is_number() || gs->num() != 64 || !sy || !sy->is_bool() || !sy->boolean())
      throw std::runtime_error("quantization_config.extra_config['" + key + "'] is int3 but not g64 sym - this engine "
                               "reads the int3 experts at group_size 64, symmetric");
    ++int3;
    it = rules.erase(it);
  }
  const Value* rot = qcv->find("expert_rotation");
  uint32_t block = 0;
  if (rot) {
    const auto field = [&](const char* k) -> std::string {
      const Value* v = rot->is_object() ? rot->find(k) : nullptr;
      if (!v) return "";
      return v->is_string() ? v->str() : v->is_number() ? std::to_string(int64_t(v->num())) : "?";
    };
    if (field("type") != "hadamard" || field("block") != "128" || field("dims") != "input" ||
        field("norm") != "orthonormal")
      throw std::runtime_error("quantization_config.expert_rotation is type '" + field("type") + "' block '" +
                               field("block") + "' dims '" + field("dims") + "' norm '" + field("norm") +
                               "' - this engine rotates by an orthonormal Hadamard-128 on the input only");
    block = 128;
  }
  if (int3 != 0 && block == 0)
    throw std::runtime_error("quantization_config.extra_config has int3 routed experts but no expert_rotation - this "
                             "engine reads int3 experts only with their Hadamard-128 input rotation");
  if (int3 == 0 && block != 0)
    throw std::runtime_error("quantization_config.expert_rotation without an int3 experts rule in extra_config - the "
                             "rotation belongs to the int3 routed experts only");
  Value::Object q = qcv->obj();
  q["extra_config"] = Value::make_obj(std::move(rules));
  Value::Object c = config.obj();
  c["quantization_config"] = Value::make_obj(std::move(q));
  QuantConfig out = QuantConfig::parse(Value::make_obj(std::move(c)));
  out.extra_int3 = int3;
  out.expert_rot_block = block;
  return out;
}

}  // namespace model::qwen4
