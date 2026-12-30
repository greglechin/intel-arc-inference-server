#include "mqb/loader/table.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <stdexcept>
#include <utility>

#include "common/enum_reflect.h"
#include "common/word_sum.h"
#include "mqb/loader/forms/int8_rows.h"

namespace mqb::loader {
namespace {

bool matches(std::string_view pattern, std::string_view name) {   // '*': any text
  const size_t star = pattern.find('*');
  if (star == std::string_view::npos) return pattern == name;
  if (!name.starts_with(pattern.substr(0, star))) return false;
  const std::string_view rest = pattern.substr(star + 1);
  if (rest.empty()) return true;
  for (size_t at = star; at <= name.size(); ++at)
    if (matches(rest, name.substr(at))) return true;
  return false;
}
std::string with(std::string text, std::string_view mark, uint32_t number) {
  for (size_t at; (at = text.find(mark)) != std::string::npos;) text.replace(at, mark.size(), std::to_string(number));
  return text;
}
// "a.b|c|d" -> a.b, a.c, a.d
std::vector<std::string> parts_of(std::string_view from) {
  std::vector<std::string> out;
  for (size_t at = 0; at <= from.size();) {
    const size_t end = std::min(from.find('|', at), from.size());
    std::string one(from.substr(at, end - at));
    if (!out.empty()) one = out[0].substr(0, out[0].rfind('.') + 1) + one;
    out.push_back(std::move(one));
    at = end + 1;
  }
  return out;
}
std::string shape_text(const TensorInfo& t) {
  std::string s = t.dtype + " [";
  for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? ", " : "") + std::to_string(t.shape[i]);
  return s + "]";
}
uint32_t bytes_of(std::string_view dtype) {
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "BF16" || dtype == "F16") return 2;
  if (dtype == "I64" || dtype == "F64") return 8;
  return 1;
}
struct FpDtypes {
  std::string_view codes, scales;
};
FpDtypes fp_dtypes(common::ExpertFpFormat fp) {
  switch (fp) {
    case common::ExpertFpFormat::Nvfp4: return {"U8", "F8_E4M3"};
    case common::ExpertFpFormat::Mxfp8: return {"F8_E4M3", "U8"};
    case common::ExpertFpFormat::Mxfp4: return {"U8", "U8"};
  }
  return {};
}
size_t up(size_t bytes, size_t align) { return (bytes + align - 1) / align * align; }

}  // namespace

std::string Fill::key() const {
  std::string s = std::format("{} items {}", name, items);
  if (of) return s + " coarse of " + of->name + " v1\n";
  if (!packer) return s + " made\n";
  return s + std::format(" {} {} {} v{} bits {} {} fp {} K {}+{} N {} rows {:016x}\n", common::enum_name(way.in),
                         common::enum_name(way.making), common::enum_name(way.out), packer->version, way.bits, way.dtype,
                         int(way.fp), k0, K, rows.size(), common::word_sum(rows.data(), rows.size() * sizeof(Row)));
}

Table::Table(std::shared_ptr<const Checkpoint> checkpoint, Share share) : checkpoint_(std::move(checkpoint)), share_(share) {
  if (checkpoint_)
    for (const auto& [name, t] : checkpoint_->files().tensors()) names_.emplace(name, std::pair(name, &t));
}

void Table::refuse(const std::string& what) const { throw std::runtime_error(checkpoint_->dir() + ": " + what); }

void Table::rename(const std::function<std::string(std::string_view)>& canon) {
  decltype(names_) out;
  for (auto& [name, of] : names_) {
    const std::string to = canon(name);
    if (const auto [it, fresh] = out.emplace(to, of); !fresh)
      refuse("holds " + it->second.first + " and " + of.first + ", two names of one tensor");
  }
  names_ = std::move(out);
}

void Table::skip(std::string pattern, std::string why) { skipped_.emplace(std::move(pattern), Skipped{std::move(why)}); }

const TensorInfo* Table::find(const std::string& name) {
  const auto it = names_.find(name);
  if (it == names_.end()) return nullptr;
  taken_.insert(name);
  return it->second.second;
}
const TensorInfo& Table::need(const std::string& name) {
  if (const TensorInfo* t = find(name)) return *t;
  refuse("has no tensor " + name + checkpoint_->files().missing(name));
}

bool Table::has(const Way& way, const std::string& base, uint32_t K) const {
  if (!checkpoint_) return true;
  const auto tensor = [&](const std::string& name) -> const TensorInfo* {
    const auto it = names_.find(name);
    return it == names_.end() ? nullptr : it->second.second;
  };
  switch (way.in) {
    case Encoding::Plain: {
      const TensorInfo* t = tensor(base);
      if (!t) t = tensor(base + ".weight");
      return t && t->dtype == way.dtype;
    }
    case Encoding::Gptq: {
      const TensorInfo* t = tensor(base + ".qweight");
      return t && t->shape.size() == 2 && t->shape[0] * 32 == uint64_t(K) * way.bits;
    }
    case Encoding::Fq4: return tensor(base + ".weight_packed") && tensor(base + ".weight_offset");
    case Encoding::ExpertFp: {
      const TensorInfo *t = tensor(base), *scale = tensor(base + "_scale");
      const auto [codes, scales] = fp_dtypes(way.fp);
      return t && t->dtype == codes && scale && scale->dtype == scales;
    }
    case Encoding::Qscale: return tensor(base + ".weight") && tensor(base + ".qscale_weight");
  }
  return false;
}

// One part's tensors, held to the line's type and shape. `items` > 1: the items lie along the tensors' first dimension.
Fill::Part Table::part(const Way& way, const std::string& base, uint32_t K, uint32_t N, uint32_t items) {
  Fill::Part p;
  p.shape.K = K;
  p.shape.N = N;
  p.shape.elem = bytes_of(way.dtype);
  if (!checkpoint_) return p;
  const auto held = [&](const std::string& name, std::string_view dtype, std::vector<uint64_t> shape) {
    const TensorInfo& t = need(name);
    if (items > 1) shape.insert(shape.begin(), items);
    if (t.dtype != dtype || t.shape != shape) {
      const TensorInfo want{std::string(dtype), std::move(shape)};
      refuse(name + " is " + shape_text(t) + ", not " + shape_text(want));
    }
    return &t;
  };
  switch (way.in) {
    case Encoding::Plain: {
      const std::string name = names_.contains(base) ? base : base + ".weight";
      const TensorInfo& t = need(name);
      uint64_t n = 1;
      for (const uint64_t d : t.shape) n *= d;
      const uint64_t want = uint64_t(K) * N * items;
      const bool turned = t.shape.size() == 2 && items == 1 && K > 1 && N > 1 && (t.shape[0] != N || t.shape[1] != K);
      if (t.dtype != way.dtype || n != want || turned)
        refuse(name + " is " + shape_text(t) + ", not " + std::string(way.dtype) + std::format(" [{}, {}]", uint64_t(N) * items, K));
      p.tensor[0] = &t;
      break;
    }
    case Encoding::Gptq: {
      p.tensor[0] = held(base + ".qweight", "I32", {K * uint64_t(way.bits) / 32, N});
      const TensorInfo& scales = need(base + ".scales");
      if (K % 64 != 0 || scales.dtype != "F16" || scales.shape.size() != 2 || scales.shape[1] != N ||
          (scales.shape[0] != K / 64 && (K % 128 != 0 || scales.shape[0] != K / 128)))
        refuse(base + ".scales is " + shape_text(scales) + std::format(", not F16 of 64 or 128 inputs a scale, {} by {}", K, N));
      p.tensor[1] = &scales;
      p.shape.group = uint32_t(K / scales.shape[0]);
      find(base + ".qzeros"), find(base + ".g_idx");   // read by the check of every load (assert_quant_invariants)
      break;
    }
    case Encoding::Fq4:
      p.tensor[0] = held(base + ".weight_packed", "U8", {N, K / 2});
      p.tensor[1] = held(base + ".weight_scale", "F16", {N, K / 256});
      p.tensor[2] = held(base + ".weight_offset", "F16", {N, K / 256});
      break;
    case Encoding::ExpertFp: {
      const auto [codes, scales] = fp_dtypes(way.fp);
      p.tensor[0] = held(base, codes, {N, K * common::expert_fp_code_bits(way.fp) / 8});
      p.tensor[1] = held(base + "_scale", scales, {N, K / common::expert_fp_group(way.fp)});
      if (way.fp == common::ExpertFpFormat::Nvfp4) {
        p.tensor[2] = held(base + "_amax", "F32", {});
        const TensorInfo& of = need(base + "_outer_scale_denominator");
        if (of.dtype != "F32" || of.shape != std::vector<uint64_t>{1}) refuse(base + "_outer_scale_denominator is no F32 [1]");
        std::memcpy(&p.shape.outer, checkpoint_->files().data(of), 4);
      }
      break;
    }
    case Encoding::Qscale:
      p.tensor[0] = held(base + ".weight", "BF16", {N, K});
      p.tensor[1] = held(base + ".qscale_weight", "F32", {N, K / 32});
      break;
  }
  return p;
}

void Table::put(Ask a) {
  if (a.of) {
    const auto it = std::ranges::find(fills_, a.of, &Fill::slot);
    if (it == fills_.end() || it->way.out != Form::Int8Rows) throw std::logic_error("a line made of a slot that holds no int8 rows");
    it->kept = true;
    Fill f;
    f.of = &*it;
    f.name = it->name + " in 2 bits";
    f.K = it->K;
    f.rows = it->rows;
    f.way = {.in = Encoding::Plain, .out = Form::Coarse2};
    f.bytes = {coarse_bytes(f.K, f.N())};
    place(f, a);
    fills_.push_back(std::move(f));
    return;
  }
  Fill f;
  f.name = with(std::string(a.from), "{l}", a.number);
  std::vector<std::string> parts = a.from.empty() ? std::vector<std::string>{} : parts_of(f.name);
  if (a.made) {
    if (f.name.empty()) f.name = std::format("made {}", fills_.size());
    parts.insert(parts.end(), a.reads.begin(), a.reads.end());
    std::map<std::string, std::string, std::less<>> files;
    for (const std::string& p : parts) {
      computed_from_.insert(p);
      if (checkpoint_) f.reads.push_back(&need(p));
      files.emplace(p, checkpoint_ ? names_.find(p)->second.first : p);
    }
    f.made = [made = std::move(a.made), line = f.name, files = std::move(files), checkpoint = checkpoint_](std::span<std::byte> to) {
      made(Named(line, files, checkpoint), to);
    };
    f.way = a.ways.empty() ? Way{.in = Encoding::Plain, .out = Form::Raw} : a.ways[0];
    f.K = a.dims.K;
    f.bytes = {a.made_bytes};
    f.rows.assign(a.dims.N[0], {0, 0});
    place(f, a);
    fills_.push_back(std::move(f));
    return;
  }

  // what the file has
  const Dims& d = a.dims;
  const std::string first = with(parts.at(0), "{e}", 0);
  const Way* way = nullptr;
  for (const Way& w : a.ways)
    if (!way && has(w, first, d.K)) way = &w;
  if (!way) {
    std::string takes;
    for (const Way& w : a.ways)
      takes += (takes.empty() ? "" : " or ") + std::string(w.in == Encoding::Gptq       ? std::format("GPTQ int{}", w.bits)
                                                           : w.in == Encoding::Plain    ? std::string(w.dtype)
                                                           : w.in == Encoding::Fq4      ? "packed fractional int4"
                                                           : w.in == Encoding::Qscale   ? "bf16 with FP8 scales"
                                                                                        : fp_name(w.fp));
    if (names_.contains(first + ".weight_packed") && !names_.contains(first + ".weight_offset"))
      refuse("an llm-compressor (compressed-tensors) checkpoint, which the engine does not load: " + first + " has to be " + takes);
    refuse("has no " + first + " the engine reads (" + takes + ")" + checkpoint_->files().missing(first + ".weight"));
  }
  f.way = *way;
  f.packer = &packer_of(*way);
  f.items = d.items;
  const bool each = f.name.find("{e}") != std::string::npos;
  const bool pairs = a.fuse == Fuse::Pairs16;
  f.parts_each = uint32_t(parts.size()) * (pairs ? 2 : 1);
  f.parts.reserve(size_t(f.items) * f.parts_each);
  std::vector<Fill::Part> of_all;
  for (uint32_t e = 0; e < f.items; ++e)
    for (size_t p = 0; p < parts.size(); ++p) {
      const uint32_t N = d.N[p];
      if (each || e == 0) of_all.push_back(part(*way, each ? with(parts[p], "{e}", e) : parts[p], d.K, N, each ? 1 : d.items));
      Fill::Part one = of_all[each ? of_all.size() - 1 : p];
      if (!each)
        for (size_t i = 0; i < 3; ++i)
          if (one.tensor[i]) one.at[i] = checkpoint_->files().bytes(*one.tensor[i]) / d.items * e;
      if (!pairs) {
        f.parts.push_back(one);
        continue;
      }
      // rows in turns of one: two parts, each every other row
      one.shape.step = 2;
      f.parts.push_back(one);
      for (size_t i = 0; i < 2; ++i)
        if (one.tensor[i]) one.at[i] += checkpoint_->files().bytes(*one.tensor[i]) / (each ? 1 : d.items) / N;
      f.parts.push_back(one);
    }

  // this card's rows and inputs
  std::vector<uint32_t> N;   // each part's
  for (size_t p = 0; p < parts.size(); ++p)
    for (uint32_t half = 0; half < (pairs ? 2u : 1u); ++half) N.push_back(pairs ? d.N[p] / 2 : d.N[p]);
  f.K = d.K;
  uint32_t pad_to = d.pad_to;
  if (a.cut) {
    for (const Cut::Run& r : a.cut->outputs)
      for (uint32_t i = 0; i < r.n; ++i) f.rows.push_back({r.part, r.first + i});
    pad_to = a.cut->pad_to;
    if (a.cut->k1) f.k0 = a.cut->k0, f.K = a.cut->k1 - a.cut->k0;
  } else {
    const uint32_t cards = a.split == Split::Outputs ? share_.cards : 1, rank = a.split == Split::Outputs ? share_.rank : 0;
    for (const uint32_t n : N)
      if (n % cards != 0) refuse(std::format("{}: {} outputs are not {} cards' shares", f.name, n, cards));
    if (a.fuse == Fuse::Concat) {
      for (uint32_t p = 0; p < N.size(); ++p)
        for (uint32_t i = 0; i < N[p] / cards; ++i) f.rows.push_back({p, rank * (N[p] / cards) + i});
    } else {
      const uint32_t n = N[0] / cards;
      if (N.size() != 2 || N[1] != N[0] || n % 16 != 0) refuse(f.name + ": two parts of whole 16s lie in turns, and these are not");
      for (uint32_t at = 0; at < n; at += 16)
        for (uint32_t p = 0; p < 2; ++p)
          for (uint32_t i = 0; i < 16; ++i) f.rows.push_back({p, rank * n + at + i});
    }
    if (a.split == Split::Inputs) {
      if (f.K % share_.cards != 0) refuse(std::format("{}: {} inputs are not {} cards' shares", f.name, f.K, share_.cards));
      f.K /= share_.cards;
      f.k0 = share_.rank * f.K;
    }
  }
  if (d.pad_k != 0) {
    if (way->out != Form::Bf16Turned || f.K != d.K) throw std::logic_error(f.name + ": zero inputs lie behind a whole turned linear's only");
    f.K = d.pad_k;
  }
  while (f.rows.size() < pad_to) f.rows.push_back({Row::kZero, 0});
  const uint32_t k_step = way->out == Form::Int8Rows && int8_k_major(f.N()) ? 16 * kInt8HeadKBlock : f.packer->k_step;
  if (f.K % k_step != 0 || f.k0 % k_step != 0 || f.N() % f.packer->n_step != 0)
    refuse(std::format("{}: a card's part of {} inputs and {} outputs is no whole unit of {}", f.name, f.K, f.N(),
                       common::enum_name(way->out)));
  f.bytes = f.packer->bytes(f.way, f.K, f.N(), f.parts[0].shape.elem);
  place(f, a);
  fills_.push_back(std::move(f));
}

// Its planes behind what the slot already holds, or the slot's own.
void Table::place(Fill& f, const Ask& a) {
  f.slot = a.slot;
  for (uint32_t e = 0; e < f.items; ++e)
    (a.residence && !a.residence->here(a.number, e) ? f.off_card : f.on_card).push_back(e);
  Slot& s = *a.slot;
  const bool fresh = std::ranges::find(slots_, &s) == slots_.end();
  if (!fresh && !a.behind) throw std::logic_error(f.name + ": its slot has a line already");
  if (fresh) {
    slots_.push_back(&s);
    s.way = f.way;
    s.K = f.K;
    s.N = f.N();
    s.place = a.place;
    for (size_t p = 0; p < 3; ++p) s.plane[p].bytes = f.bytes[p] * f.on_card.size();
  } else {
    if (Fill& first = *std::ranges::find(fills_, &s, &Fill::slot); !first.stacked) {   // now one of several
      first.stacked = true;
      size_t end = 0;
      for (size_t p = 0; p < 3; ++p) {
        first.at[p] = end;
        end = up(end + std::exchange(s.plane[p].bytes, 0), a.align);
      }
      s.plane[0].bytes = end;
    }
    f.stacked = true;
    size_t& end = s.plane[0].bytes;
    for (size_t p = 0; p < 3; ++p) {
      f.at[p] = end;
      end = up(end + f.bytes[p] * f.on_card.size(), a.align);
    }
  }
  if (!a.aside) return;
  if (f.bytes[1] != 0) throw std::logic_error(f.name + ": items in host memory have one plane");
  f.aside = a.aside;
  if (std::ranges::find(slots_, a.aside) == slots_.end()) {
    slots_.push_back(a.aside);
    a.aside->place = Place::Host;
    a.aside->way = f.way;
    a.aside->plane[0].bytes = 0;
  }
  f.aside_at[0] = std::exchange(a.aside->plane[0].bytes, a.aside->plane[0].bytes + f.bytes[0] * f.off_card.size());
}

const uint8_t* Named::tensor(std::string_view name, std::string_view dtype, uint64_t elements) const {
  const auto it = files_.find(name);
  if (it == files_.end()) throw std::logic_error(std::format("{} reads {}, which its line does not name", line_, name));
  if (checkpoint_) return checkpoint_->tensor(it->second, dtype, elements);
  zeros_.emplace_back(std::calloc(elements, bytes_of(dtype)), &std::free);
  return static_cast<const uint8_t*>(zeros_.back().get());
}

void Table::close() {
  for (const auto& [pattern, s] : skipped_)
    for (const std::string& name : computed_from_)
      if (matches(pattern, name)) throw std::logic_error(std::format("{} is skipped ({}), and a computed weight reads it", name, s.why));
  std::string left;
  size_t n = 0;
  for (auto& [pattern, s] : skipped_) s.tensors = 0;
  for (const auto& [name, of] : names_) {
    if (taken_.contains(name)) continue;
    const auto s = std::ranges::find_if(skipped_, [&](const auto& one) { return matches(one.first, name); });
    if (s != skipped_.end()) ++s->second.tensors;
    else if (n++ < 5) left += (left.empty() ? "" : ", ") + of.first;
  }
  if (n != 0)
    refuse(std::format("holds {} tensor{} the engine does not know: {}{}", n, n == 1 ? "" : "s", left, n > 5 ? ", ..." : ""));
  if (closed) closed(*this);
}

size_t Table::bytes(Place place) const {
  size_t n = 0;
  for (const Slot* s : slots_)
    if (s->place == place) n += s->bytes();
  return n;
}

std::map<std::string, Table::Placed> Table::places() const {
  std::map<std::string, Placed> out;
  for (const Fill& f : fills_) {
    auto* const base = f.slot->as<uint8_t>() + f.at[0];
    void* const scales = f.bytes[1] == 0 ? nullptr : f.stacked ? f.slot->as<uint8_t>() + f.at[1] : f.slot->scales();
    out.emplace(f.name.substr(0, f.name.find('|')), Placed{base, scales, f.plane_bytes() * f.on_card.size(), f.K, f.N(), f.way});
  }
  return out;
}

}  // namespace mqb::loader
