#pragma once
// A partial sum's rows on their way between the cards that share a copy of a model, once for every model: how a card's
// part lies in the form it crosses in (UbersMeerFiber::Form), the launches that bring its rows into that form, and the
// ones that add every card's part in rank order. Every card adds the same operands in the same order, its own part in
// the crossing form too, so the summed rows are the same bits on every card. Which rows cross is
// UbersMeerFiber::plan's, the copies are its Exchange's.
//
// A part of `rows` rows of `width` values: bf16 rows; or its int8 rows, and behind the last of them one fp32 scale a
// row and UbersMeerFiber::kI8Group columns. A landing has the same layout.
//
// The int8 form has one pair of kernels for every model (kernels/cards/prompt_int8_rows.cl); a model whose
// experts' int8 pass has a quantiser of bf16 rows this wide names it, and it packs them: the same bytes in less time. The bf16 form
// is a rounding and an add, which most models run inside a kernel of their own work around the sum: a model names the
// plain ones it has.
// A model whose own kernel packs or adds takes the layout from here (values(), scales()) and launches that kernel.
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/cards/kernels.h"
#include "l0/kernel.h"
#include "mqb/fiber/ubers_meer_fiber.h"

namespace mqb::fiber {

class UbersMeerSums {
 public:
  using Form = UbersMeerFiber::Form;
  using Rows = UbersMeerFiber::Rows;
  enum class Type { Bf16, F32 };

  // The model's plain kernels of the bf16 form, over fp32 rows: pack(from, to), a value a work item in one run over the
  // launch's rows, and add(card 0's, card 1's, sum), a row a step of its grid's y. `lanes`: their work-group.
  struct Bf16Kernels {
    std::string binary{};
    const char *pack = nullptr, *add = nullptr;
    uint32_t lanes = 128;
  };
  // `rows`: the rows a part and a landing hold. `from`, `to`: the types of a card's part before it is packed and of the
  // summed rows.
  struct Shape {
    uint32_t cards = 1, width = 0, rows = 0;
    Form form = Form::Bf16;
    Type from = Type::Bf16, to = Type::Bf16;
    Bf16Kernels bf16{};
    std::string quantiser{};   // the binary of the experts' quantiser (kernels::experts::int8_quantiser); empty: none
  };
  // The parts an add launch takes: the kernels are built for two.
  static constexpr uint32_t kParts = 2;

  explicit UbersMeerSums(Shape shape) : s_(std::move(shape)) {
    if (int8() && s_.width % 128 != 0)
      throw std::logic_error("sums between the cards: int8 rows of " + std::to_string(s_.width) +
                             " values, the kernels take whole pairs of 64 columns");
    if (!s_.quantiser.empty() && (!int8() || s_.from != Type::Bf16))
      throw std::logic_error("sums between the cards: a quantiser packs bf16 rows into int8 rows");
  }

  const Shape& shape() const { return s_; }
  bool int8() const { return s_.form == Form::Int8; }
  // The bytes of a part and of a landing, and where the scales begin in one (UbersMeerFiber::SumBuffers::scales_at).
  size_t bytes() const { return s_.rows * UbersMeerFiber::row_bytes(s_.form, s_.width); }
  size_t scales_at() const { return size_t(s_.rows) * s_.width; }
  // Row `row` of a part or a landing that begins at `part`: its values, and its scales in the int8 form.
  void* values(void* part, uint32_t row = 0) const { return at(part, size_t(row) * s_.width * (int8() ? 1 : 2)); }
  void* scales(void* part, uint32_t row = 0) const {
    return at(part, scales_at() + size_t(row) * (s_.width / UbersMeerFiber::kI8Group) * 4);
  }

  // The binary of the form's kernels.
  std::string binary() const {
    return int8() ? kernels::cards::pf_tp_i8_variant(s_.width, s_.from == Type::F32, s_.to == Type::F32) : s_.bf16.binary;
  }

  // The card's rows `r` of `from` into its part. `kernel(binary, entry)` gives an l0::Kernel&, `launch(kernel, x, y)`
  // appends it to the list. bf16 rows that cross as bf16 are the part: no launch.
  template <class Kernel, class Launch>
  void pack(Kernel&& kernel, Launch&& launch, const void* from, void* part, Rows r) const {
    if (r.count == 0 || s_.cards < 2 || (!int8() && s_.from == Type::Bf16)) return;
    const void* const own = static_cast<const std::byte*>(from) + size_t(r.first) * s_.width * size(s_.from);
    if (int8()) {
      const bool quick = !s_.quantiser.empty();
      l0::Kernel& k = kernel(quick ? s_.quantiser : binary(), quick ? "experts_prompt_int8_quant" : "cards_prompt_int8_rows_pack");
      k.group_size(kLanes);
      k.arg_ptr(0, own);
      k.arg_ptr(1, values(part, r.first));
      k.arg_ptr(2, scales(part, r.first));
      k.arg(3, r.count);
      launch(k, groups(r.count), 1u);
      return;
    }
    l0::Kernel& k = plain(kernel, s_.bf16.pack);
    k.arg_ptr(0, own);
    k.arg_ptr(1, values(part, r.first));
    launch(k, r.count * s_.width / s_.bf16.lanes, 1u);
  }

  // The rows `r` of every card's part added into `sum`. `parts`: each card's in rank order, this card's own and its
  // landings of the others'.
  template <class Kernel, class Launch>
  void add(Kernel&& kernel, Launch&& launch, std::span<void* const> parts, void* sum, Rows r) const {
    if (parts.size() != s_.cards) throw std::logic_error("sums between the cards: a sum without every card's part");
    if (r.count == 0) return;
    if (parts.size() != kParts)
      throw std::logic_error("sums between the cards: the kernels add " + std::to_string(kParts) + " cards' parts, not " +
                             std::to_string(parts.size()));
    void* const out = at(sum, size_t(r.first) * s_.width * size(s_.to));
    uint32_t arg = 0;
    if (int8()) {
      l0::Kernel& k = kernel(binary(), "cards_prompt_int8_rows_sum");
      k.group_size(kLanes);
      for (void* const p : parts) {
        k.arg_ptr(arg++, values(p, r.first));
        k.arg_ptr(arg++, scales(p, r.first));
      }
      k.arg_ptr(arg++, out);
      k.arg(arg, r.count);
      launch(k, groups(r.count), 1u);
      return;
    }
    l0::Kernel& k = plain(kernel, s_.bf16.add);
    for (void* const p : parts) k.arg_ptr(arg++, values(p, r.first));
    k.arg_ptr(arg, out);
    launch(k, s_.width / s_.bf16.lanes, r.count);
  }

 private:
  static constexpr uint32_t kLanes = 64;   // cards/prompt_int8_rows.cl's work-group: kPfTpI8Rows rows, a sub-group each
  static uint32_t groups(uint32_t rows) { return (rows + kernels::cards::kPfTpI8Rows - 1) / kernels::cards::kPfTpI8Rows; }
  static size_t size(Type t) { return t == Type::F32 ? 4 : 2; }
  static void* at(void* base, size_t bytes) { return static_cast<std::byte*>(base) + bytes; }
  template <class Kernel>
  l0::Kernel& plain(Kernel&& kernel, const char* entry) const {
    if (!entry) throw std::logic_error("sums between the cards: the model names no kernel of its own for bf16 rows");
    l0::Kernel& k = kernel(s_.bf16.binary, entry);
    k.group_size(s_.bf16.lanes);
    return k;
  }
  Shape s_;
};

}  // namespace mqb::fiber
