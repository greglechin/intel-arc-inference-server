// The rows of a partial sum between the cards of a copy (mqb/fiber/ubers_meer_sums.h) on the driver that is not there,
// with cards/prompt_int8_rows.cl's two kernels and the plain bf16 ones in host code: no card.
//   - two cards: each packs its rows, the parts cross, both cards add the rows they read: the summed rows are the same
//     bits on both cards and the sum of the parts; a row no launch names stays as it was; the launches' groups
//   - both forms, fp32 and bf16 rows on either side, runs of rows that are no multiple of a work-group's
//   - one card: no part, no launch. Four cards: the same layout and packs, and an add of four parts is refused
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/cards/kernels.h"
#include "kernels/residual/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/null_kernels.h"
#include "l0/ze_null.h"
#include "mqb/blocks/kernel_set.h"
#include "mqb/fiber/ubers_meer_sums.h"

namespace {
using mqb::fiber::UbersMeerSums;
using Rows = UbersMeerSums::Rows;
using Form = UbersMeerSums::Form;
using Type = UbersMeerSums::Type;
constexpr uint32_t kRows = 32, kWidest = 2560;   // a part's

uint16_t bf16(float v) {   // to the nearest, ties to even
  const uint32_t u = std::bit_cast<uint32_t>(v);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
float f32(uint16_t v) { return std::bit_cast<float>(uint32_t(v) << 16); }

template <class T>
std::vector<T> get(const void* p, size_t n) {
  std::vector<T> v(n);
  ze_null::read(p, v.data(), n * sizeof(T));
  return v;
}
template <class T>
void put(void* p, const std::vector<T>& v) {
  ze_null::write(p, v.data(), v.size() * sizeof(T));
}
std::vector<float> values(const void* p, size_t n, Type t) {
  if (t == Type::F32) return get<float>(p, n);
  std::vector<float> v;
  for (const uint16_t w : get<uint16_t>(p, n)) v.push_back(f32(w));
  return v;
}
void put_values(void* p, const std::vector<float>& v, Type t) {
  if (t == Type::F32) return put(p, v);
  std::vector<uint16_t> w;
  for (const float x : v) w.push_back(bf16(x));
  put(p, w);
}

// The kernels in host code, at the width and the types the test runs.
UbersMeerSums::Shape now;
void host_kernels() {
  for (const char* entry : {"cards_prompt_int8_rows_pack", "experts_prompt_int8_quant"})   // the same bytes
    ze_null::kernel(entry, [](const ze_null::Launch& l) {
      const uint32_t rows = l.value<uint32_t>(3);
      CHECK_EQ(l.groups[0], (rows + 3) / 4);
      const std::vector<float> x = values(l.ptr(0), size_t(rows) * now.width, now.from);
      std::vector<int8_t> q(x.size());
      std::vector<float> s(x.size() / 64);
      for (size_t g = 0; g < s.size(); ++g) {
        float m = 0;
        for (size_t i = 0; i < 64; ++i) m = std::max(m, std::fabs(x[g * 64 + i]));
        const float inv = m > 0 ? 127.0f / m : 0.0f;
        for (size_t i = 0; i < 64; ++i) q[g * 64 + i] = int8_t(std::nearbyint(x[g * 64 + i] * inv));
        s[g] = m / 127.0f;
      }
      put(l.ptr(1), q), put(l.ptr(2), s);
      return true;
    });
  ze_null::kernel("cards_prompt_int8_rows_sum", [](const ze_null::Launch& l) {
    const uint32_t rows = l.value<uint32_t>(5);
    CHECK_EQ(l.groups[0], (rows + 3) / 4);
    const size_t n = size_t(rows) * now.width;
    const auto a = get<int8_t>(l.ptr(0), n), b = get<int8_t>(l.ptr(2), n);
    const auto sa = get<float>(l.ptr(1), n / 64), sb = get<float>(l.ptr(3), n / 64);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = float(a[i]) * sa[i / 64] + float(b[i]) * sb[i / 64];
    put_values(l.ptr(4), out, now.to);
    return true;
  });
  ze_null::kernel("residual_conv_mix_pack", [](const ze_null::Launch& l) {
    put_values(l.ptr(1), get<float>(l.ptr(0), size_t(l.groups[0]) * 128), Type::Bf16);
    return true;
  });
  ze_null::kernel("residual_conv_mix_tp_sum", [](const ze_null::Launch& l) {
    CHECK_EQ(l.groups[0] * 128, now.width);
    const size_t n = size_t(l.groups[1]) * now.width;
    const auto a = values(l.ptr(0), n, Type::Bf16), b = values(l.ptr(1), n, Type::Bf16);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
    put(l.ptr(2), out);
    return true;
  });
}

struct Card {
  Card(l0::Context& ctx, uint32_t cards)
      : list(l0::CmdList::immediate_async(ctx)), kernels(ctx, false), own(memory(ctx, 4)), part(memory(ctx, 2)),
        sum(memory(ctx, 4)) {
    for (uint32_t c = 0; c < cards; ++c) landings.push_back(memory(ctx, 2));
  }
  static std::unique_ptr<l0::Mem> memory(l0::Context& ctx, size_t value_bytes) {
    return std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(kRows) * kWidest * value_bytes);
  }
  l0::Kernel& operator()(const std::string& binary, const char* entry) { return kernels.kernel(binary, entry); }
  void operator()(l0::Kernel& k, uint32_t x, uint32_t y) { list.launch(k, x, y), ++launches; }

  l0::CmdList list;
  mqb::blocks::KernelSet kernels;
  std::unique_ptr<l0::Mem> own, part, sum;
  std::vector<std::unique_ptr<l0::Mem>> landings;   // by the sending card
  uint32_t launches = 0;
};

// A card's rows: bf16 values, whole groups of zeros among them.
std::vector<float> some(uint32_t card, uint32_t width) {
  std::vector<float> v(size_t(kRows) * width);
  uint32_t x = 11 + card;
  for (size_t i = 0; i < v.size(); ++i) {
    x = x * 1664525u + 1013904223u;
    v[i] = i % 640 < 64 ? 0.0f : f32(bf16((float(x >> 8) / float(1 << 24) - 0.5f) * float(1 + i % 7)));
  }
  return v;
}

void run(std::span<l0::Context* const> ctx, UbersMeerSums::Shape shape) {
  shape.cards = uint32_t(ctx.size());
  shape.rows = kRows;
  now = shape;
  const UbersMeerSums s(shape);
  const size_t n = size_t(kRows) * shape.width;
  CHECK_EQ(s.bytes(), s.int8() ? n + n / 64 * 4 : 2 * n);
  const bool packs = shape.cards > 1 && (s.int8() || shape.from == Type::F32);
  std::vector<std::unique_ptr<Card>> cards;
  for (uint32_t c = 0; c < shape.cards; ++c) {
    Card& card = *cards.emplace_back(std::make_unique<Card>(*ctx[c], shape.cards));
    put_values(card.own->ptr(), some(c, shape.width), shape.from);
    put_values(card.sum->ptr(), std::vector<float>(n, 3.0f), shape.to);
    for (const Rows r : {Rows{0, 13}, Rows{13, 0}, Rows{13, 14}}) s.pack(card, card, card.own->ptr(), card.part->ptr(), r);
    CHECK_EQ(card.launches, packs ? 2u : 0u);
  }
  for (uint32_t c = 0; c < shape.cards; ++c)   // the crossing
    for (uint32_t from = 0; from < shape.cards; ++from)
      if (from != c) put(cards[c]->landings[from]->ptr(), get<uint8_t>(cards[from]->part->ptr(), s.bytes()));
  const auto add = [&](uint32_t c, Rows r) {
    std::vector<void*> parts;
    for (uint32_t from = 0; from < shape.cards; ++from)
      parts.push_back((from == c ? cards[c]->part : cards[c]->landings[from])->ptr());
    s.add(*cards[c], *cards[c], parts, cards[c]->sum->ptr(), r);
  };
  if (shape.cards == 1) return;
  if (shape.cards != UbersMeerSums::kParts) {
    bool refused = false;
    try {
      add(0, {0, 4});
    } catch (const std::logic_error&) {
      refused = true;
    }
    CHECK(refused);
    return;
  }
  std::vector<std::vector<float>> sums;
  for (uint32_t c = 0; c < 2; ++c) {
    add(c, {0, 9}), add(c, {9, 17});
    sums.push_back(values(cards[c]->sum->ptr(), n, shape.to));
  }
  CHECK(std::memcmp(sums[0].data(), sums[1].data(), n * 4) == 0);
  const std::vector<float> a = some(0, shape.width), b = some(1, shape.width);
  for (size_t i = 0; i < n; ++i) {
    if (i >= size_t(26) * shape.width) CHECK_EQ(sums[0][i], 3.0f);
    else if (s.int8()) CHECK_NEAR(sums[0][i], a[i] + b[i], 0.06);   // half a step of each part, and a bf16 rounding
    else CHECK_EQ(sums[0][i], a[i] + b[i]);
  }
}
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(4);
  ze_null::whole(true);
  host_kernels();
  ze_null::make_binaries({kernels::cards::pf_tp_i8_variant(2304, true, true), kernels::cards::pf_tp_i8_variant(2560),
                          std::string(kernels::residual::kTpConvMixPrompt)});
  l0::Context first(0), second(first, 1), third(first, 2), fourth(first, 3);
  const std::array<l0::Context*, 4> all{&first, &second, &third, &fourth};
  const UbersMeerSums::Bf16Kernels plain{.binary = std::string(kernels::residual::kTpConvMixPrompt), .pack =
      "residual_conv_mix_pack",
                                         .add = "residual_conv_mix_tp_sum"};
  for (const uint32_t cards : {1u, 2u, 4u}) {
    const std::span<l0::Context* const> on = std::span(all).first(cards);
    run(on, {.width = 2304, .form = Form::Int8, .from = Type::F32, .to = Type::F32});
    run(on, {.width = 2560, .form = Form::Int8});
    run(on, {.width = 2304, .form = Form::Bf16, .from = Type::F32, .to = Type::F32, .bf16 = plain});
  }
  std::printf("ubers_meer_sums_test ok\n");
}
