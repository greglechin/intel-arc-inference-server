#include <cstdio>
#include <stdexcept>
#include <string>
#include "check.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/qwen35.h"

int main() {
  using mqb::blocks::LayerKind;
  using mqb::blocks::LinearId;
  using model::Qwen35;
  const model::ModelDesc& q38 = model::qwen38();
  auto layers = q38.layer_descs();
  CHECK_EQ(layers.size(), size_t(64));
  size_t gdn = 0, fa = 0;
  for (const auto& l : layers) (l.kind == LayerKind::GDN ? gdn : fa)++;
  CHECK_EQ(gdn, size_t(48));
  CHECK_EQ(fa, size_t(16));
  CHECK(layers[3].kind == LayerKind::FA);
  CHECK(layers[62].kind == LayerKind::GDN);

  // Every GEMV shape is kernel-legal: N%64==0, K%64==0, S divides K/64.
  for (LinearId id : {LinearId::QkvZ, LinearId::AB, LinearId::OutProj, LinearId::GateUp,
                      LinearId::Down, LinearId::Qkv, LinearId::OProj, LinearId::LmHead}) {
    const auto& s = q38.shape(id);
    CHECK_EQ(s.N % 64, uint32_t(0));
    CHECK_EQ(s.K % 64, uint32_t(0));
    CHECK_EQ((s.K / 64) % s.S, uint32_t(0));
  }
  // production map. Every cell is literal so a wrong layout or split
  // cannot hide behind a helper shared with the table under test.
  struct ShapeWant { LinearId id; uint32_t K, N, S, layout; };
  for (const ShapeWant& w : {
           ShapeWant{LinearId::OutProj, 6144, 5120, 4, 0},
           ShapeWant{LinearId::OProj, 6144, 5120, 4, 0},
           ShapeWant{LinearId::Qkv, 5120, 14336, 2, 0},
           ShapeWant{LinearId::QkvZ, 5120, 16384, 1, 1},
           ShapeWant{LinearId::GateUp, 5120, 34816, 8, 0},
           ShapeWant{LinearId::Down, 17408, 5120, 4, 0},
       }) {
    const auto& s = q38.shape(w.id);
    CHECK_EQ(s.K, w.K);
    CHECK_EQ(s.N, w.N);
    CHECK_EQ(s.S, w.S);
    CHECK_EQ(s.layout, w.layout);
  }
  const auto& int4_head = q38.lm_head(mqb::blocks::WeightKind::Int4).shape;
  CHECK_EQ(int4_head.K, uint32_t(5120));
  CHECK_EQ(int4_head.N, uint32_t(248320));
  CHECK_EQ(int4_head.S, uint32_t(1));
  CHECK_EQ(int4_head.layout, uint32_t(1));

  // Fusion wiring for layer 0 (GDN) and 3 (FA).
  CHECK_EQ(layers[0].linears.size(), size_t(5));
  CHECK(layers[0].linears[0].id == LinearId::QkvZ);
  CHECK_EQ(layers[0].linears[0].parts.size(), size_t(2));
  CHECK_EQ(layers[0].linears[1].pad_n, uint32_t(96));   // a||b padded 96 -> 128
  CHECK_EQ(layers[3].linears.size(), size_t(4));
  CHECK(layers[3].linears[0].id == LinearId::Qkv);
  CHECK_EQ(Qwen35::layer_prefix(5), std::string("layers.5."));

  // T5: the table is exactly kCount rows and shape() refuses anything else.
  CHECK_EQ(size_t(LinearId::kCount), size_t(8));
  CHECK(q38.linear(LinearId::LmHead).kind == mqb::blocks::WeightKind::Bf16);
  bool threw = false;
  try { q38.shape(LinearId::kCount); } catch (const std::out_of_range&) { threw = true; }
  CHECK(threw);

  std::puts("qwen35_test OK");
  return 0;
}
