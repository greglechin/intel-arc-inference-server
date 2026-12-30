// A tensor-parallel card's descriptor, state and kernel names - host only.
//
//   desc    model::tp_card_desc(qwen38) against the per-card table: heads, widths, every
//           linear's K / N / S / layout (the row-parallel S one card's), a||b's padding,
//           the head's 124160 rows, the small blocks' offsets (delta_step's NEGA_OFF / DTBIAS_OFF in the CMake block),
//           the suffixes that name the per-card binaries; another architecture refused by name.
//   state   a card's KV and GDN state are half one card's at every max_len and KV form.
//   names   kernels::cards::tp_cross_variant / tp_argmax_variant: the CMake block's names.
#include <cstddef>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

#include "check.h"
#include "kernels/cards/kernels.h"
#include "kernels/kernels.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/tp_plan.h"
#include "mqb/blocks/control.h"
#include "mqb/fiber/tp_protocol.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"

namespace {
using mqb::blocks::LinearId;

void check_shape(const model::ModelDesc& d, LinearId id, uint32_t K, uint32_t N, uint32_t S, uint32_t L) {
  const mqb::blocks::GemvShape& s = d.shape(id);
  if (s.K != K || s.N != N || s.S != S || s.layout != L)
    std::fprintf(stderr, "%s linear %d: %u x %u S%u L%u, want %u x %u S%u L%u\n", d.name.c_str(), int(id), s.K, s.N,
                 s.S, s.layout, K, N, S, L);
  CHECK(s.K == K && s.N == N && s.S == S && s.layout == L);
}

bool throws(const std::function<void()>& f, const char* what) {
  try {
    f();
  } catch (const std::exception& e) {
    return std::string(e.what()).find(what) != std::string::npos;
  }
  return false;
}
}  // namespace

int main() {
  const model::ModelDesc& one = model::qwen38();
  {
    const model::ModelDesc& d = model::tp_card_desc(one);
    CHECK(&d == &model::tp_card_desc(one));   // a process-lifetime singleton
    CHECK_EQ(d.layers, 64u);
    CHECK_EQ(d.gdn_layers, 48u);
    CHECK_EQ(d.fa_layers, 16u);
    CHECK_EQ(d.hidden, 5120u);
    CHECK_EQ(d.gdn_k_heads, 8u);
    CHECK_EQ(d.gdn_v_heads, 24u);
    CHECK_EQ(d.fa_q_heads, 12u);
    CHECK_EQ(d.fa_kv_heads, 2u);
    CHECK_EQ(d.intermediate, 8704u);
    CHECK_EQ(d.mtp_intermediate, 0u);
    CHECK_EQ(d.vocab_used, one.vocab_used);
    check_shape(d, LinearId::QkvZ, 5120, 8192, 1, 1);    // q 1024 | k 1024 | v 3072 | z 3072
    check_shape(d, LinearId::AB, 5120, 128, 1, 0);
    CHECK_EQ(d.linear(LinearId::AB).pad_n, 48u);         // 24 a + 24 b, zero-padded to 128 as one card's 96
    check_shape(d, LinearId::OutProj, 3072, 5120, 4, 0);
    check_shape(d, LinearId::GateUp, 5120, 17408, 8, 0);
    check_shape(d, LinearId::Down, 8704, 5120, 4, 0);
    check_shape(d, LinearId::Qkv, 5120, 7168, 2, 0);     // q||gate 6144 | k 512 | v 512
    check_shape(d, LinearId::OProj, 3072, 5120, 4, 0);
    CHECK_EQ(d.lm_head(mqb::blocks::WeightKind::Int8).shape.N, 124160u);
    CHECK_EQ(d.lm_head(mqb::blocks::WeightKind::Int4).shape.N, 124160u);
    CHECK_EQ(d.ffn_fold_s(), 4u);
    CHECK_EQ(d.delta_block().decay, size_t(81920));  // NEGA_OFF 20480 floats
    CHECK_EQ(d.delta_block().bias, size_t(82016));   // DTBIAS_OFF 20504 floats
    CHECK_EQ(d.gdn_suffix(), std::string("_GK8V24"));
    CHECK_EQ(d.fa_suffix(), std::string("_Q12KV2"));
    CHECK_EQ(d.intermediate_suffix(), std::string("_I8704"));
    CHECK_EQ(d.hidden_suffix(), std::string());

    // Half the per-position KV and half the GDN state at every length and form.
    for (mqb::mnemosyne::KvCache kv : {mqb::mnemosyne::KvCache::Bf16, mqb::mnemosyne::KvCache::Int8})
      for (uint32_t len : {4096u, 16384u, 131072u}) {
        const model::q38::PersistentSizes p1 = model::q38::PersistentDims::sizes(len, one, kv);
        const model::q38::PersistentSizes pc = model::q38::PersistentDims::sizes(len, d, kv);
        CHECK_EQ(2 * pc.kv_k, p1.kv_k);
        CHECK_EQ(2 * pc.gdn_state, p1.gdn_state);
        CHECK_EQ(2 * pc.conv_ring, p1.conv_ring);
      }
    const mqb::fiber::tp::Layout L = model::q38::tp_layout(d);
    CHECK_EQ(L.s_msg, 1u);
    std::printf("%s: landing %zu B a card\n", d.name.c_str(), L.total_bytes());
  }
  CHECK(throws([] {
          model::ModelDesc other = model::qwen38();
          other.architecture = "LlamaForCausalLM";
          model::tp_card_desc(other);
        }, "built for Qwen3.8 only"));

  // The binaries the CMake block builds.
  CHECK_EQ(kernels::cards::tp_cross_variant(1, 5120, 20, 4, 1), std::string("cards_step_M1_K5120_G20_S4_F_R1"));
  CHECK_EQ(kernels::cards::tp_argmax_variant(1, 124160, 123917, 124160),
      std::string("cards_step_argmax_M1_N124160_U123917_B124160"));
  CHECK_EQ(kernels::kCtrlOutValue * 4, uint32_t(offsetof(mqb::blocks::Control, out_value)));
  CHECK_EQ(mqb::fiber::tp::kMRows, kernels::cards::kTpMRows);
  CHECK_EQ(mqb::fiber::tp::kFoldG, model::q38::DecodeScratchDims::kNormGroups);
  std::printf("tp_desc_test: OK\n");
  return 0;
}
