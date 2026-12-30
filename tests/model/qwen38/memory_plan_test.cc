// The sizes of Qwen3.8's buffers (model/qwen38/buffer_sizes.h: the functions the allocations are made from), byte for byte
// against hand-computed numbers. Host only; the starts that add them up are family_plan_test's.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "check.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/buffer_sizes.h"
#include "mqb/mnemosyne/kv_form.h"
#include "mqb/prefill/int8_sizes.h"

namespace {
void check_sizes_qwen38() {
  const model::ModelDesc& q = model::qwen38();
  // buffers_test's tables at max_len 16384, every field.
  const model::q38::PersistentSizes p = model::q38::PersistentDims::sizes(16384, q);
  // the conv ring 32 deep, the scratch 16 rows (twice every row term below). Control 832 B.
  CHECK_EQ(p.control, size_t{832});
  CHECK_EQ(p.gdn_state, size_t{150994944});
  CHECK_EQ(p.conv_ring, size_t{31457280});
  CHECK_EQ(p.kv_k, size_t{536870912});
  CHECK_EQ(p.kv_v, size_t{536870912});
  CHECK_EQ(p.total(), size_t{1240465600 + 640 + 15728640});
  // Decode attention v2's attn_part: [24][32][16][258] fp32 whatever max_len is, 12,681,216 B (16 rows;
  // 64 only on an engine that builds the deep verify lists, Lists::scratch_rows)
  // (the removed v1 strided every 64-position block: 50,724,864 B at 16384, at 8 rows).
  const model::q38::DecodeScratchSizes d = model::q38::DecodeScratchDims::sizes(16384, q);
  CHECK_EQ(d.partials, size_t{2} * 8912896);
  CHECK_EQ(d.logits, size_t{2} * 7946240);
  CHECK_EQ(d.total(), size_t{2} * (68652864 - 50724864 + 6340608));
  CHECK_EQ(model::q38::DecodeScratchDims::sizes(16384, q, 64).total(), size_t{8} * (68652864 - 50724864 + 6340608));
  // 128k: KV 8,589,934,592.
  CHECK_EQ(model::q38::PersistentDims::sizes(131072, q).kv_k * 2, size_t{8589934592ull});
  for (uint32_t L : {4096u, 16384u, 131072u, 262144u})
    CHECK_EQ(model::q38::DecodeScratchDims::sizes(L, q).attn_part, size_t{24} * 32 * 16 * 258 * 4);
  const model::q38::PrefillScratchSizes s = model::q38::PrefillScratchDims::sizes(16384, q, 2048u);
  // ab_out at the a||b GEMM's pitch 256: 2048 x 256 x 4 B (1,048,576 B over the GEMV's 128 columns).
  CHECK_EQ(s.ab_out, size_t{2048} * 256 * 4);
  CHECK_EQ(s.eager(), size_t{675397528});
  CHECK_EQ(model::q38::PrefillScratchDims::sizes(131072, q, 2048u).eager(), size_t{675397528});
  CHECK_EQ(s.slab, size_t{35651584});
  CHECK_EQ(s.pf_s, size_t{805306368});
  CHECK_EQ(s.pf_p, size_t{402653184});
  CHECK_EQ(s.pf_q + s.pf_attn + s.pf_s + s.pf_p + s.pf_o + s.pf_rowsum, size_t{1308819456});
  const model::q38::MtpSizes m = model::q38::MtpDims::sizes(16384, q);
  CHECK_EQ(m.kv_k, size_t{33554432});
  // hh at 64 + 1 rows, hctl 832 B; the deferred GDN rows and the deep lists' chain scratch are allocations of their own.
  CHECK_EQ(m.total(), size_t{523176128 + 81920 + 491520 + 640} - size_t{3} * 150994944);
  const model::q38::ChainSizes e = model::q38::deep_chain_sizes(q);
  CHECK_EQ(e.gdn_x, size_t{150994944});
  CHECK_EQ(e.conv_x, size_t{47185920});
  // Int8State: xq 2048 x 17408 + xs 2048 x 4 + w8 (17408 / 4) x 1024 x 4, and the
  // column scales: 2 x 4 B x the N of every h8 linear - the MLP's gate||up 34816 and down
  // 5120 in each of the 64 layers, and (every prompt linear) the 48 GDN layers' qkv||z 16384 and out_proj
  // 5120, the 16 FA layers' q||k||v 14336 and o_proj 5120.
  CHECK_EQ(mqb::prefill::int8_scratch_sizes(17408, 2048u).total(), size_t{35651584 + 8192 + 17825792});
  CHECK_EQ(model::q38::int8_scale_bytes(q),
           size_t{8} * (64 * (34816 + 5120) + 48 * (16384 + 5120) + 16 * (14336 + 5120)));
  // = 84,680,704 B, "int8 0.085 GB" in the memory line, with all four int4 linears h8.
  CHECK_EQ(mqb::prefill::int8_scratch_sizes(17408, 2048u).total() + model::q38::int8_scale_bytes(q),
           size_t{84680704});
}

}  // namespace

int main() {
  check_sizes_qwen38();
  std::puts("memory_plan_test OK");
  return 0;
}
