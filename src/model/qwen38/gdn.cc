#include "model/qwen38/gdn.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/delta/kernels.h"
#include "kernels/kernels.h"
#include "kernels/linear/kernels.h"
#include "model/qwen38/buffer_sizes.h"
#include "model/settings.h"
#include "mqb/blocks/delta_block.h"
#include "mqb/blocks/weights.h"
#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/fp32_operands.h"
#include "mqb/prefill/gdn.h"
#include "mqb/prefill/gemm_l0.h"
#include "mqb/prefill/profile.h"

namespace model::q38 {
using namespace mqb::prefill;
namespace {
// A card of two: 8 / 24 heads.
bool half_heads(const model::ModelDesc& d) {
  return d.gdn_k_heads * 2 == kernels::kRefGdnKHeads && d.gdn_v_heads * 2 == kernels::kRefGdnVHeads;
}

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("gdn_calls: " + what);
}

// probes only: B70_PF_GDN_DUMP=<dir> writes the intra-chunk stages' REAL inputs - the
// l2normed xb [C][conv rows] bf16, g_cum and beta [C][v-heads] fp32 - of the process's calls
// 0, 9 and 21 as <dir>/gdn<call>_{xb,g,beta}.bin and
// a one-line <dir>/gdn<call>.txt (C, k-heads, v-heads, conv rows). It waits on the host: never in a timed run.
void dump_gdn_inputs(Context& cx, const PrefillScratch& s, uint32_t C) {
  static const char* const dir = std::getenv("B70_PF_GDN_DUMP");
  static std::atomic<uint32_t> calls{0};
  if (dir == nullptr) return;
  const uint32_t call = calls++;
  if (call != 0 && call != 9 && call != 21) return;
  const model::ModelDesc& d = s.desc();
  const size_t nxb = size_t(C) * d.gdn_conv_dim() * 2, ng = size_t(C) * d.gdn_v_heads * 4;
  std::vector<uint8_t> xb(nxb), g(ng), beta(ng);
  cx.wait();
  cx.copy(xb.data(), s.gdn_xb.ptr(), nxb);
  cx.copy(g.data(), s.gdn_g.ptr(), ng);
  cx.copy(beta.data(), s.gdn_beta.ptr(), ng);
  cx.wait();
  const std::string base = std::string(dir) + "/gdn" + std::to_string(call);
  for (const auto& [name, v] : {std::pair<const char*, std::vector<uint8_t>*>{"_xb.bin", &xb},
                                {"_g.bin", &g}, {"_beta.bin", &beta}}) {
    FILE* f = std::fopen((base + name).c_str(), "wb");
    require(f != nullptr && std::fwrite(v->data(), 1, v->size(), f) == v->size(), "B70_PF_GDN_DUMP: write " + base + name);
    std::fclose(f);
  }
  FILE* f = std::fopen((base + ".txt").c_str(), "w");
  require(f != nullptr, "B70_PF_GDN_DUMP: write " + base + ".txt");
  std::print(f, "{:d} {:d} {:d} {:d}\n", C, d.gdn_k_heads, d.gdn_v_heads, d.gdn_conv_dim());
  std::fclose(f);
}

}  // namespace

uint32_t gdn_call_rows(const model::ModelDesc& d) {
  return model::kQwen38.prompt.recurrent_call_rows->at(half_heads(d) ? 2 : 1).rows;
}
bool ab_on_gemm(const model::ModelDesc& d) { return prefill_ab_on_gemm(d); }

void gdn_calls(Context& cx, KernelCache& kc, PrefillScratch& s, std::span<const mqb::blocks::PromptDelta::Call> calls,
               float* gdn_state, uint16_t* conv_ring, const void* small, bool partials_bf16, const float* had_sgn) {
  const model::ModelDesc& d = s.desc();
  require(prefill_gdn_bundle(d), "the recurrent layer is built at 16 / 48 and 8 / 24 heads");
  bool values = false;
  for (const mqb::blocks::PromptDelta::Call& c : calls) {
    require(c.n > 0 && c.n <= s.chunk_cap(), std::to_string(c.n) + " rows are outside (0, " + std::to_string(s.chunk_cap()) +
                                                 "], the scratch's chunk cap");
    require(!c.values || (had_sgn && c.scales), "the int8 rows need the rotation's signs and their scales");
    values |= c.values != nullptr;
  }
  const uint32_t k = d.gdn_k_heads, v = d.gdn_v_heads;
  mqb::blocks::PromptDelta b;
  b.heads = {k, v};
  b.front = kernels::delta::pf_gdn_front_variant(k, v) + (!partials_bf16 ? "_PL" : half_heads(d) ? "_PL_PB" : "_PB");
  b.intra = gdn_intra_variant(d, had_sgn != nullptr);
  b.head = kernels::delta::pf_gated_head_variant(k, v) + (partials_bf16 ? "_PB" : "_OB");
  if (values) b.head = kernels::fp32_form(b.head, fp32_operands());
  b.words = partials_bf16;
  b.ab_pitch = kernels::linear::pf_route_slab_pitch(d.shape(mqb::blocks::LinearId::AB).N);
  b.weights = small;
  b.norm = static_cast<const uint8_t*>(small) + d.delta_block().norm;
  b.state = gdn_state;
  b.ring = conv_ring;
  b.signs = had_sgn;
  b.s = {.seed = s.gdn_seed.ptr(), .rows = s.gdn_xb.ptr(), .gates = s.gdn_g.ptr(), .beta = s.gdn_beta.ptr(),
         .w = s.gdn_w.ptr(), .u = s.gdn_u.ptr(), .a2 = s.gdn_A2.ptr(), .out = s.gdn_o.ptr()};
  size_t fronts = 0;   // the calls whose front and gate are appended
  b.record(block_kernels(kc), delta_launches(cx),
           [&](const void* shared, auto&& launches) {
             if (!shared) return cx.group({}, launches);
             cx.group({shared}, launches);
             if (fronts < calls.size()) dump_gdn_inputs(cx, s, calls[fronts++].n);
           },
           calls);
}

const uint16_t* tiled_slab(Context& cx, KernelCache& kc, PrefillScratch& s, const void* w, uint32_t N, uint32_t K) {
  bool fresh = false;
  l0::Mem& m = s.gemm_slab(w, size_t(K) * kernels::linear::pf_route_slab_pitch(N) * 2, fresh);
  if (fresh) route_slab(cx, kc, w, N, K, m.as<uint16_t>());
  return m.as<uint16_t>();
}

}  // namespace model::q38
