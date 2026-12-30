// The layers' blocks (mqb/blocks/embedding.h, attention.h, gated_delta.h) on the stand-in driver: no card, no model, no
// compiled kernel.
//   - Qwen3.8's prompt pass on them (model/qwen38/attn.h, gdn.h), one card's heads and a card of two: the writer, the
//     walk in the forms it takes by depth, rows, cache form and pages, the gate, and the recurrent layer over several
//     calls, against their launches written out: binary, entry, grid, every argument
//   - a walk in one launch over a cache with scales and no span, and the embedding of a prompt, against the launch
//     written out
//   - a step's launches (the embedding, the recurrent layer and its gate, the writer over each cache form) against the
//     launch written out: binary, entry, work-group, grid, every argument
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "kernels/attention/kernels.h"
#include "kernels/delta/kernels.h"
#include "kernels/embedding/kernels.h"
#include "kernels/kernels.h"
#include "kernels/residual/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/module.h"
#include "l0/null_kernels.h"
#include "l0/ze_null.h"
#include "model/qwen38/desc.h"
#include "model/qwen38/attn.h"
#include "mqb/blocks/attention.h"
#include "model/qwen38/buffers.h"
#include "mqb/blocks/embedding.h"
#include "mqb/blocks/gated_delta.h"
#include "mqb/prefill/block_calls.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/fp32_operands.h"
#include "model/qwen38/gdn.h"
#include "mqb/prefill/gdn.h"
#include "mqb/prefill/kernels.h"

namespace {
using namespace mqb::prefill;
constexpr uint32_t kWidth = mqb::blocks::AttentionHeads::kWidth;

// The launches `fn` appends to card 0, one a line; `groups`: with their work-groups (the stand-in gives the prompt
// context one of its own for every kernel, a step's list sets the block's). A binary that is asked for is made.
std::vector<std::string> launches(const std::function<void()>& fn, bool groups = false) {
  for (;;) {
    ze_null::clear();
    try {
      fn();
      break;
    } catch (const std::runtime_error& e) {
      static const std::string missing = "cannot open kernel binary: ";
      const std::string what = e.what();
      const size_t at = what.find(missing);
      if (at == std::string::npos) throw;
      ze_null::make_binary(what.substr(at + missing.size()));
    }
  }
  std::vector<std::string> out;
  const std::string all = ze_null::stream(0);
  static const std::regex group(" gs=[0-9,]+");
  for (size_t b = 0; b < all.size();) {
    const size_t e = std::min(all.find('\n', b), all.size());
    const std::string line = all.substr(b, e - b);
    // the context's own launch before a card's first binary is no block's
    if (const size_t at = line.find("launch "); at != std::string::npos && line.find(":support_scratch_reserve ") == std::string::npos)
      out.push_back(groups ? line.substr(at) : std::regex_replace(line.substr(at), group, ""));
    b = e + 1;
  }
  return out;
}

void same(const std::vector<std::string>& now, const std::vector<std::string>& was, const std::string& what) {
  CHECK(!now.empty());
  if (now == was) return;
  std::printf("%s: %zu launches, %zu written out\n", what.c_str(), now.size(), was.size());
  for (size_t i = 0; i < std::max(now.size(), was.size()); ++i)
    if (i >= now.size() || i >= was.size() || now[i] != was[i]) {
      std::printf("  %zu\n    %s\n    %s\n", i, i < now.size() ? now[i].c_str() : "-", i < was.size() ? was[i].c_str() : "-");
      break;
    }
  CHECK(false);
}

// A buffer nobody reads: the launches' arguments are addresses.
struct Room {
  l0::Mem mem;
  Room(l0::Context& ctx, size_t bytes) : mem(ctx, l0::MemKind::Device, bytes) {}
  void* at(size_t off = 0) { return static_cast<uint8_t*>(mem.ptr()) + off; }
};

// --- a prompt's attention, as Qwen3.8's pass binds the block -----------------------------------------------------------

constexpr uint32_t kMaxLen = 131072, kChunk = 4096;

struct Prompt {
  l0::Context& ctx;
  const model::ModelDesc& d;
  Context cx{ctx};
  KernelCache kc{ctx};
  model::q38::PrefillScratch s{ctx, kMaxLen, d, kChunk, kMaxLen};
  Room room{ctx, size_t(64) << 20};
  const uint32_t q_heads = d.fa_q_heads, kv_heads = d.fa_kv_heads;

  void* const words = room.at(0);
  const float* const products = static_cast<const float*>(room.at(1 << 20));
  const float* const small = static_cast<const float*>(room.at(2 << 20));
  const float* const rope = static_cast<const float*>(room.at(3 << 20));
  const void* const table = room.at(4 << 20);
  const uint32_t* const positions = static_cast<const uint32_t*>(room.at(5 << 20));
  const model::q38::KvLayer bf16{room.at(8 << 20), room.at(16 << 20)};
  const model::q38::KvLayer int8{room.at(8 << 20), room.at(16 << 20), room.at(24 << 20), room.at(25 << 20)};
  const uint16_t* const q = s.pf_q.as<uint16_t>();
  float* const o = s.pf_o.as<float>();

  auto kernel() { return block_kernels(kc); }
  auto launch() { return block_launches(cx); }
  // int8 queries' scales: behind the chunk cap's int8 rows
  float* q_scales() { return reinterpret_cast<float*>(s.pf_q.as<int8_t>() + size_t(kChunk) * q_heads * kWidth); }

  void writer(const std::string& name) {
    const uint32_t C = 200, all = q_heads + kv_heads;
    const auto now = [&](const model::q38::KvLayer& kv, const void* pages, bool kv_only, bool int8_q, const uint32_t* rpos) {
      return launches([&] {
        model::q38::attn_prep_chunk(cx, kc, s, d, C, words, products, small, rope, kv, pages, kv_only, int8_q, rpos);
      });
    };
    same(now(bf16, nullptr, false, false, nullptr), launches([&] {
           cx.launch(kc(kernels::attention::pf_attn_prep_q16_variant(q_heads, kv_heads, false),
               "attention_prompt_prep"), all, C, 1,
                     {PtrArg(words), PtrArg(products), PtrArg(small), PtrArg(rope), PtrArg(q), PtrArg(nullptr),
                      PtrArg(bf16.k), PtrArg(bf16.v)});
         }),
         name + ": the writer");
    same(now(bf16, table, false, false, positions), launches([&] {
           cx.launch(kc(kernels::kv_paged(kernels::attention::pf_attn_prep_q16_variant(q_heads, kv_heads, true)),
               "attention_prompt_prep"), all,
                     C, 1,
                     {PtrArg(words), PtrArg(products), PtrArg(small), PtrArg(rope), PtrArg(q), PtrArg(nullptr),
                      PtrArg(bf16.k), PtrArg(bf16.v), PtrArg(table), PtrArg(positions)});
         }),
         name + ": the writer, pages, positions");
    same(now(bf16, table, true, false, nullptr), launches([&] {
           cx.launch(kc(kernels::attention::kv_only(kernels::kv_paged(kernels::attention::pf_attn_prep_q16_variant(q_heads, kv_heads, false))),
                        "attention_prompt_prep"),
                     kv_heads, C, 1,
                     {PtrArg(words), PtrArg(products), PtrArg(small), PtrArg(rope), PtrArg(q), PtrArg(nullptr),
                      PtrArg(bf16.k), PtrArg(bf16.v), PtrArg(table)});
         }),
         name + ": the writer of the cache alone, pages");
    same(now(int8, nullptr, false, false, positions), launches([&] {
           cx.launch(kc(kernels::attention::pf_attn_prep_kv8_variant(q_heads, kv_heads, true),
               "attention_step_prep_kv8"), all, C, 1,
                     {PtrArg(words), PtrArg(products), PtrArg(small), PtrArg(rope), PtrArg(q), PtrArg(nullptr),
                      PtrArg(int8.k), PtrArg(int8.v), PtrArg(int8.ks), PtrArg(int8.vs), PtrArg(positions)});
         }),
         name + ": the writer, int8 cache, positions");
    same(now(int8, table, false, true, positions), launches([&] {
           cx.launch(kc(kernels::kv_paged(kernels::attention::pf_attn_prep_kv8_i8s_variant(q_heads, kv_heads, true)),
               "attention_step_prep_kv8"),
                     all, C, 1,
                     {PtrArg(words), PtrArg(products), PtrArg(small), PtrArg(rope), PtrArg(q), PtrArg(nullptr),
                      PtrArg(int8.k), PtrArg(int8.v), PtrArg(int8.ks), PtrArg(int8.vs), PtrArg(q_scales()), PtrArg(table),
                      PtrArg(positions)});
         }),
         name + ": the writer, int8 cache, int8 queries, pages, positions");
  }

  // A walk's launch over `n` rows from row `r` of a chunk at `pos`: `k`, `v` bf16 rows, and with `ks` the scales of an int8
  // cache's; `qs`: int8 queries.
  void walk_row(const std::string& binary, uint32_t rows_a_group, uint32_t z, uint32_t pos, uint32_t r, uint32_t n,
                uint32_t rows, const void* k, const void* v, const model::q38::KvLayer& kv, bool qs, const void* pages) {
    std::vector<KernelArg> a;
    const void* const q_at = qs ? static_cast<const void*>(reinterpret_cast<const int8_t*>(q) + size_t(r) * q_heads * kWidth)
                                : q + size_t(r) * q_heads * kWidth;
    const void* const qs_at = q_scales() + size_t(r) * q_heads;
    const void* const o_at = o + size_t(r) * kWidth;
    const uint32_t from = pos + r;
    const auto ptr = [&](const void* const& p) { a.push_back({&p, sizeof(p)}); };
    ptr(q_at);
    if (qs) ptr(qs_at);
    ptr(k);
    if (kv.int8()) a.push_back({&kv.ks, sizeof(void*)});
    ptr(v);
    if (kv.int8()) a.push_back({&kv.vs, sizeof(void*)});
    ptr(o_at);
    for (const uint32_t* w : std::initializer_list<const uint32_t*>{&from, &n, &rows, &model::q38::kFoldSpan})
      a.push_back({w, sizeof(uint32_t)});
    if (pages) ptr(pages);
    cx.launch(kc(kernels::attention::span_fold(binary), kv.int8() ? "attention_prompt_kv8" : "attention_prompt"),
              (n + rows_a_group - 1) / rows_a_group, kv_heads, z, std::span<const KernelArg>(a));
  }
  // The int8 cache's rows [0, positions) widened to bf16 words.
  void widen_row(const std::string& binary, uint32_t positions_, const void* pages) {
    const uint32_t count = positions_ * kv_heads * kWidth;
    l0::Kernel& k = kc(kernels::attention::span_fold(binary), "attention_cache_widen");
    if (pages)
      cx.launch(k, (count + 4095) / 4096, 1, 1,
                {PtrArg(int8.k), PtrArg(int8.v), PtrArg(wide_k()), PtrArg(wide_v()), arg_val(count), PtrArg(pages)});
    else
      cx.launch(k, (count + 4095) / 4096, 1, 1,
                {PtrArg(int8.k), PtrArg(int8.v), PtrArg(wide_k()), PtrArg(wide_v()), arg_val(count)});
  }
  uint16_t* wide_k() { return s.kv8_raw_buffer().as<uint16_t>(); }
  uint16_t* wide_v() { return wide_k() + size_t(kMaxLen) * kv_heads * kWidth; }

  void walk(const std::string& name) {
    const bool one = q_heads == 24;
    const auto now = [&](uint32_t pos, uint32_t C, const model::q38::KvLayer& kv, PrefillBackend b, const void* pages) {
      return launches([&] { model::q38::attn_chunk(cx, kc, s, pos, C, q, kv, b, pages); });
    };
    using enum PrefillBackend;
    const std::string eight = kernels::attention::pf_flash_attn_variant(q_heads, kv_heads);
    const std::string raw8 = kernels::attention::pf_flash_attn_kv8_raw_variant(q_heads, kv_heads);
    const std::string scored = kernels::attention::pf_flash_attn_kv8_raw_pair_i8s_variant(q_heads, kv_heads);
    const uint32_t pairs = kernels::attention::kPfFlashPairRows, z =
        q_heads / kv_heads / kernels::attention::kPfFlashPairHeads;

    // a whole chunk over bf16 rows in order: pairs on one card, two launches deep in the cache; a card of two 8 rows a
    // work-group, one launch
    same(now(40000, 2000, bf16, L0, nullptr), launches([&] {
           if (one) {
             const std::string pair = kernels::attention::pf_flash_attn_pair_variant(q_heads, kv_heads);
             walk_row(pair, pairs, z, 40000, 0, 1024, 2048, bf16.k, bf16.v, bf16, false, nullptr);
             walk_row(pair, pairs, z, 40000, 1024, 976, 2048, bf16.k, bf16.v, bf16, false, nullptr);
           } else {
             walk_row(eight, 8, 1, 40000, 0, 2000, 2048, bf16.k, bf16.v, bf16, false, nullptr);
           }
         }),
         name + ": 2000 rows at 40000");
    same(now(0, 4096, bf16, L0, table),
         launches([&] { walk_row(kernels::kv_paged(eight), 8, 1, 0, 0, 4096, 4096, bf16.k, bf16.v, bf16, false, table); }),
         name + ": 4096 rows at 0, pages");
    same(now(0, 200, int8, L0, table), launches([&] {
           widen_row(kernels::kv_paged(raw8), 200, table);
           walk_row(kernels::kv_paged(raw8), 8, 1, 0, 0, 200, 256, wide_k(), wide_v(), int8, false, table);
         }),
         name + ": 200 rows at 0, int8 cache, pages");
    // integer scores, 4096 rows: one launch on one card, two on a card of two
    same(now(0, 4096, int8, L0Int8, nullptr), launches([&] {
           widen_row(scored, 4096, nullptr);
           for (uint32_t r = 0, n = one ? 4096 : 2048; r < 4096; r += n)
             walk_row(scored, pairs, z, 0, r, n, 4096, wide_k(), wide_v(), int8, true, nullptr);
         }),
         name + ": 4096 rows at 0, int8 cache, int8 pass");

    // short chunks deep in the cache: 15 spans of 2048 keys and their fold
    const uint32_t pos = 30000, spans = 15;
    float* const parts = s.pf_split_buffer().as<float>();
    const auto merge = [&](uint32_t C, uint32_t c8) {
      cx.launch(kc(kernels::attention::span_fold(kernels::attention::pf_flash_merge_variant(q_heads, kv_heads)),
          "attention_prompt_merge"), C, q_heads, 1,
                {PtrArg(parts), PtrArg(parts + size_t(spans) * q_heads * c8 * kWidth), PtrArg(o), arg_val(C),
                 arg_val(uint32_t(256)), arg_val(spans), arg_val(pos), arg_val(model::q38::kFoldSpan)});
    };
    same(now(pos, 100, bf16, L0, table), launches([&] {
           cx.launch(kc(kernels::attention::span_fold(kernels::kv_paged(kernels::attention::pf_flash_attn_split_variant(q_heads, kv_heads))),
                        "attention_prompt"),
                     13, kv_heads, spans,
                     {PtrArg(q), PtrArg(bf16.k), PtrArg(bf16.v), PtrArg(parts), arg_val(pos), arg_val(uint32_t(100)),
                      arg_val(uint32_t(256)), PtrArg(parts + size_t(spans) * q_heads * 104 * kWidth), arg_val(model::q38::kFoldSpan),
                      PtrArg(table)});
           merge(100, 104);
         }),
         name + ": 100 rows at 30000, pages");
    same(now(pos, 100, int8, L0, nullptr), launches([&] {
           const std::string split = kernels::attention::pf_flash_attn_kv8_raw_split_variant(q_heads, kv_heads);
           widen_row(split, pos + 100, nullptr);
           cx.launch(kc(kernels::attention::span_fold(split), "attention_prompt_kv8"), 13, kv_heads, spans,
                     {PtrArg(q), PtrArg(wide_k()), PtrArg(int8.ks), PtrArg(wide_v()), PtrArg(int8.vs), PtrArg(parts),
                      arg_val(pos), arg_val(uint32_t(100)), arg_val(uint32_t(256)),
                      PtrArg(parts + size_t(spans) * q_heads * 104 * kWidth), arg_val(model::q38::kFoldSpan)});
           merge(100, 104);
         }),
         name + ": 100 rows at 30000, int8 cache");
    // up to 64 rows read the int8 rows in place
    same(now(pos, 40, int8, L0Int8, table), launches([&] {
           cx.launch(kc(kernels::attention::span_fold(kernels::kv_paged(kernels::attention::pf_flash_attn_kv8_split_i8s_variant(q_heads, kv_heads))),
                        "attention_prompt_kv8"),
                     5, kv_heads, spans,
                     {PtrArg(q), PtrArg(q_scales()), PtrArg(int8.k), PtrArg(int8.ks), PtrArg(int8.v), PtrArg(int8.vs),
                      PtrArg(parts), arg_val(pos), arg_val(uint32_t(40)), arg_val(uint32_t(256)),
                      PtrArg(parts + size_t(spans) * q_heads * 40 * kWidth), arg_val(model::q38::kFoldSpan), PtrArg(table)});
           merge(40, 40);
         }),
         name + ": 40 rows at 30000, int8 cache, int8 pass, pages");
  }

  void gate(const std::string& name) {
    const uint32_t C = 300, slot = 512 * kWidth;
    uint16_t* const out = static_cast<uint16_t*>(room.at(32 << 20));
    const float* const signs = static_cast<const float*>(room.at(40 << 20));
    void* const values = room.at(41 << 20);
    float* const scales = static_cast<float*>(room.at(48 << 20));
    same(launches([&] { model::q38::attn_gate_chunk(cx, kc, s, C, false, products, out, nullptr, nullptr, nullptr); }), launches([&] {
           cx.launch(kc(kernels::attention::pf_attn_variant(q_heads, kv_heads), "attention_prompt_gate"), q_heads, C, 1,
                     {PtrArg(o), PtrArg(products), PtrArg(out), arg_val(slot)});
         }),
         name + ": the gate");
    same(launches([&] { model::q38::attn_gate_chunk(cx, kc, s, C, true, products, out, signs, values, scales); }), launches([&] {
           cx.launch(kc(kernels::fp32_form(kernels::attention::pf_attn_gate_kv8_variant(q_heads, kv_heads), fp32_operands()),
                        "attention_prompt_gate_kv8_quant"),
                     1, C, 1,
                     {PtrArg(o), PtrArg(products), PtrArg(signs), PtrArg(values), PtrArg(scales), arg_val(slot)});
         }),
         name + ": the gate, int8 cache, int8 pass");
  }

  // The recurrent layer over three calls: what does not depend on the call before runs beside it, so a call's first
  // launches stand among the last ones of the call before. The second call goes on behind the first, in rows directly behind
  // it: with the front that reads the rows in front of a call there it has no launch for them. The third does not.
  void delta(const std::string& name) {
    const uint32_t k = d.gdn_k_heads, v = d.gdn_v_heads, channels = (2 * k + v) * 128 / 256;
    const bool narrow = v == 24;
    float* const state = static_cast<float*>(room.at(0));
    uint16_t* const ring = static_cast<uint16_t*>(room.at(4 << 20));
    const void* const weights = room.at(8 << 20);
    const void* const norm = room.at((8 << 20) + d.delta_block().norm);
    const float* const signs = static_cast<const float*>(room.at(9 << 20));
    using Call = mqb::blocks::PromptDelta::Call;
    for (uint32_t form = 0; form < 12; ++form) {
      const bool words = form & 1, had = form & 2, both = form >= 8, chained = form >= 4;   // both: the gate in the front's launch
      const std::string front = kernels::delta::pf_gdn_front_variant(k, v) + (!words ? "_PL" : narrow ? "_PL_PB" : "_PB");
      const std::string held = front + (both ? "_CHG_AB256" : "_CH");
      for (const char* const tail : {"_CH", "_CHG_AB256"}) std::filesystem::remove(kernels::kernel_dir() + "/" + front + tail + ".bin");
      if (chained) std::ofstream(kernels::kernel_dir() + "/" + held + ".bin") << held << ".bin";
      std::vector<Call> calls;
      for (uint32_t i = 0; i < 3; ++i)
        calls.push_back({.pos = i == 2 ? 5000u : 777 + i * 256,
                         .n = i ? 100u : 256u,
                         .qkvz = room.at((16 + i) << 20),
                         .ab = room.at((32 + i) << 20),
                         .y = had ? nullptr : room.at((40 + i) << 20),
                         .values = had ? room.at((48 + i) << 20) : nullptr,
                         .scales = had ? room.at((56 + i) << 20) : nullptr});
      calls[1].qkvz = static_cast<const uint8_t*>(calls[0].qkvz) + size_t(256) * (channels * 256 + v * 128) * (words ? 2 : 4);
      const std::string conv = kernels::delta::pf_gdn_conv_variant(k, v);
      const std::string head = kernels::delta::pf_gated_head_variant(k, v) + (words ? "_PB" : "_OB");
      const auto seed = [&](const Call& c) {
        cx.launch(kc(conv, "delta_prompt_seed"), channels, 1, 1, {PtrArg(ring), PtrArg(s.gdn_seed.ptr()), arg_val(c.pos)});
      };
      const auto front_and_gate = [&](const Call& c) {
        if (both) {
          cx.launch(kc(held, "delta_prompt_front_gate"), channels + v / 8, (c.n + 63) / 64 * 2, 1,
                    {PtrArg(c.qkvz), PtrArg(s.gdn_seed.ptr()), PtrArg(weights), PtrArg(s.gdn_xb.ptr()), PtrArg(ring),
                     arg_val(c.pos), arg_val(c.n), arg_val(&c == &calls[1] ? 3u : 0u), PtrArg(c.ab), PtrArg(s.gdn_g.ptr()),
                     PtrArg(s.gdn_beta.ptr())});
          return;
        }
        if (chained)
          cx.launch(kc(held, "delta_prompt_front"), channels, (c.n + 31) / 32, 1,
                    {PtrArg(c.qkvz), PtrArg(s.gdn_seed.ptr()), PtrArg(weights), PtrArg(s.gdn_xb.ptr()), PtrArg(ring),
                     arg_val(c.pos), arg_val(c.n), arg_val(&c == &calls[1] ? 3u : 0u)});
        else
          cx.launch(kc(front, "delta_prompt_front"), channels, (c.n + 31) / 32, 1,
                    {PtrArg(c.qkvz), PtrArg(s.gdn_seed.ptr()), PtrArg(weights), PtrArg(s.gdn_xb.ptr()), PtrArg(ring),
                     arg_val(c.pos), arg_val(c.n)});
        cx.launch(kc(kernels::delta::pf_gdn_gate_gemm_variant(k, v, 256), "delta_prompt_gate"), v, (c.n + 63) / 64, 1,
                  {PtrArg(c.ab), PtrArg(weights), PtrArg(s.gdn_g.ptr()), PtrArg(s.gdn_beta.ptr()), arg_val(c.n)});
      };
      const auto intra = [&](const Call& c) {
        cx.launch(kc(gdn_intra_variant(d, had), "delta_prompt_intra"), v, (c.n + 63) / 64, 1,
                  {PtrArg(s.gdn_xb.ptr()), PtrArg(s.gdn_g.ptr()), PtrArg(s.gdn_beta.ptr()), PtrArg(s.gdn_w.ptr()),
                   PtrArg(s.gdn_u.ptr()), PtrArg(s.gdn_A2.ptr()), arg_val(c.n)});
      };
      const auto scan = [&](const Call& c) {
        cx.launch(kc(kernels::delta::pf_gdn_scan_variant(k, v) + (narrow ? "_OB_V16" : "_OB"),
            "delta_prompt_scan_dpas_split"), v,
                  narrow ? 8 : 4, 1,
                  {PtrArg(s.gdn_xb.ptr()), PtrArg(s.gdn_w.ptr()), PtrArg(s.gdn_u.ptr()), PtrArg(s.gdn_A2.ptr()),
                   PtrArg(s.gdn_g.ptr()), PtrArg(state), PtrArg(s.gdn_o.ptr()), arg_val(c.n)});
      };
      const auto gated = [&](const Call& c) {
        if (had)
          cx.launch(kc(kernels::fp32_form(head, fp32_operands()), "delta_prompt_head_quant"), 1, c.n, 1,
                    {PtrArg(c.qkvz), PtrArg(s.gdn_o.ptr()), PtrArg(norm), PtrArg(signs), PtrArg(c.values),
                     PtrArg(c.scales)});
        else
          cx.launch(kc(head, "delta_prompt_head_sg"), v / 8, c.n, 1,
                    {PtrArg(c.qkvz), PtrArg(s.gdn_o.ptr()), PtrArg(norm), PtrArg(c.y), arg_val(c.n)});
      };
      same(launches([&] { model::q38::gdn_calls(cx, kc, s, calls, state, ring, weights, words, had ? signs : nullptr); }),
           launches([&] {
             seed(calls[0]);
             front_and_gate(calls[0]);
             intra(calls[0]);
             if (!chained) seed(calls[1]);
             scan(calls[0]);
             gated(calls[0]);
             front_and_gate(calls[1]);
             intra(calls[1]);
             seed(calls[2]);
             scan(calls[1]);
             gated(calls[1]);
             front_and_gate(calls[2]);
             intra(calls[2]);
             scan(calls[2]);
             gated(calls[2]);
           }),
           name + ": the recurrent layer" + (words ? ", bf16 products" : "") + (had ? ", int8 pass" : "") +
               (both ? ", the front with the gate" : chained ? ", the front that goes on behind a call" : ""));
      std::filesystem::remove(kernels::kernel_dir() + "/" + held + ".bin");
    }
  }

  void all(const std::string& name) {
    writer(name);
    walk(name);
    gate(name);
    delta(name);
  }

  // What Qwen3.8's pass does not have: one launch over rows of a cache with scales, no span; and the embedding.
  void others() {
    const void *q = room.at(0), *k = room.at(1 << 20), *ks = room.at(2 << 20), *v = room.at(3 << 20), *vs = room.at(4 << 20);
    const void* const o = room.at(5 << 20);
    const uint32_t pos = 5000, dense = 300, R = 512, per = 6;
    same(launches([&] {
           mqb::blocks::PromptFlash{{24, 2}}.walk(kernel(), launch(), {"walk_one", 8, 12 / per}, q, nullptr, {k, v, ks, vs}, nullptr, o,
                                             pos, dense, R);
         }),
         launches([&] {
           cx.launch(kc("walk_one", "attention_prompt_kv8"), (dense + 7) / 8, 2, 12 / per,
                     {PtrArg(q), PtrArg(k), PtrArg(ks), PtrArg(v), PtrArg(vs), PtrArg(o), arg_val(pos), arg_val(dense),
                      arg_val(R)});
         }),
         "a walk in one launch");
    const uint32_t* const ids = static_cast<const uint32_t*>(room.at(6 << 20));
    const uint32_t C = 1500;
    same(launches([&] {
           mqb::blocks::Embedding::prompt(kernel(), launch(), kernels::embedding::pf_embed_gather_variant(d.hidden),
               ids, k, room.at(7 << 20), C);
         }),
         launches([&] {
           cx.launch(kc(kernels::embedding::pf_embed_gather_variant(d.hidden), "embedding_prompt"), 1, C, 1,
                     {PtrArg(ids), PtrArg(k), PtrArg(room.at(7 << 20)), arg_val(C)});
         }),
         "a prompt's embedding");
  }
};

// --- a step ----------------------------------------------------------------------------------------------------------

struct Step {
  l0::Context& ctx;
  l0::CmdList list = l0::CmdList::immediate_async(ctx);
  std::map<std::string, std::shared_ptr<l0::Module>> modules{};
  std::map<std::string, l0::Kernel> kernels_{};
  Room room{ctx, size_t(32) << 20};

  l0::Kernel& find(const std::string& binary, const char* entry) {
    const std::string key = binary + ":" + entry;
    if (const auto it = kernels_.find(key); it != kernels_.end()) return it->second;
    std::shared_ptr<l0::Module>& m = modules[binary];
    if (!m) m = ctx.module(::kernels::path(binary));
    return kernels_.emplace(key, m->kernel(entry)).first->second;
  }
  auto kernel() {
    return [this](const std::string& binary, const char* entry) -> l0::Kernel& { return find(binary, entry); };
  }
  auto launch() {
    return [this](l0::Kernel& k, uint32_t x, uint32_t y) { list.launch(k, x, y); };
  }
  // A launch as a recorder writes it out.
  void by_hand(const std::string& binary, const char* entry, uint32_t lanes, uint32_t x, uint32_t y,
               std::initializer_list<const void*> args) {
    l0::Kernel& k = find(binary, entry);
    k.group_size(lanes);
    uint32_t i = 0;
    for (const void* p : args) k.arg_ptr(i++, p);
    list.launch(k, x, y);
  }
  void check(const std::string& what, const std::function<void()>& now, const std::function<void()>& was) {
    same(launches(now, true), launches(was, true), what);
  }

  void all() {
    const model::ModelDesc& d = model::qwen38();
    void *words = room.at(0), *table = room.at(1 << 20), *x = room.at(2 << 20), *products = room.at(3 << 20);
    void *ab = room.at(4 << 20), *small = room.at(5 << 20), *ring = room.at(6 << 20), *state = room.at(7 << 20);
    void *out = room.at(8 << 20), *pending = room.at(9 << 20), *rope = room.at(10 << 20), *q = room.at(11 << 20);
    void *gate = room.at(12 << 20), *k = room.at(13 << 20), *v = room.at(14 << 20), *ks = room.at(15 << 20);
    void *vs = room.at(16 << 20), *pages = room.at(17 << 20), *rows_table = room.at(18 << 20);
    const void* const norm = static_cast<const uint8_t*>(small) + d.delta_block().norm;
    for (const uint32_t M : {1u, 4u, 8u}) {
      const std::string at = ", " + std::to_string(M) + " rows";
      check("a step's embedding" + at,
            [&] { mqb::blocks::Embedding::step(kernel(), launch(), kernels::embedding::embed_gather_variant(M,
                d.hidden), words, table, x, M); },
            [&] { by_hand(kernels::embedding::embed_gather_variant(M, d.hidden), "embedding_step", 256, 1, M, {words,
                table, x}); });

      const std::string plain = kernels::delta::gdn_step_variant(M, d.gdn_k_heads, d.gdn_v_heads);
      check("a step's recurrent layer" + at,
            [&] {
              mqb::blocks::StepDelta{plain, d.gdn_v_heads, 4}.record(kernel(), launch(), words, products, ab, small, ring, state, out);
            },
            [&] { by_hand(plain, "delta_step", 256, d.gdn_v_heads, 4, {words, products, ab, small, ring, state, out}); });
      const std::string kept = kernels::delta::gdn_step_defer_variant(M, d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads);
      check("a step's recurrent layer, its rows kept behind" + at,
            [&] {
              mqb::blocks::StepDelta{kept, d.gdn_v_heads, 8}.record(kernel(), launch(), words, products, ab, small, ring, state, out,
                                                               pending);
            },
            [&] { by_hand(kept, "delta_step", 256, d.gdn_v_heads, 8, {words, products, ab, small, ring, state, out, pending}); });
      const std::string head = kernels::residual::prep_gated_head_variant(M, d.gdn_k_heads, d.gdn_v_heads);
      check("a step's gate of the recurrent layer" + at,
            [&] { mqb::blocks::StepDeltaGate{head, d.gdn_v_heads, 128}.record(kernel(), launch(), products, out, norm, x, M); },
            [&] { by_hand(head, "residual_step_gated_head", 128, d.gdn_v_heads, M, {products, out, norm, x}); });

      const uint32_t groups = d.fa_q_heads + d.fa_kv_heads;
      const std::string bf16 = kernels::attention::attn_prep_variant(M, d.fa_q_heads, d.fa_kv_heads);
      check("a step's writer" + at,
            [&] {
              mqb::blocks::AttentionWriter{bf16, groups, 256}.record(kernel(), launch(), words, products, small, rope, q, gate, {k, v},
                                                                nullptr, {}, M);
            },
            [&] { by_hand(bf16, "attention_step_prep", 256, groups, M, {words, products, small, rope, q, gate, k, v}); });
      const std::string int8 = kernels::kv_paged(kernels::attention::attn_prep_kv8_variant(M, d.fa_q_heads, d.fa_kv_heads));
      check("a step's writer, int8 cache in pages" + at,
            [&] {
              mqb::blocks::ArgList more;
              more.ptr(pages);
              mqb::blocks::AttentionWriter{int8, groups, 256}.record(kernel(), launch(), words, products, small, rope, q, gate,
                                                                {k, v, ks, vs}, nullptr, more.all(), M);
            },
            [&] { by_hand(int8, "attention_step_prep_kv8", 256, groups, M, {words, products, small, rope, q, gate, k, v, ks, vs, pages}); });
      const std::string rows = kernels::kv_paged(kernels::attention::attn_prep_rows_variant(M, false, true,
          d.fa_q_heads, d.fa_kv_heads));
      check("a step's writer over a table of rows" + at,
            [&] {
              mqb::blocks::ArgList more;
              more.ptr(rows_table).ptr(pages);
              mqb::blocks::AttentionWriter{rows, groups, 256}.record(kernel(), launch(), words, products, small, rope, q, gate,
                                                                {k, v, ks, vs}, nullptr, more.all(), M);
            },
            [&] {
              by_hand(rows, "attention_step_prep_kv8", 256, groups, M,
                      {words, products, small, rope, q, gate, k, v, ks, vs, rows_table, pages});
            });
    }
  }
};
}  // namespace

int main() {
  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens: a machine's card lock is not asked for
  ze_null::cards(1);
  ze_null::make_binaries();
  l0::Context ctx(0);
  Step{ctx}.all();
  {
    Prompt one{ctx, model::qwen38()};
    one.all("one card");
    one.others();
  }
  {
    Prompt card{ctx, model::tp_card_desc(model::qwen38())};
    card.all("a card of two");
  }
  std::printf("blocks_layers_test OK\n");
  return 0;
}
