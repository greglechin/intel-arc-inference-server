#pragma once
// The forms K/V rows are kept in, and the pages of the pool that holds them: what every model's plan and lists share.
#include <cstdint>

namespace mqb::mnemosyne {

// --- the KV cache's form --------------------------------------------------

// `--kv-cache bf16|int8`. bf16 stores the rows as computed. int8 is the
// `rotkv` scheme (src/common/kv8.h, src/kernels/attention/cache_int8.cl): every K and V row
// rotated by the same 256-point Hadamard and stored as int8 with one fp16 scale per
// (position, kv head). `B70_KV_CACHE=bf16|int8` sets the default (read at each call,
// so a test can set it between engines; unset or empty is bf16; anything else throws), which is how the gate tests run the same binaries
// over the int8 cache; the CLIs pass their flag explicitly.
enum class KvCache { Bf16, Int8 };
inline constexpr KvCache kDefaultKvCache = KvCache::Bf16;   // until gates pass
KvCache default_kv_cache();
KvCache parse_kv_cache(const char* v);   // "bf16" | "int8"; throws std::runtime_error

// --- the sequence slots of one card ----------------------------------------------
//
// The slots' KV in pages (pool): every slot's full-attention KV - the main cache's layers
// and the MTP head's - is pages of kKvPage positions. Slot q's region of the table is kv_pages(cap) entries from its
// base (a multiple of kKvPage), and the table maps them to the pool's pages: position p of slot q is row
// table[base_q / kKvPage + p / kKvPage] x kKvPage + p % kKvPage of every FA layer (KvLayout's rows and scales). The
// kernels look a page up once per kKvPage keys. 2048 is the prefill chunk and the prefix cache's snapshot stride. One
// slot has no table.
inline constexpr uint32_t kKvPage = 2048;
inline constexpr uint32_t kv_pages(uint32_t len) { return uint32_t((uint64_t(len) + kKvPage - 1) / kKvPage); }
struct SlotDims {
  static constexpr uint32_t kMaxSeqs = 8;         // the sequences of one card
  // the sequences of a tensor-parallel pair: the 16-row list holds a row of each, and each card
  // holds half of every sequence's KV
  static constexpr uint32_t kMaxTpSeqs = 16;
};
// The most runs one prompt pass carries: every request of the largest server.
inline constexpr uint32_t kMaxPassRuns = SlotDims::kMaxTpSeqs;
// ... and its parts: a run with a snapshot point inside is two, its state copied between them.
inline constexpr uint32_t kMaxPassParts = 2 * kMaxPassRuns;

}  // namespace mqb::mnemosyne
