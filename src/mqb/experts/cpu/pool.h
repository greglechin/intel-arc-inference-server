#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

// What the CPU's expert arithmetic runs on: the threads, and the choice between its AVX2 and AVX-512 loops.
namespace mqb::experts::cpu {

inline constexpr uint32_t kMaxRows = 8;   // the most activation rows of one expert call

// A fixed set of spinning workers, asleep once idle for ~2 ms (a per-expert call is hundreds of microseconds; a condition variable's wake-up is not
// small beside that). run() executes fn(ctx, tid, n) on n = threads() threads, the caller being tid 0, and returns when
// all are done. Not re-entrant; one caller at a time.
class Pool {
 public:
  explicit Pool(unsigned threads, std::vector<int> cpus = {});   // cpus: thread i runs on cpus[i] (none: the scheduler's)
  ~Pool();
  Pool(const Pool&) = delete("runs its own threads; pass it by reference");
  Pool& operator=(const Pool&) = delete("runs its own threads; pass it by reference");
  unsigned threads() const { return n_; }
  void run(void (*fn)(void*, unsigned, unsigned), void* ctx);

 private:
  void worker(unsigned tid);
  unsigned n_;
  std::vector<std::thread> workers_;
  // The job (read by every worker) and the two counters (written by the caller / by each worker) on lines of their own.
  alignas(64) void (*fn_)(void*, unsigned, unsigned) = nullptr;
  void* ctx_ = nullptr;
  std::atomic<bool> stop_{false};
  alignas(64) std::atomic<uint64_t> gen_{0};
  alignas(64) std::atomic<unsigned> done_{0};
  std::atomic<unsigned> sleepers_{0};   // workers blocked in gen_.wait (run() notifies only then)
};

enum class Isa { Avx2, Avx512 };
const char* isa_name(Isa i);
bool cpu_has_avx512();   // avx512f + avx512bw at run time
inline Isa best_isa() { return cpu_has_avx512() ? Isa::Avx512 : Isa::Avx2; }

}  // namespace mqb::experts::cpu
