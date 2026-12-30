#include "mqb/experts/cpu/pool.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>

namespace mqb::experts::cpu {

Pool::Pool(unsigned threads, std::vector<int> cpus) : n_(threads ? threads : 1) {
  auto pin_to = [](int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  };
  const bool pin = cpus.size() >= n_;
  if (pin) pin_to(cpus[0]);
  for (unsigned t = 1; t < n_; ++t) workers_.emplace_back([this, t, pin, cpu = pin ? cpus[t] : 0, pin_to] {
    if (pin) pin_to(cpu);
    worker(t);
  });
}
Pool::~Pool() {
  stop_.store(true, std::memory_order_release);
  gen_.fetch_add(1, std::memory_order_release);
  gen_.notify_all();
  for (auto& w : workers_) w.join();
}
void Pool::worker(unsigned tid) {
  uint64_t seen = 0;
  for (;;) {
    // Spin, then yield, then (idle past ~2 ms: between requests) sleep until run() posts the next job.
    unsigned spins = 0;
    auto idle_since = std::chrono::steady_clock::now();
    while (gen_.load(std::memory_order_acquire) == seen) {
      if (++spins < 4000) {
        _mm_pause();
      } else if (std::chrono::steady_clock::now() - idle_since < std::chrono::milliseconds(2)) {
        std::this_thread::yield();
      } else {
        sleepers_.fetch_add(1, std::memory_order_acq_rel);
        gen_.wait(seen, std::memory_order_acquire);
        sleepers_.fetch_sub(1, std::memory_order_acq_rel);
        spins = 0;
        idle_since = std::chrono::steady_clock::now();
      }
    }
    seen = gen_.load(std::memory_order_acquire);
    if (stop_.load(std::memory_order_acquire)) return;
    fn_(ctx_, tid, n_);
    done_.fetch_add(1, std::memory_order_release);
  }
}
void Pool::run(void (*fn)(void*, unsigned, unsigned), void* ctx) {
  if (n_ == 1) return fn(ctx, 0, 1);
  fn_ = fn;
  ctx_ = ctx;
  done_.store(0, std::memory_order_relaxed);
  gen_.fetch_add(1, std::memory_order_release);
  if (sleepers_.load(std::memory_order_acquire)) gen_.notify_all();
  fn(ctx, 0, n_);
  unsigned spins = 0;
  while (done_.load(std::memory_order_acquire) != n_ - 1) {
    if (++spins < 4000) _mm_pause();
    else std::this_thread::yield();
  }
}

const char* isa_name(Isa i) { return i == Isa::Avx512 ? "avx512" : "avx2"; }
bool cpu_has_avx512() {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
}

}  // namespace mqb::experts::cpu
