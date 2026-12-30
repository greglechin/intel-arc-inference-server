#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"

namespace mqb::loader {

// a card's uploads on their own thread, beside the repack. upload() and copy() take the source into pinned
// host buffers (`buffers` of `buffer` bytes, waiting for a free one) and return, so the caller may reuse it at once; the
// thread copies each buffer to the card, in order. fill() lets the caller write a buffer itself, a repack straight into
// pinned memory, and name what of it goes where. finish() waits for every copy (and rethrows the thread's error);
// destroyed without it (a load that threw), the copies not started are dropped.
class Uploader {
 public:
  static constexpr size_t kBuffer = size_t(64) << 20;
  static constexpr unsigned kBuffers = 8;
  explicit Uploader(l0::Context& ctx, size_t buffer = kBuffer, unsigned buffers = kBuffers)
      : ctx_(ctx), imm_(l0::CmdList::immediate(ctx)), buffer_(buffer) {
    for (unsigned i = 0; i < buffers; ++i) {
      bufs_.emplace_back(ctx, l0::MemKind::Host, buffer);
      free_.push_back(i);
    }
    thread_ = std::thread([this] { run(); });
  }
  ~Uploader() {
    {
      const std::lock_guard<std::mutex> g(mu_);
      jobs_.clear();
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  l0::Context& ctx() { return ctx_; }
  l0::Mem upload(const void* src, size_t bytes) {
    l0::Mem mem(ctx_, l0::MemKind::Device, bytes);
    copy(mem.ptr(), src, bytes);
    return mem;
  }
  void copy(void* dst, const void* src, size_t bytes) {
    for (size_t off = 0; off < bytes; off += buffer_) {
      const size_t n = std::min(buffer_, bytes - off);
      fill([&](uint8_t* to) {
        std::memcpy(to, static_cast<const uint8_t*>(src) + off, n);
        return std::vector<Piece>{{static_cast<uint8_t*>(dst) + off, 0, n}};
      });
    }
  }
  // `bytes` of a buffer from byte `at` on, for `dst`.
  struct Piece {
    void* dst;
    size_t at, bytes;
  };
  size_t buffer() const { return buffer_; }
  // f(a free buffer's memory, buffer() bytes) writes it and returns its pieces.
  template <class F>
  void fill(F&& f) {
    unsigned b;
    {
      std::unique_lock<std::mutex> lk(mu_);
      const auto w0 = std::chrono::steady_clock::now();
      cv_.wait(lk, [&] { return !free_.empty() || err_; });
      waited_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
      if (err_) std::rethrow_exception(err_);
      b = free_.back();
      free_.pop_back();
    }
    std::vector<Piece> pieces = f(bufs_[b].as<uint8_t>());
    {
      const std::lock_guard<std::mutex> g(mu_);
      jobs_.push_back({b, std::move(pieces)});
    }
    cv_.notify_all();
  }
  void finish() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return (jobs_.empty() && free_.size() == bufs_.size()) || err_; });
    if (err_) std::rethrow_exception(err_);
  }
  double busy() const { return busy_; }       // the thread's copy time
  double waited() const { return waited_; }   // the caller's wait for a free buffer

 private:
  struct Job {
    unsigned buf;
    std::vector<Piece> pieces;
  };
  void run() {
    for (;;) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return !jobs_.empty() || stop_; });
      if (jobs_.empty()) return;
      const Job j = std::move(jobs_.front());
      jobs_.pop_front();
      lk.unlock();
      const auto t0 = std::chrono::steady_clock::now();
      std::exception_ptr e;
      try {
        for (const Piece& p : j.pieces) imm_.copy(p.dst, bufs_[j.buf].as<uint8_t>() + p.at, p.bytes);
      } catch (...) {
        e = std::current_exception();
      }
      lk.lock();
      busy_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (e && !err_) err_ = e;
      free_.push_back(j.buf);
      cv_.notify_all();
    }
  }
  l0::Context& ctx_;
  l0::CmdList imm_;
  size_t buffer_;
  std::vector<l0::Mem> bufs_;
  std::vector<unsigned> free_;
  std::deque<Job> jobs_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::exception_ptr err_;
  bool stop_ = false;
  double busy_ = 0, waited_ = 0;
  std::thread thread_;
};

}  // namespace mqb::loader
