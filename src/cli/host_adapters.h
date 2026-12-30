#pragma once
// What b70-serve puts behind the server's interfaces for every model: the tokenizer, the chat template and the
// prefix cache's pinned host memory.
#include <chrono>
#include <cstdint>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cli/tok_adapter.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "server/deps.h"
#include "mqb/chat/grammar.h"
#include "mqb/mnemosyne/host_pieces.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/streamer.h"
#include "tokenizer/tokenizer.h"

struct TemplateAdapter : mqb::chat::TemplateIface {
  explicit TemplateAdapter(const std::string& dir) : tmpl(dir) {}
  // the template from `file` ("" = the snapshot's own).
  TemplateAdapter(const std::string& dir, const std::string& file) : tmpl(dir, file) {}

  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                     bool enable_thinking) override {
    return tmpl.render(messages, tools, enable_thinking);
  }
  // the request's chat_template_kwargs as template variables.
  std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                 bool enable_thinking, const nlohmann::json& kwargs) override {
    return tmpl.render(messages, tools, enable_thinking, kwargs);
  }

  chat::Template tmpl;
};

// A chat format that builds its prompt without a Jinja template (mqb::chat::Facts::renders):
// the snapshot's template is not loaded and the server never renders through Minja.
struct NoTemplate : mqb::chat::TemplateIface {
  std::string render(const nlohmann::ordered_json&, const nlohmann::ordered_json&, bool) override {
    throw std::logic_error("this chat format renders without a chat template");
  }
};

// the prefix cache's pinned host memory. l0::MemKind::HostLocked allocations of the
// whole budget at server start (~100 ms per GiB to allocate, too slow
// per entry), carved first-fit in 64 KiB units with coalescing frees. Host-resident and
// device-visible, so the engine's snapshot copies run at 12-14 GB/s.
//
// The budget is kPiece allocations, not one. On two cards the runtime gives the
// second card a dma-buf import of the first card's allocation and maps it there at the first
// copy that needs it. The kernel builds that mapping from one scatterlist segment per
// physically contiguous run (up to 4 GiB each) and the IOMMU pads a segment that would cross
// a 4 GiB boundary of the mapping; when two long runs sit there, the padding overflows the
// 32-bit segment length, the map fails, xe reports EBUSY and the runtime retries the bind
// forever. An allocation of at most 4 GiB never crosses such a boundary.
//
// A piece without allocations goes back to the system when the machine is short of memory (PrefixCache::ease) and is
// taken again later, each on a thread of its own: 2 GiB take the system a while, and the requests go on meanwhile.
struct PinnedAlloc : mqb::mnemosyne::HostPieces {
  static constexpr size_t kUnit = size_t(64) << 10;
  static constexpr size_t kPiece = size_t(2) << 30;
  PinnedAlloc(l0::Context& ctx, size_t bytes) : mqb::mnemosyne::HostPieces(kUnit), ctx_(ctx) {
    for (size_t left = bytes / kUnit * kUnit; left > 0;) {
      const size_t n = left < kPiece ? left : kPiece;
      pieces_.push_back({std::make_unique<l0::Mem>(ctx, l0::MemKind::HostLocked, n, kUnit), n});
      add_piece(pieces_.back().mem->as<uint8_t>(), n);
      bytes_ += n;
      left -= n;
    }
  }
  size_t size() const { return bytes_; }
  size_t held_bytes() const override { return bytes_; }
  void give_back(size_t r) override {
    drop_piece(r);
    bytes_ -= pieces_[r].bytes;
    move_ = std::async(std::launch::async, [m = std::move(pieces_[r].mem)]() mutable {
      m.reset();
      return std::unique_ptr<l0::Mem>();
    });
  }
  bool take_back() override {
    if (moving()) return false;
    if (move_.valid()) {   // the piece asked for before, or none after a give_back or a refusal
      std::unique_ptr<l0::Mem> m = move_.get();
      if (m) {
        pieces_[coming_].mem = std::move(m);
        bytes_ += pieces_[coming_].bytes;
        put_piece(coming_, pieces_[coming_].mem->as<uint8_t>());
        return true;
      }
    }
    for (coming_ = 0; coming_ < pieces_.size() && pieces_[coming_].mem; ++coming_) {
    }
    if (coming_ == pieces_.size()) return false;
    move_ = std::async(std::launch::async, [this, n = pieces_[coming_].bytes]() -> std::unique_ptr<l0::Mem> {
      try {
        return std::make_unique<l0::Mem>(ctx_, l0::MemKind::HostLocked, n, kUnit);
      } catch (const std::exception&) {   // the system has none after all
        return nullptr;
      }
    });
    return false;
  }
  bool moving() override {
    return move_.valid() && move_.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
  }

 private:
  struct Piece {
    std::unique_ptr<l0::Mem> mem;   // null: given back
    size_t bytes = 0;
  };
  l0::Context& ctx_;
  std::vector<Piece> pieces_;
  size_t bytes_ = 0;                // of the pieces held
  std::future<std::unique_ptr<l0::Mem>> move_;   // a piece on its way back to the system, or coming
  size_t coming_ = 0;               // the piece take_back() asked for
};
