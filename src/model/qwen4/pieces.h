#pragma once
// Where a Qwen4 slot's state lies on its cards and in the host image, as the copier's pieces
// (mqb/mnemosyne/mqb_copier.h): a description, for N cards. It appends no copy and waits for nothing.
//
// The host image is one card's layout whatever N is (state_runs at one card's placement). A run of it lies on N cards like this:
// - the MTP head's tensors: whole on the last card
// - the open block's keys and the per-layer-embedding ids and ring: the same bytes on every card,
//   saved from card 0 and restored to all
// - the delta-net state: a layer's v-heads, card 0's then card 1's
// - the conv ring: a row's channels q | k | v, each card 0's part then card 1's
// A filler run has no place on a card: a save writes zeros there. A run of positions before 0 is zeros in a save too
// (the per-layer-embedding ids hold the end-of-sequence id at `eos`: the kernels read it there), and a restore writes
// it back like any other run.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

#include "model/qwen4/qwen4exp.h"
#include "model/qwen4/sizes.h"
#include "mqb/mnemosyne/mqb_copier.h"
#include "mqb/speculation/chat_pieces.h"

namespace model::qwen4 {

// Card c's allocation that holds `tensor` (the bound request's).
using SnapBase = std::function<uint8_t*(uint32_t card, SnapTensor tensor)>;

// The runs `runs` (in the image's order, from offset `at` on) on N cards. `eos` (out): the image offsets where a save
// leaves the end-of-sequence id behind the zeros.
inline std::vector<mqb::mnemosyne::CopyPiece> run_pieces(const model::Qwen4ExpDesc& d, std::span<const SnapRun> runs, uint32_t N,
                                         bool load, const SnapBase& base, std::vector<size_t>* eos = nullptr,
                                         size_t at = 0) {
  std::vector<mqb::mnemosyne::CopyPiece> out;
  for (const SnapRun& r : runs) {
    const size_t here = at;
    at += r.bytes;
    if (r.pad || (r.zero && !load)) {
      if (!load) out.push_back({.at = here, .row_bytes = r.bytes, .zero = true});
      if (!load && r.zero && r.tensor == SnapTensor::PleIds && eos) eos->push_back(here);
      continue;
    }
    switch (r.tensor) {
      case SnapTensor::MtpIdxTail:
      case SnapTensor::MtpHidden:
        // (the head's rows of a run of positions: its next call rewrites the last)
        out.push_back({.card = N - 1, .dev = base(N - 1, r.tensor) + r.offset, .at = here, .row_bytes = r.bytes,
                       .rewritten = r.tensor != SnapTensor::MtpHidden});
        break;
      case SnapTensor::IdxTail:
      case SnapTensor::PleIds:
      case SnapTensor::PleRing:
        for (uint32_t c = 0; c < (load ? N : 1u); ++c)
          out.push_back({.card = c, .dev = base(c, r.tensor) + r.offset, .at = here, .row_bytes = r.bytes});
        break;
      case SnapTensor::GdnState: {
        const size_t S = gdn_state_bytes_per_layer(d), H = S / N;
        for (uint32_t c = 0; c < N; ++c)
          out.push_back({.card = c, .dev = base(c, r.tensor) + r.offset / S * H, .at = here + c * H, .row_bytes = H,
                         .count = r.bytes / S, .host_pitch = S, .dev_end = (r.offset + r.bytes) / N});
        break;
      }
      case SnapTensor::ConvRing: {
        const size_t row = size_t(d.conv_rows()) * 2, crow = row / N;
        const size_t qk = size_t(d.gdn_k_heads) * d.gdn_head * 2, v = size_t(d.gdn_v_heads) * d.gdn_head * 2;
        for (const auto& [one, part] : {std::array<size_t, 2>{0, qk}, {qk, qk}, {2 * qk, v}})
          for (uint32_t c = 0; c < N; ++c)
            out.push_back({.card = c, .dev = base(c, r.tensor) + r.offset / row * crow + one / N,
                           .at = here + one + c * (part / N), .row_bytes = part / N, .count = r.bytes / row,
                           .dev_pitch = crow, .host_pitch = row, .dev_end = (r.offset + r.bytes) / N});
        break;
      }
      default: throw std::logic_error("qwen4: the state holds no rows of the pool's pages");
    }
  }
  return out;
}

// What a restore of `pieces` does when its copies have ended: the per-layer-embedding stage `ple` takes the ids the
// restore wrote into the id ring (`ids` ids at `ring` on card 0) from the host image, each at its slot; the other
// slots keep what the stage holds for them.
template <class Ple>
std::function<void()> ring_after(Ple* ple, std::span<const mqb::mnemosyne::CopyPiece> pieces, const void* host, const uint8_t* ring,
                                 size_t ids) {
  struct Part {
    size_t slot, n;
    const uint8_t* from;
  };
  std::vector<Part> parts;
  for (const mqb::mnemosyne::CopyPiece& x : pieces)
    if (x.card == 0 && !x.zero && x.plain() && ring <= x.dev && x.dev + x.count * x.row_bytes <= ring + ids * 4)
      parts.push_back({size_t(x.dev - ring) / 4, x.count * x.row_bytes / 4, static_cast<const uint8_t*>(host) + x.at});
  return [ple, parts = std::move(parts)] {
    for (const Part& p : parts) {
      std::vector<uint32_t> got(p.n);
      std::memcpy(got.data(), p.from, p.n * 4);
      ple->set_ring(p.slot, got.data(), p.n);
    }
  };
}

// The same runs read from an image that holds them in the host's layout (a prompt pass's, in memory every card
// sees): its bytes, each card a share of every run; then `tail` more bytes behind the runs (a drafter's ring).
inline std::vector<mqb::mnemosyne::CopyPiece> image_pieces(std::span<const SnapRun> runs, uint32_t N, const uint8_t* image, size_t tail,
                                           std::vector<size_t>* eos = nullptr) {
  std::vector<mqb::mnemosyne::CopyPiece> out;
  size_t at = 0;
  const auto shared = [&](size_t bytes) {
    for (uint32_t c = 0; c < N; ++c) mqb::speculation::image_piece({c, N}, image, at, bytes, out);
    at += bytes;
  };
  for (const SnapRun& r : runs) {
    if (r.pad || r.zero) {
      out.push_back({.at = at, .row_bytes = r.bytes, .zero = true});
      if (r.zero && r.tensor == SnapTensor::PleIds && eos) eos->push_back(at);
      at += r.bytes;
    } else {
      shared(r.bytes);
    }
  }
  if (tail) shared(tail);
  return out;
}

}  // namespace model::qwen4
