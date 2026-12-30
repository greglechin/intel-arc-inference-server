#pragma once
// A model's weights as a table (docs/13-loader.md): a line names one buffer of the plug-in, the checkpoint's tensors that
// fill it, the forms it accepts them in and how the cards of a copy share it. The table (table.h) resolves the lines
// against a checkpoint, so a plan asks it for bytes, and the process (load.h) reads, packs and sends what it says.
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/expert_fp.h"
#include "l0/memory.h"
#include "mqb/loader/named.h"

namespace mqb::loader {

// What a file holds (encodings/): a plain tensor; GPTQ words with a scale a group; packed fractional 4-bit codes with a
// scale and an offset a group of 256; experts in NVFP4, MXFP8 or MXFP4; bf16 values that stand for MXFP8, unrounded
// beside the fp32 scales they were trained with, a power of two for 32 inputs.
enum class Encoding : uint8_t { Plain, Gptq, Fq4, ExpertFp, Qscale };
// What a kernel reads (forms/), K inputs and N outputs:
//   Raw, F32      rows as they are; bf16 rows widened to fp32
//   Bf16Tiles     [N/16][K/8][8 k][16 n];  Bf16Turned [K][N]
//   Columns       GPTQ words [K/8][N] (8-bit: [K/4][N]) and, a plane of their own, f16 scales [K/64][N]
//   Tiles         [N/16][K/64] tiles of a group's codes and its f16 scales: 136 words at 4 bits, 104 at 3, 264 at 8
//   Int8Rows      [16 k][16 n] tiles and an fp32 scale a row; k-major at an output head's width (forms/int8_rows.h)
//   Int8Groups    the same tiles, n-major, and an f16 scale for 32 inputs of a row
//   Fq4Columns    codes [K/8][N], scales and offsets f16 [K/256][N]: three planes;  Fq4Rows  the file's rows
//   FpTiles       [N/16][K/64] tiles of codes and block scales (common/expert_fp.h), NVFP4 with the matrix's outer scale behind them
//   Coarse2       two bits a weight, 72 words a tile and group
enum class Form : uint8_t {
  Raw, F32, Bf16Tiles, Bf16Turned, Columns, Tiles, Int8Rows, Int8Groups, Fq4Columns, Fq4Rows, FpTiles, Coarse2,
};
// The arithmetic between the two, on whole rows of the file, so a card's codes and scales are one card's (makings/):
// bf16 widened as it is, as 1 + w, as 1 + w rounded to bf16, as -exp(w); int8 with a scale a row or 32 inputs; int4 by
// rounding; int4 as the bf16 values it stands for; E4M3 by rounding a value over its block's scale, ties to even.
enum class Making : uint8_t { None, Widen, OnePlusW, OnePlusWBf16, NegExp, Int8Row, Int8Group32, RtnInt4, Bf16OfInt4, RtnE4m3 };
// Card r of N: all of it; run r of each part's outputs; run r of the inputs.
enum class Split : uint8_t { Whole, Outputs, Inputs };
// Parts behind one another; in turns of 16 outputs; one tensor whose rows are two linears' in turns of one, laid in
// turns of 16.
enum class Fuse : uint8_t { Concat, Turns16, Pairs16 };
enum class Place : uint8_t { Card, Host };   // card memory; pinned host memory every card reads

// An encoding a line accepts, and what the card then holds.
struct Way {
  Encoding in{};
  Form out{};
  Making making = Making::None;
  uint32_t bits = 4;                       // Gptq: 3, 4 or 8
  std::string_view dtype = "BF16";         // Plain: the tensor's type
  common::ExpertFpFormat fp = common::ExpertFpFormat::Nvfp4;   // FpTiles: which
};
inline std::string_view fp_name(common::ExpertFpFormat fp) {
  return fp == common::ExpertFpFormat::Nvfp4 ? "NVFP4" : fp == common::ExpertFpFormat::Mxfp8 ? "MXFP8" : "MXFP4";
}
// Of the whole model: the inputs, each part's outputs, the outputs with zero rows behind the parts' (0: none), the
// items that lie one behind the other, an expert each, and the inputs with zeros behind them (0: none; Bf16Turned).
struct Dims {
  uint32_t K = 0;
  std::array<uint32_t, 6> N{};
  uint32_t pad_to = 0, items = 1, pad_k = 0;
};
struct Share {
  uint32_t rank = 0, cards = 1;
};
// A card's part where the three splits do not give it: runs of the parts' rows in an order, the inputs [k0, k1) (k1 0:
// all of them), and the outputs with zero rows behind them.
struct Cut {
  struct Run {
    uint32_t part, first, n;
  };
  std::vector<Run> outputs{};
  uint32_t k0 = 0, k1 = 0, pad_to = 0;
};
// A tensor holds blocks of rows one behind the other (`blocks`: the rows of each), and the tensor beside it one more of
// `beside` rows (0: there is none): a card takes its run of each.
inline Cut run_of_each(Share at, std::initializer_list<uint32_t> blocks, uint32_t beside = 0) {
  Cut c;
  uint32_t from = 0;
  for (const uint32_t n : blocks) {
    c.outputs.push_back({0, from + at.rank * (n / at.cards), n / at.cards});
    from += n;
  }
  if (beside != 0) c.outputs.push_back({1, at.rank * (beside / at.cards), beside / at.cards});
  return c;
}

// A buffer as the kernels are handed it: a form's one to three planes, each an allocation. A plane whose place is
// given before the load is filled there.
struct Slot {
  struct Plane {
    void* at = nullptr;
    size_t bytes = 0;
    std::shared_ptr<l0::Mem> own;
  };
  std::array<Plane, 3> plane;
  Way way{};
  uint32_t K = 0, N = 0;
  Place place = Place::Card;
  bool filled = false;   // its bytes are there, another copy's in host memory: a load leaves them

  void* ptr() const { return plane[0].at; }
  void* scales() const { return plane[1].at; }
  void* offsets() const { return plane[2].at; }
  template <class T>
  T* as() const {
    return static_cast<T*>(plane[0].at);
  }
  size_t bytes() const { return plane[0].bytes + plane[1].bytes + plane[2].bytes; }
  explicit operator bool() const { return plane[0].at != nullptr; }
};
inline uint8_t* at(const Slot& s, size_t off) { return s.as<uint8_t>() + off; }

// G: the group of slots a table fills (the model's, a layer's); D: what its sizes follow from.
template <class G, class D>
struct Line {
  Slot G::* to = nullptr;
  bool behind = false;             // in one allocation with the line before it in the same slot, behind it
  std::string_view from{};         // the file's tensors, parts apart by '|', which name their last component only; {l}:
                                   // the group's number, {e}: the item's. A linear by its prefix, `.weight` left out
  std::span<const Way> ways{};     // the first one the file has
  Split split = Split::Whole;
  Fuse fuse = Fuse::Concat;
  Dims (*dims)(const D&) = nullptr;
  Cut (*cut)(const D&, Share, uint32_t number) = nullptr;
  Place place = Place::Card;
  Slot G::* aside = nullptr;       // the items that do not lie on the card (Residence), in host memory
  Slot G::* of = nullptr;          // made from this slot's bytes, not from a file
  // no tensor's rows: `bytes_of` bytes the plug-in computes, from the tensors `from` names where it reads any
  size_t (*bytes_of)(const D&) = nullptr;
  void (*made)(const D&, const Named&, std::span<std::byte>) = nullptr;
  std::vector<std::string> (*reads)(const D&) = nullptr;   // more tensors `made` reads, by the table's whole names
  bool (*when)(const D&) = nullptr;   // null: always
  uint32_t align = 4;              // of each of its planes in a slot several lines share
};

}  // namespace mqb::loader
