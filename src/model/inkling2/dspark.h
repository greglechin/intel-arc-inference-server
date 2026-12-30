#pragma once
// The launches of Inkling 2 Mini's own block drafter (DSpark, mtp.safetensors) on card r of N, for the kind that owns
// its flow (mqb/speculation/kinds/dspark): three layers over a block of eight rows, each beside the context it made
// of the model's four taps, then seven drafts in turn, each from the row's hidden state, the id before it and a
// recurrent state. Among cards the layers are shared as the model's are, and each draft is the better of the cards'
// best over their halves of the head.
#include <cstddef>
#include <cstdint>
#include <string>

#include "model/inkling2/decode.h"
#include "model/inkling2/share.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::inkling2 {

class Dspark final : public mqb::speculation::BlockHead {
 public:
  Dspark(Share& share, const Decode& decode) : s_(share), decode_(decode) {}
  static Shape shape_of(const Inkling2Desc& desc, const Part& part);
  Shape shape() const override { return shape_of(s_.desc, s_.part); }
  Memory memory(mqb::speculation::Request r) const override;
  void draft(const Memory& m, void* ctrl, const void* dctl, l0::CmdList& into) override;
  void follow(const Memory& m, const void* dctl, const void* taps, uint32_t rows, l0::CmdList& into) override;
  void prompt(const Memory& m, const void* taps, uint32_t pos, uint32_t n, void* scratch, size_t scratch_bytes,
              l0::CmdList& into) override;

 private:
  // A layer's K and V of the context in a request's memory.
  struct Context {
    void *k, *v;
    uint32_t ring;   // 0: by position
  };
  Context context(const Memory& m, uint32_t layer) const;
  const void* weight(const std::string& name) const { return s_.weight(name); }
  const void* fuse(uint32_t row) const;
  void* scratch(size_t offset) const { return at(s_.scratch.own_draft, offset); }
  // Every card's part of `rows` rows added into `sum`.
  void cross(const Into& into, uint32_t rows, const void* part, void* sum) const;
  void project(const Into& into, const std::string& name, uint32_t rows, const void* x, void* out, void* slab) const;

  Share& s_;
  const Decode& decode_;
};

}  // namespace model::inkling2
