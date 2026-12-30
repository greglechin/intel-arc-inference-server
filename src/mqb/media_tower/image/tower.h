#pragma once
// An image tower on its card (mqb::media_tower::Tower), what every one holds alike: its scratch, its kernels, the filling of
// its weights and the check that a picture is of the size the scratch was made for. A tower brings its table and its
// launches.
#include <cstdint>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "mqb/media_tower/image/walk.h"
#include "mqb/media_tower/units.h"

namespace mqb::media_tower::image {

class Vit : public media_tower::Tower {
 public:
  void record(std::span<const media_tower::Input* const> inputs, std::span<uint16_t* const> out, l0::CmdList& list,
              std::vector<Stage>* stages) final;
  Memory memory() const final { return {weights_, scratch_.size()}; }

 protected:
  // `rows`: the patches of the largest picture.
  Vit(l0::Context& card, const Scratch& at, uint32_t rows)
      : card_(card), kernels_(card), scratch_(card, l0::MemKind::Device, at.bytes), at_(at), rows_(rows) {}
  // The slots of the tower's table read onto its card, before anything is recorded.
  void load(loader::Table table) {
    fill(table, card_, "image tower");
    weights_ = table.bytes(loader::Place::Card);
  }
  // The launches of one picture, `in.grid` patches of `in.dim` values, its rows to `out`.
  virtual void picture(const media_tower::Input& in, uint16_t* out, Walk& walk, std::vector<Stage>* stages) = 0;

 private:
  l0::Context& card_;
  mqb::prefill::KernelCache kernels_;
  l0::Mem scratch_;
  size_t weights_ = 0;
  Scratch at_;
  uint32_t rows_;
  std::vector<uint16_t> host_;   // what the last record() staged: its list reads it
};

}  // namespace mqb::media_tower::image
