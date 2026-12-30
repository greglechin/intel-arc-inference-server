#pragma once
// The two forms Inkling 2 Mini's experts are stored in, a layer at a time, as mqb/blocks/expert_format.h asks for them:
// NVFP4 (4-bit floats in blocks of 16 under an 8-bit float scale) and MXFP8 (8-bit floats in blocks of 32). The binaries
// are those of src/kernels/experts/.
#include "common/expert_fp.h"
#include "mqb/blocks/expert_layer.h"

namespace model::inkling2 {

class FpExperts final : public mqb::blocks::ExpertFormat {
 public:
  explicit constexpr FpExperts(common::ExpertFpFormat fp) : fp_(fp) {}
  Bytes bytes(const mqb::blocks::ExpertWidths& w) const override;
  mqb::blocks::Binding bind(mqb::blocks::ExpertPart part, const mqb::blocks::ExpertStep& s) const override;
  void rows(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;
  bool products(const mqb::blocks::ExpertChunk& c, mqb::blocks::Recorder& to) const override;

 private:
  common::ExpertFpFormat fp_;
};

const mqb::blocks::ExpertFormat& expert_form(common::ExpertFpFormat fp);

}  // namespace model::inkling2
