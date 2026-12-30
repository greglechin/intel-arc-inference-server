#include "kernels/media/kernels.h"
#include "mqb/media_tower/image/tower.h"

#include <format>
#include <stdexcept>

namespace mqb::media_tower::image {

void Vit::record(std::span<const media_tower::Input* const> inputs, std::span<uint16_t* const> out, l0::CmdList& list,
                 std::vector<Stage>* stages) {
  if (inputs.size() != 1 || out.size() != 1)
    throw std::invalid_argument("vision tower: a run takes one picture, not " + std::to_string(inputs.size()));
  const media_tower::Input& in = *inputs[0];
  constexpr uint32_t m = kernels::media::kMerge;
  if (in.grid.rows() == 0 || in.grid.h % m != 0 || in.grid.w % m != 0 || in.grid.rows() != in.out.rows() * m * m ||
      in.grid.rows() > rows_ || in.values.size() != size_t(in.grid.rows()) * in.dim)
    throw std::invalid_argument(std::format("vision tower: a picture of {} x {} x {} patches with {} values for {} rows; "
                                            "the tower takes whole {} x {} blocks of at most {} patches", in.grid.t,
                                            in.grid.h, in.grid.w, in.values.size(), in.out.rows(), m, m, rows_));
  Walk walk(card_, list, kernels_, scratch_.ptr(), at_, host_);
  picture(in, out[0], walk, stages);
}

}  // namespace mqb::media_tower::image
