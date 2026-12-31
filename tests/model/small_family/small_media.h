#pragma once
// The small test family's made-up side of media input (mqb/media_tower/units.h), for the tests of the flow a file goes through:
// a tower whose kernel is a host function on the Level Zero driver that is not there and really computes, so a wrong
// file, a row out of place or another request's rows give a wrong word.
//
// A file is a text. prepare() cuts its bytes into input rows of 8 values, one value a byte (the last row's rest zero);
// the tower turns each into one row of the prompt, the word the small model's embedding has for the id
// tower_ids() names: a prompt with the file reads like one with those ids in its place. "fake:refuse..." is refused,
// "fake:no memory..." has no room, "fake:fault..." fails as a lost card does, "fake:slow..." takes half a second; a text of more bytes than Bounds::most is refused by its header.
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "model/small_family/small_family.h"
#include "mqb/media_tower/units.h"

namespace small {

constexpr uint32_t kFilePad = kVocab - 2;   // the id a chat format would write once a file

class SmallUnits final : public mqb::media_tower::Units {
 public:
  explicit SmallUnits(FileOptions options = {}, const mqb::media_tower::Bounds& bounds = {});
  const mqb::media_tower::Info& info() const override { return info_; }
  mqb::media_tower::Probed probe(const mqb::media_tower::File& file) const override;
  mqb::media_tower::Input prepare(const mqb::media_tower::File& file) const override;
  mqb::media_tower::Tower::Memory memory() const override;
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context& card) const override;

 private:
  mqb::media_tower::Grid grid_of(size_t bytes) const;
  FileOptions options_;
  mqb::media_tower::Info info_;
};

mqb::media_tower::File file_of(std::string_view text, mqb::media_tower::Kind kind = mqb::media_tower::Kind::Image);
std::vector<uint32_t> tower_ids(std::string_view text);
// While on, the tower's kernel stands on its card; off, what stands goes on.
void hold_tower(bool on);

}  // namespace small
