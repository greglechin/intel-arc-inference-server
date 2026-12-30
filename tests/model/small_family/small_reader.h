#pragma once
// A model that does not write, for the tests of what such a model goes through: it reads a request's rows once, in sets
// behind a state, hands rows back and answers on a route of its own. Like the small family beside it (small_family.h) it
// has no checkpoint and no OpenCL: its kernels are host functions on the driver that is not there, and they compute, so
// a row that sees another set, another request or a file's rows out of place gives another answer. SmallReading is the
// same arithmetic without cards.
//
// Its route, POST /v1/small: {"state": [ids], "questions": [[ids], ...], "a_run": questions a run (2), "file": text,
// "prefix": bool}. A question's answer is the id of kAsked its last row's logits rank first. The file's bytes are rows
// ahead of the state. An array of such requests is answered by an array.
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "model/model_family.h"

namespace small {

constexpr uint32_t kReaderVocab = 64, kReaderWidth = 4, kReaderRows = 64, kReaderRequests = 8, kReaderQuestions = 8;
constexpr uint32_t kReaderPad = 63;                          // the id a file's rows stand at
constexpr std::array<uint32_t, 5> kAsked{3, 17, 40, 8, 61};   // the ids a question is answered with

class SmallReader final : public model::ModelFamily {
 public:
  SmallReader();   // also gives the stand-in driver its kernels
  const model::FamilyInfo& info() const override { return info_; }
  bool takes(const model::CheckpointFacts& checkpoint) const override { return checkpoint.model_type == info_.name; }
  model::CrossingAsk crossings(const model::CopyAsk&, uint32_t) const override { return {}; }
  model::FamilyCard::Memory plan(const model::CheckpointFacts& checkpoint, const model::CopyAsk& ask, uint32_t rank,
                                 uint32_t cards) const override;
  std::vector<std::unique_ptr<model::FamilyCard>> cards(std::span<l0::Context* const> ctx,
                                                        const model::CheckpointFacts& checkpoint,
                                                        const model::CopyAsk& ask,
                                                        std::span<const model::CardSeat> seats) const override;
  std::unique_ptr<model::Routes> routes(const model::CheckpointFacts& checkpoint,
                                        std::span<mqb::media_tower::Units* const> media) const override;

 private:
  model::FamilyInfo info_;
};

// The model's rows, computed over a whole run: `file[i]`, where given, stands in place of row i's id.
class SmallReading {
 public:
  SmallReading(std::span<const uint32_t> ids, std::span<const int32_t> sets, std::span<const uint32_t> file = {});
  uint16_t hidden(uint32_t row, uint32_t k) const { return hidden_of(rows_.at(row), k); }
  uint16_t logit(uint32_t row, uint32_t id) const { return logit_of(rows_.at(row), id); }

  // A row from the one it follows, and what is read of it. A logit is a bf16 value of 1 and up, so logits rank as their
  // bits do.
  static constexpr uint32_t step(uint32_t before, uint32_t in) { return (before ^ in * 0x9E3779B1u) * 31 + 7; }
  static constexpr uint16_t hidden_of(uint32_t row, uint32_t k) { return uint16_t((row * (2 * k + 1)) >> 13); }
  static constexpr uint16_t logit_of(uint32_t row, uint32_t id) {
    const uint32_t v = (row ^ id * 0x85EBCA6Bu) * 0xC2B2AE35u;
    return uint16_t(0x3F80 + (v >> 23));
  }

 private:
  std::vector<uint32_t> rows_;
};
// What a file's byte is in place of its row's id.
constexpr uint32_t file_in(uint16_t value) { return 0x10000u + value; }

}  // namespace small
