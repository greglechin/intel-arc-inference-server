#pragma once
// A share of a model that does not write (FamilyInfo::writes false): what FamilyCard asks of a model whose requests go
// on id by id, answered with nothing. Such a model brings its prompt units, which hand rows back
// (mqb::prefill::PromptUnits::read), its image rows and its memory. Its copy has the components of any other: the card engine
// over an empty table, a pool of no pages, no drafter.
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "model/model_family.h"
#include "mqb/speculation/speculation_engine.h"

namespace model {

class ReaderCard : public FamilyCard, private mqb::speculation::Taps {
 public:
  std::span<const ListRow> lists() const final { return {}; }
  std::vector<ListWords> words(const ListKey&) final { none(); }
  uint32_t record(const ListKey&, uint32_t, l0::CmdList&) final { none(); }
  uint32_t set_step(const ListKey&, std::span<const StepRun>) final { none(); }
  StepRows step_rows(const ListKey&, uint32_t) final { none(); }
  void keep(std::span<const Kept>, std::vector<ListKey>&) final { none(); }
  // a request holds nothing on the cards behind its call
  void state_pieces(uint32_t, uint32_t, bool, bool, std::vector<mqb::mnemosyne::CopyPiece>&) final {}
  void kv_pieces(uint32_t, uint32_t, std::span<const uint32_t>, bool, std::vector<mqb::mnemosyne::CopyPiece>&) final {}
  void page_pieces(uint32_t, uint32_t, std::vector<mqb::mnemosyne::CopyPiece>&) final {}
  size_t state_bytes() const final { return 0; }
  size_t kv_row_bytes() const final { return 0; }
  uint64_t kv_key() const final { return 0; }
  void placed(uint32_t, uint32_t, uint32_t) override {}
  mqb::speculation::Taps& taps() final { return *this; }

 private:
  [[noreturn]] static void none() { throw std::logic_error("a model that does not write has no lists"); }
  // it gives a drafter nothing
  mqb::speculation::TapRows rows() const final { return {}; }
  bool here() const final { return false; }
  const void* step_taps(const ListKey&) const final { return nullptr; }
  uint32_t most_step_rows() const final { return 0; }
  mqb::speculation::Embedding embedding() const final { return {}; }
  mqb::speculation::Head head() const final { return {}; }
  const CardSeat::Landing* landing(uint32_t) const final { return nullptr; }
  uint32_t max_len() const final { return 0; }
  uint32_t requests() const final { return 0; }
};

}  // namespace model
