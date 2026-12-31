#pragma once
// A model of two layers that plugs into model::ModelFamily (model/model_family.h) like a real one, for the tests of the
// components a model plugs into. It has no checkpoint and no OpenCL: its kernels are host functions on the Level Zero
// driver that is not there (l0/ze_null.h) and really compute, on one card, two and four, so a wrong page, a wrong row,
// a state of another request or a crossing out of step gives a wrong word. SmallText is the same arithmetic over a
// whole history, without cards, pages or lists: what every way through the components must write.
//
// What it has of what real models have:
//   - an attention layer whose K/V rows are split by heads over the cards and lie in the pool's pages; its sum
//     crosses between the cards through one landing, and the other cards start to read behind card 0's event
//   - routed experts beside it, a part of each on every card, half of them in host memory; their sums cross with the
//     attention's (small_experts.h); idle card memory holds those meanwhile. With Options::host_experts the CPU computes those of a request's own steps
//   - a recurrent layer: a state with a part whole on every card and a part split by heads; a step of several rows
//     leaves a state a row, and what a request keeps chooses one
//   - a head split over the cards: the best id with its value, further ones from a list that rides behind the step
//   - lists for 1, 4, 8 and 16 rows: a request's own, one bound to the state of two requests, one that takes any
//     requests through its table; one a deterministic copy leaves out; one in two variants; draft trees
//   - a table of the requests' pages in card memory, from which its kernels take a row's page
//   - keeping rows by a Keep list ("small"), or deferred ("small-defers"): the request's next step brings its state up
//     to date first, or its Settle list does before the state is read
//   - K/V rows in two widths
//   - pages of its own behind the pool's that it lends and takes back (FamilyCard::lend_pages)
//   - a prompt pass (mqb/prefill/units.h) of one unit a chunk on one card, two on several, three where a chunk's rows
//     are cut between the cards: the attention sums cross to the cards that finish the rows, the finished rows to all.
//     A request's state at a snapshot point is copied into one of a few images that go round, or read where it lives
//   - taps for a drafter (mqb/speculation/speculation_engine.h, Taps): of every row a step or a prompt call computes
//     two slots, what the first layer read and the recurrent state behind it, on every card; a kept path of a draft
//     tree has them in order once its Keep list has run ("small-defers" taps no tree). What a drafter keeps by position
//     (CopyAsk::Taps::row_bytes) lies on the pool's pages beside the K/V rows, and is saved and loaded with them
//   - a drafting layer of its own (StepHead), up to three drafts a request in lists of 1 and 4 rows: it reads the
//     history back out of the K/V rows, so its draft is SmallText::draft() only where every kept row is in its place.
//     "small-last": it lies whole on the last card, which writes each step's hidden rows into the others and signals an
//     event of the copy behind them; every card ranks its share of the head
//   - a made-up tower for files (small_media.h), whose rows it reads as the words of its own embedding
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/model_family.h"
#include "model/small_family/small_rows.h"
#include "mqb/mnemosyne/kv_form.h"

// It stands behind the registry (model/registry.h) like any model: a program that links small_registry.cc finds it
// there by a checkpoint whose model_type is one of the three names above.
namespace small {

constexpr uint32_t kVocab = 64, kHeads = 4, kBlock = 16, kMaxRows = 16, kMaxPages = 16;
constexpr uint32_t kPage = mqb::mnemosyne::kKvPage;   // the positions of a K/V page: the pool's, the same for every model
constexpr uint32_t kPromptRows = 32, kPromptRequests = 4, kLanes = 4, kImages = 4;   // of a prompt chunk
constexpr uint32_t kLends = 6, kLendsLast = 2;   // pages it lends the pool in all, and its last card at once
constexpr uint32_t kTapHidden = 2, kDraftDepth = 3, kDraftRows = 4;

// Its made-up side of media input (small_media.h): the files it takes and what a test sets of its tower.
struct FileOptions {
  mqb::media_tower::Kind kind = mqb::media_tower::Kind::Image;
  uint32_t run_files = 1;
  uint32_t width = kTapHidden;   // that Info names: of a row, as the small model reads it
  uint32_t usual_rows = 4;
  uint32_t columns = 0, line = 0;   // the rows of a line of a file's grid and the id between two of them; 0: its rows follow each other
  uint64_t most = 512;           // bytes of a file, unless the start asks for fewer
  uint64_t host_bytes = 1000;    // a file's, as its header says
  size_t weights = 4 * kVocab;   // of the tower: at least its table's
  std::string identity = "small";
  std::function<void(std::string_view)> preparing{};   // called in prepare(), on the request's thread
};

struct Options {
  bool defers = false;   // kept rows wait for the request's next step or its Settle list; else a Keep list takes them
  bool drafts_last = false;   // among several cards the drafting layer lies whole on the last one
  // The images of a state at a snapshot point the prompt pass has in turn, at most kImages, for joined chunks at least
  // the lanes; 0: none, the walk ends at the point.
  uint32_t images = kImages;
  FileOptions files{};
  bool pool_experts = false;  // memory the pool borrows holds experts between its loans; else a prompt chunk's buffers do
  bool host_experts = false;  // the CPU computes the experts in host memory for the lists of one request, while some are there
  IdRows* host_rows = nullptr;   // the ids of a prompt's rows come from here (it outlives the copy); null: with the words
  bool int8_by_room = false;  // its last card multiplies a product in int8 the model does not name: refused
  uint32_t far = 0;           // from this position on its rows have another form, in every list (model::ListRow::far); 0: none
  bool tree_kernels = true;   // false: a build without them, which has no Tree list whatever a copy asks for
};

class SmallFamily final : public model::ModelFamily {
 public:
  explicit SmallFamily(Options options = {});   // also gives the stand-in driver its kernels
  const model::FamilyInfo& info() const override { return info_; }
  bool takes(const model::CheckpointFacts& checkpoint) const override { return checkpoint.model_type == info_.name; }
  model::CrossingAsk crossings(const model::CopyAsk& ask, uint32_t cards) const override;
  model::FamilyCard::Memory plan(const model::CheckpointFacts& checkpoint, const model::CopyAsk& ask, uint32_t rank,
                                 uint32_t cards) const override;
  std::vector<std::unique_ptr<model::FamilyCard>> cards(std::span<l0::Context* const> ctx,
                                                        const model::CheckpointFacts& checkpoint,
                                                        const model::CopyAsk& ask,
                                                        std::span<const model::CardSeat> seats) const override;
  std::unique_ptr<mqb::media_tower::Units> media(const mqb::media_tower::Ask& ask) const override;

 private:
  Options options_;
  model::FamilyInfo info_;
};

// The `nth` crossing sent between two cards from now on never arrives, by a step or a drafter: its reader says so in
// the card's failure words, as a kernel does that has polled long enough. sends_to_lose(): how many are still to come
// up to that one; 0: it is lost.
void lose_send(uint32_t nth);
uint32_t sends_to_lose();
// A prompt call that reads `id` fails from now on (kVocab: none does): refused before it touches a request, by an error
// that names none, or `half_way` through its walk. spoiled(): the calls that did, by their runs.
void spoil_prompts(uint32_t id, bool half_way);
std::span<const uint32_t> spoiled();
// The steps whose list hands experts off to the CPU, every copy's together.
uint32_t steps_handed_off();
// Whether a copy of it has pages to lend (at first it has).
void lends_pages(bool on);

// The model's words for a history, computed over the whole of it.
class SmallText {
 public:
  explicit SmallText(model::KvForm kv = model::KvForm::Bf16) : kv_(kv) {}
  // The `n` best ids after `history`, best first.
  std::vector<uint32_t> best(std::span<const uint32_t> history, uint32_t n = 1) const;
  // What the model's drafting layer proposes behind `history`: the model's own next id, but where draft_right() says
  // no it is another one.
  uint32_t draft(std::span<const uint32_t> history) const {
    return best(history)[0] ^ uint32_t(!draft_right(history.size()));
  }
  static bool draft_right(size_t positions) { return positions % 5 != 3; }
  // The two slots of the tap row of the last id of `history`, each kTapHidden bf16 values read as one word.
  std::array<uint32_t, 2> taps(std::span<const uint32_t> history) const;
  // `history` and the `n` ids the model writes behind it.
  std::vector<uint32_t> write(std::vector<uint32_t> history, uint32_t n) const;

 private:
  model::KvForm kv_;
};

}  // namespace small
