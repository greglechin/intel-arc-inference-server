#pragma once
// A layer of routed experts, once for every model: for a step, a list of rows, rows of several requests and a prompt
// chunk, on one card or a card among several. The order of a step: route, the hand-off of the experts the CPU computes,
// the plan of the distinct experts, the two products, the rows' sums. A model gives widths, weights, room and its
// router; the experts' form is an ExpertFormat. What reads the sums (a residual, a convolution) is the model's: the last
// launch is handed to it.
//
// A route row is ExpertStep::kRouteWords words of 32 bits. The first ExpertWidths::chosen are the ids of its experts,
// which the sort, the CPU's side and every form read. The words behind them are the router's and the finish's own.
#include <cstdint>
#include <functional>

#include "mqb/blocks/expert_format.h"
#include "mqb/blocks/experts.h"
#include "mqb/experts/ahead.h"
#include "mqb/experts/host.h"

namespace mqb::blocks {

struct ExpertWeights {
  const void *up = nullptr, *down = nullptr;                 // the layer's experts, one behind the other
  const void *shared_up = nullptr, *shared_down = nullptr;   // null: no shared expert
  const void* table = nullptr;   // each expert's two addresses (mqb/experts/tier.h); null: all lie in `up` and `down`
  const ExpertFormat* format = nullptr;
  const ExpertFormat* shared_format = nullptr;               // null: the others'
  const void* up8 = nullptr;     // the first product's matrices for a chunk's int8 rows; null: `up`
  // What the products take: the matrices, or the table's row of each product.
  const void* first() const { return table ? table : up; }
  const void* second(const ExpertWidths& w) const {
    return table ? static_cast<const uint8_t*>(table) + size_t(w.experts) * 8 : down;
  }
};

// The card memory a step's rows pass through.
struct ExpertRoom {
  void *route = nullptr, *plan = nullptr;   // each row's experts and their weights; the distinct ones and their rows
  void *inner = nullptr, *parts = nullptr;  // the rows between the products; each slot's output
  void* turned = nullptr;                   // the rows as the form's own launch in front of the first product leaves them
};

// Where two cards leave each other words: each writes the other's `in` as its own `out`, and waits `spins` rounds.
struct ExpertMail {
  void *out = nullptr, *in = nullptr, *state = nullptr;
  uint32_t spins = 0, rank = 0;
};

struct ExpertStep {
  static constexpr uint32_t kRouteWords = 32;
  ExpertRows rows{};
  ExpertWidths widths{};
  ExpertWeights weights{};
  ExpertRoom room{};
  const void* in = nullptr;                 // the rows, bf16
  void* out = nullptr;                      // the rows' sums
  const void* cut = nullptr;                // the words that name rows nobody asked for; null: none
  const ExpertMail* sums = nullptr;         // the finish exchanges the cards' parts itself; null: it does not
  const ExpertMail* inner = nullptr;        // ... and a form's launch between the products its words
  experts::Host::Channel cpu{};             // with rows.cpu
  // A model's own launches between the route and the products, which `in` and the route's words must outlive: work that
  // the CPU's experts are computed beside, where the layer reads the same rows as it. None: nothing stands there.
  std::function<void()> between{};
};

// A prompt chunk's rows through the layer. The buffers a form does not use stay null.
struct ExpertChunk {
  // Whole, or in two parts with another chunk's launches between the products, or words that cross between the cards on
  // their copy engines (ExpertFormat::products): the first part leaves what the second needs in rows that nothing writes between them.
  enum class Part { Whole, First, Second };
  Part part = Part::Whole;
  uint32_t rows = 0;
  bool int8 = false;                        // the products take int8 rows
  ExpertWidths widths{};
  ExpertWeights weights{};
  ExpertShape shape{};
  ExpertSort sort{};
  ExpertTable table{};
  uint32_t listed = 0;                      // the work items the sort writes, shape.items(rows) or more
  const void *in = nullptr, *routes = nullptr;
  void* gathered = nullptr;                 // the sorted rows, for a first product that does not read them in place
  void* turned = nullptr;                   // the chunk's rows as the form's own launch leaves them
  void* inner = nullptr;                    // the sorted rows between the products
  void* inner_kept = nullptr;               // First: where the second part looks for them; null: in `inner`
  bool inner_f32 = false;                   // fp32 until the form makes them int8
  void* out = nullptr;                      // the sorted rows' outputs
  // int8: the rows with their scales, and whether the launches in front of the layer made them already.
  Int8Rows in8{}, turned8{}, inner8{};
  bool in8_made = false, turned8_made = false;
  std::function<Int8Rows()> make_in8{};     // a model's own launches for the former; none: the form's
  bool shared_apart = false;                // the launch behind the layer computes the shared expert's second product
  const void* activation = nullptr;         // the first product's table for it, where its binary reads one
  const ExpertMail* words = nullptr;        // a form's words between the products, `words_sent` this card's in two parts
  void* words_sent = nullptr;
  experts::Reader* ahead = nullptr;         // the experts in host memory read ahead of the chunk; null: in place
  uint32_t layer = 0;                       // ... the layer's number there

  uint32_t tiles() const { return shape.tiles(rows); }
  uint32_t sorted() const { return tiles() * shape.tile; }
  uint32_t items() const { return shape.items(rows); }
};

// How a row finds its experts: the launch from the router's logits to the route rows.
struct ExpertRouter {
  Binding bind{};
  const void *logits = nullptr, *bias = nullptr;   // bias null: the router has none
};

struct ExpertLayer {
  // The launch that leaves the rows' sums, with its first arguments: the second product where it sums a row's experts
  // itself, else the finish over the parts. The model adds what it reads behind them and launches it, at once or later
  // as a part of its next launch.
  using Finish = std::function<void(const Binding&, const ArgList&)>;

  static void step(const ExpertStep& s, const ExpertRouter& router, Recorder& to, const Finish& finish);

  // The rows sorted by their experts (the router's rows stand in `routes`), then every sorted row's output; the rows'
  // sums over it are the model's launch behind. True: as ExpertFormat::products, the second part is still to come.
  static bool chunk(ExpertChunk c, Recorder& to);
};

}  // namespace mqb::blocks
