#pragma once
// The form a layer's experts are stored in (int4, int3, int8, FP4 ...). The layer (mqb/blocks/expert_layer.h) knows in
// which order a step and a prompt chunk go through its experts. A form knows what one expert weighs, which binaries
// multiply by it over which grid, and which launches of its own stand around the products. One object a form, made at the
// start; it is asked while a list is recorded, never while one runs.
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "mqb/blocks/recorder.h"
#include "mqb/experts/cpu/expert.h"

namespace mqb::blocks {

// The experts as one card holds them.
struct ExpertWidths {
  uint32_t experts = 0, chosen = 0;   // of a layer; of a row
  uint32_t hidden = 0, inter = 0;     // a row; the card's part of an expert's inner width
  bool shared = false;                // one more expert takes every row
  bool split = false;                 // the inner width is cut among cards, each adds its part of the sum
  uint32_t slots() const { return chosen + shared; }
};

// What a step's products run over.
struct ExpertRows {
  // Each: row by row. Once: each distinct expert once for every row that chose it, found by the product itself.
  // Planned: the same from a plan made in front, for more rows or several requests'.
  enum class Order { Each, Once, Planned };
  uint32_t rows = 1;
  Order order = Order::Each;
  bool several = false;   // the rows of several requests
  bool table = false;     // the experts are read by their addresses, on the card or in host memory
  bool cpu = false;       // the CPU computes some of those in host memory
};

// A step's launches: the plan of the distinct experts, the first product, the second one, the rows' sums.
enum class ExpertPart { Plan, Up, Down, Finish };

struct ExpertStep;    // mqb/blocks/expert_layer.h: a step's rows, weights and room
struct ExpertChunk;   // ... a prompt chunk's

class ExpertFormat {
 public:
  virtual ~ExpertFormat() = default;

  struct Bytes {
    size_t up = 0, down = 0;
    size_t both() const { return up + down; }
  };
  virtual Bytes bytes(const ExpertWidths& w) const = 0;   // one expert's two blocks

  // What a layer's routed experts are asked for; a form that only a shared expert has answers none of it.
  //
  // A step: the binary, entry, work-group and grid of one of its launches. The arguments are the layer's, the same for
  // every form; `more_up` adds what this form's first product reads behind them.
  virtual Binding bind(ExpertPart, const ExpertStep&) const { throw none(); }
  virtual void more_up(const ExpertStep&, ArgList&) const {}
  // Launches of its own: on the rows in front of the first product, on the inner rows in front of the second.
  virtual void before_up(const ExpertStep&, Recorder&) const {}
  virtual void before_down(const ExpertStep&, Recorder&) const {}

  // A prompt chunk whose rows are sorted by expert: the rows as the first product reads them; then the products, to each
  // sorted row's output. True: the products of a chunk in two parts stop in front of the second one, and are called again
  // for the rest, words of another card landed.
  virtual void rows(const ExpertChunk&, Recorder&) const { throw none(); }
  virtual bool products(const ExpertChunk&, Recorder&) const { throw none(); }

  // What computes one on the CPU, bit for bit the card's; null: the card reads every expert itself.
  virtual const experts::cpu::Expert* on_cpu(const ExpertWidths&) const { return nullptr; }

 private:
  static std::logic_error none() { return std::logic_error("a form that no routed expert is stored in"); }
};

}  // namespace mqb::blocks
