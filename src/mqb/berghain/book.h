#pragma once
// The price book: what a list, a draft pass and a prompt call take, in ms. The start is what the parts state at the
// load (shipped times); over it lies the server's own time, kept as the ratio to the shipped one by list, number of
// requests and depth. Of a cell's last 16 calls the one a third from the fastest counts: a call runs beside other
// work only ever slower. One book a copy, for every model.
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <vector>

#include "mqb/berghain/parts.h"

namespace mqb::berghain {

class Book {
 public:
  static constexpr uint32_t kKeep = 16, kEnough = 4;
  // Learns from the calls where a row's bits do not depend on its list (CardFacts::rows_free); else the shipped times
  // are its figures.
  Book(const CardFacts& cards, std::span<const SourceFacts> sources, const PromptFacts& prompts);

  // A round as its lists see it: its requests, whether exactly one runs and its rows lie in order (the lists for one
  // request count then), the mean position of the requests, by which times go, and the deepest, which a list must be
  // built for.
  struct Shape {
    uint32_t requests = 0;
    bool one_in_order = false;
    uint32_t depth = 0, deepest = 0;
    bool parted = false;     // one of several lists of its step
  };
  struct Pick {
    int list = -1;           // < 0: the build has none
    double ms = 0;
    bool untimed = false;    // timed too seldom on this server to trust its figure
  };
  // Every list with a time that serves the shape, of trees or of chains, the cheapest first.
  void lists(const Shape& shape, bool trees, std::vector<Pick>& out) const;
  // Whether a list takes this deal: `rows[i]` rows, the pending id among them, for the round's i-th request, which may
  // write `room[i]`.
  bool takes(int list, std::span<const uint32_t> rows, std::span<const uint32_t> room) const;
  // Whether a deal it takes is one it can run: a `whole` list runs none that leaves rows of it over.
  bool fills(int list, std::span<const uint32_t> rows) const;
  // The rows a list has for the round's i-th request where each has a place of its own; UINT32_MAX: they are any request's.
  uint32_t share(int list, size_t i) const {
    const ListFacts& l = facts(list);
    return l.deal.size() > 1 ? l.deal[i] : UINT32_MAX;
  }
  // The cheapest list that takes the deal.
  Pick list(const Shape& shape, bool trees, std::span<const uint32_t> rows, std::span<const uint32_t> room) const;
  // Of the requests of a round, in the order of their numbers, the most that one list takes a row each of, by index and
  // in that order; the cheapest list's where several take as many. Empty: none takes any.
  struct Stand {
    uint32_t pos = 0, room = 0;
    bool in_order = false;
  };
  std::vector<uint32_t> together(std::span<const Stand> of) const;
  // The passes of one draft of `source` (Drafters::passes) at mean position `depth`; below 0: more passes than a round
  // may hold, or one without a time.
  double pass(uint32_t source, std::span<const PassRows> passes, uint32_t depth) const;
  // A prompt call of `rows` rows whose deepest position is `depth`.
  double prompt(uint32_t rows, uint32_t depth) const;
  // The most rows of a prompt call from position `pos` on that fit `ms`, a multiple of the grid (0: none do).
  uint32_t prompt_rows(double ms, uint32_t pos) const;
  // The fewest rows of a prompt call from position `pos` on that are read at `share` of the most rows a ms any call
  // reads, a multiple of the grid.
  uint32_t prompt_rows_at(double share, uint32_t pos) const;
  double rest() const { return cards_.rest_ms; }

  // Whether the list, or a pass of the draft, runs for the first time on this server, said once: that call takes about
  // twice its time on the cards, so its time says nothing of the next ones, nor of what its round is worth.
  bool first_list(int list) { return ran_.insert(uint64_t(list)).second; }
  bool first_pass(uint32_t source, std::span<const PassRows> passes);

  // What a call took on this server.
  void list_took(int list, const Shape& shape, double ms);
  void pass_took(uint32_t source, std::span<const PassRows> passes, uint32_t depth, double ms);
  void prompt_took(uint32_t rows, uint32_t depth, double ms);
  bool learns() const { return cards_.rows_free; }
  const ListFacts& facts(int list) const { return cards_.lists[size_t(list)]; }
  const CardFacts& cards() const { return cards_; }
  std::span<const SourceFacts> sources() const { return sources_; }
  const PromptFacts& prompts() const { return prompts_; }

 private:
  struct Cell {
    std::array<float, kKeep> ratio{};
    uint32_t n = 0;
    double figure = 0;   // 0: not enough calls yet
    void add(double r);
  };
  enum Kind : uint32_t { kList, kPass, kPrompt };
  // A cell of `kind` and `what` (a list, a source, a prompt call's size) by requests and depth.
  static uint64_t key(Kind kind, uint32_t what, uint32_t requests, uint32_t depth);
  double learned(uint64_t cell) const;   // the ratio to the shipped time
  void took(uint64_t cell, double shipped, double ms);
  double list_shipped(int list, const Shape& shape) const;
  double pass_shipped(uint32_t source, std::span<const PassRows> passes, uint32_t depth) const;
  double prompt_shipped(uint32_t rows, uint32_t depth) const;
  CardFacts cards_;
  std::vector<SourceFacts> sources_;
  PromptFacts prompts_;
  std::vector<uint32_t> prompt_points_;   // the rows of the prompt call's measured points, rising
  std::map<uint64_t, Cell> cells_;
  std::set<uint64_t> ran_;   // the lists and the passes that have run
  std::map<uint64_t, double> last_;   // by kind and what: the figure of the cell that filled last, for cells without
};

// A shipped time at (rows, requests, depth) from measured points: the points of these rows, of the nearest number of
// requests that has some, on the line through the two nearest depths (past the ends: the end's line; one point: it).
// 0: no point of these rows.
double shipped_ms(std::span<const Timed> points, uint32_t rows, uint32_t requests, uint32_t depth);

}  // namespace mqb::berghain
