#pragma once
// A profile's sums over the lists a card ran, a step's or a prompt's: one row a kernel and binary, one a layer, each with its launches and
// their time on the card.
#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "l0/event.h"
#include "mqb/engine/card/card.h"

namespace mqb::engine {

struct LaunchTimes {
  struct Row {
    std::string name;
    size_t launches = 0;
    double us = 0.0;
  };
  std::vector<Row> kernels, layers;   // in the order they first ran; "--": the launches of no layer
  std::vector<Row> each;              // every launch of one run, "<layer> <kernel> <binary>", summed over the runs
  // The time in which nothing ran on the card ahead of a launch of a kernel, behind one of another: where a list waits
  // (another card's rows, the host), and the gap from a launch to the next. "<kernel> <binary> behind <kernel>"
  std::vector<Row> stood;
  size_t launches = 0;
  double us = 0.0;

  // One run of each list, once it has ended.
  void add(std::span<const card::Card::Ran> ran) {
    size_t at = 0;   // among the run's launches
    for (const card::Card::Ran& r : ran) {
      add(*r.launches);
      for (size_t i = 0; i < r.launches->size(); ++i, ++at) {
        while (at < each.size() && each[at].name != r.launches->labels()[i]) ++at;   // another run's list had more
        if (at == each.size()) each.push_back({std::string(r.launches->labels()[i])});
        ++each[at].launches, each[at].us += r.launches->us(i);
      }
    }
  }
  void add(const l0::Launches& list) {
    for (size_t i = 0; i < list.size(); ++i) {
      const std::string_view label = list.labels()[i];
      const size_t cut = label.find(' ');
      const double t = list.us(i);
      put(kernels, label.substr(cut + 1), t);
      put(layers, label.substr(0, cut), t);
      ++launches, us += t;
    }
  }

  // The same of launches that ran in this order, each {start, end} by the card's timer. Launches side by side: from the
  // last end of all before.
  void add_stood(std::span<const std::string> labels, std::span<const l0::Event::Span> spans) {
    double ended = 0.0;
    std::string_view before;
    for (size_t i = 0; i < spans.size(); ++i) {
      const std::string_view name = std::string_view(labels[i]).substr(labels[i].find(' ') + 1);
      if (i > 0) put(stood, std::string(name) + " behind " + std::string(before), std::max(0.0, spans[i].start - ended));
      ended = std::max(ended, spans[i].end);
      before = name.substr(0, name.find(' '));
    }
  }

 private:
  static void put(std::vector<Row>& rows, std::string_view name, double t) {
    for (Row& r : rows)
      if (r.name == name) return void((++r.launches, r.us += t));
    rows.push_back({std::string(name), 1, t});
  }
};

}  // namespace mqb::engine
