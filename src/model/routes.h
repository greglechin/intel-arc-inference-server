#pragma once
// A model's own routes: requests it answers in a form of its own (questions in, answers out), beside or in place of
// the chat routes.
//
// The server stays the one server: it listens, checks keys, queues, counts, encodes a request's files
// (mqb/media_tower/media.h) and reads the request's rows through the prompt pass with every other request's. A family
// answers with the host work alone: a request's body into the rows to read and what to hand back of them (plan),
// and those rows into the response's body (answer). It opens no socket, takes no lock, holds no card.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/media_tower/media.h"
#include "mqb/prefill/call.h"

namespace model {

struct RouteInfo {
  std::string_view path;       // "/v1/decisions"
  std::string_view label;      // in the metrics
  size_t most_body = 0;        // bytes of a request's body
  bool many = false;           // a JSON array of requests is answered by an array in the same order
};

// A request refused for what it asks (the route's 400).
struct Refused : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// One run of a planned request: its ids, each row's set (mqb::prefill::Run::sets), what is read of it (mqb::prefill::Reads), and
// where its files' rows stand.
struct RouteRun {
  std::vector<uint32_t> ids{};
  std::vector<int32_t> sets{};
  std::vector<uint32_t> hidden{}, head{};         // mqb::prefill::Reads' rows
  std::vector<std::vector<uint32_t>> head_ids{};  // ... and each head row's ids
  uint32_t prefix = 0;
  struct FileAt {
    uint32_t file = 0, at = 0;                  // RoutePlan::files()[file]'s rows from token `at` on
  };
  std::vector<FileAt> files{};
};

// A planned request once its runs are read.
struct RouteReads {
  std::span<const mqb::prefill::RunRead> runs{};   // in RoutePlan::runs()' order
  uint32_t width = 0;                     // a hidden row's
  std::string_view model{};               // the name the server lists the model under
  double read_ms = 0;                     // the longest prompt call one of its runs had a part in
  double files_ms = 0;                    // its files' tower runs; 0: it has none, or their rows were kept
};

// One request, planned. It owns what its runs and files point into.
class RoutePlan {
 public:
  virtual ~RoutePlan() = default;
  // The request's files, each probed by the family as it wrote the ids around it; the server encodes them once
  // each, whatever the runs that read them.
  virtual std::span<const mqb::media_tower::File> files() const = 0;
  // Its runs; each is read in one pass, several of them and other requests' side by side where the pass has room.
  virtual std::span<const RouteRun> runs() const = 0;
  // The response's body.
  virtual std::string answer(const RouteReads& read) const = 0;
  // What the request counts in the metrics beside its tokens (a name and a number: "questions", 12).
  struct Count {
    std::string_view name;
    uint64_t n = 0;
  };
  virtual std::vector<Count> counts() const { return {}; }
};

class Routes {
 public:
  virtual ~Routes() = default;
  virtual std::span<const RouteInfo> routes() const = 0;
  // What their requests are counted under in the metrics: b70:<this>_requests_total, by route and status.
  virtual std::string_view counted_as() const { return "route"; }
  // One request of route `route` (one element of an array where RouteInfo::many): checked and planned, on the
  // request's thread, no card touched. Throws Refused.
  virtual std::unique_ptr<RoutePlan> plan(uint32_t route, std::string_view body) const = 0;
  // A run of `rows` rows with `sets` sets behind a state, as the bench of the prompt pass reads it.
  virtual RouteRun sample(uint32_t rows, uint32_t sets) const = 0;
};

}  // namespace model
