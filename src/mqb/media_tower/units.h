#pragma once
// A model's side of media input (mqb/media_tower/media.h): one Units a kind of file the model takes.
//
// It answers with data (Info), prepares a file on the host as its own processor does (probe, prepare), and records
// the launches of its tower's layers into a list it is handed (Tower::record). It holds no flow: it keeps no
// cache, takes no lock, submits nothing, waits for nothing and counts no memory but its own. A picture's tower and
// a clip's encoder are the same thing to the flow: something that turns a file into rows of the prompt.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mqb/media_tower/media.h"

namespace l0 {
class Context;
class CmdList;
}  // namespace l0

namespace mqb::media_tower {

struct Info {
  std::string_view name;      // as the start's lines name it ("image tower", "audio encoder")
  Kind kind = Kind::Image;
  uint32_t width = 0;         // of a row: the served model's hidden size, or the start refuses the tower
  Layout layout{};
  Bounds bounds{};            // as asked, the checkpoint's own filled in
  bool scales = false;        // a file under bounds.least is scaled up to it
  uint32_t most_rows = 0;     // of one file at bounds.most
  uint32_t run_files = 1;     // the files one tower run takes (their inputs side by side in its scratch)
  // A file of ordinary size, in rows (a screenshot of 1,920 x 1,080; a minute of sound): the cache keeps and the
  // requests hold so many files of it, whatever the row's width.
  uint32_t usual_rows = 0;
  uint64_t request_most = 0;  // the sizes of one request's files together, in Bounds' measure
  // What a stored chat with files must agree on: the tower's files and the processor's settings. Empty: the rows
  // depend on nothing but the file.
  std::string identity;
};

// A file prepared for the tower: its input rows bf16 [n][dim] in the processor's order (a picture's patches, a
// clip's spectrum), the grid they stand in, and the digest of both.
struct Input {
  Grid grid{};                      // of the input rows: the tower's own grid, before it merges any
  Grid out{};                       // of the rows it gives
  uint32_t dim = 0;
  std::vector<uint16_t> values;
  Digest digest{};
};

// The tower on one card. Made once, on the card the start's plan names.
class Tower {
 public:
  virtual ~Tower() = default;
  // The launches of one run over `inputs` (at most Info::run_files) into `list`, in order: the inputs copied in
  // from host memory, the layers, each file's rows copied out to `out[i]` (host memory, bf16 [rows][width]). It
  // records and returns; the flow waits for the list within its bound and holds the tower meanwhile: no earlier run of
  // it is on the card when record() is called.
  // `inputs` and `out` stay as they are until the list has ended. `stages`, where given, gets a name and the host
  // rows of each point a test compares (the launches then copy them out too).
  struct Stage {
    std::string name;
    std::vector<uint16_t> rows;
  };
  virtual void record(std::span<const Input* const> inputs, std::span<uint16_t* const> out, l0::CmdList& list,
                      std::vector<Stage>* stages = nullptr) = 0;
  // The card memory it holds, as allocated: Units::memory()'s sums, byte for byte.
  struct Memory {
    size_t weights = 0, scratch = 0;
  };
  virtual Memory memory() const = 0;
};

class Units {
 public:
  virtual ~Units() = default;
  virtual const Info& info() const = 0;

  // The host half, on a request's thread; both throw std::invalid_argument for what is wrong with the file.
  // probe(): from the file's header alone, its rows, the host memory prepare() holds at its peak and its size (the key
  // is the flow's).
  // prepare(): the file decoded and laid out as the tower reads it. The same file gives the same input and digest
  // in every process.
  virtual Probed probe(const File& file) const = 0;
  virtual Input prepare(const File& file) const = 0;

  // The card half. memory(): what the tower takes on its card at these bounds, before anything is loaded: the
  // plan's input. tower(): its weights read onto `card`, its scratch made, nothing recorded.
  virtual Tower::Memory memory() const = 0;
  virtual std::unique_ptr<Tower> tower(l0::Context& card) const = 0;
};

// What a start asks a model's units with, a kind of file at a time.
struct Ask {
  Kind kind = Kind::Image;
  std::string_view dir;      // the checkpoint that holds the tower: the served one, or another release a flag names
  std::string_view served;   // the served model's: its ids and its positions
  Bounds bounds{};           // in `kind`'s measure
};

}  // namespace mqb::media_tower
