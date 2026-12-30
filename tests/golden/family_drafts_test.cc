// A drafter's drafts on the cards against its CPU reference in fp32, whatever the model and the drafter.
//   family_drafts_test <snapshot> --draft D <reference>... and family_run.h's options
// A reference is a text (tools/oracle/dflash_accept.py drafts): the ids of a prompt and the text behind it; the
// prompt's length; then a line for each position it drafts at, with the drafts of the fp32 drafter there, which reads
// the target's rows of the same ids and the int8 head. The rows are an fp32 target's, or the engine's own (b70-decode
// --dump-taps), whose reference parts from the cards by the drafter alone.
// The prompt pass reads the prompt, every request takes the chat up from host memory, and the text's own ids go
// through one row at a time. At each of the positions all requests draft in one call.
// Held: the text keeps at least kKept as many of the cards' drafts as of the reference's (those before the first one
// that is not the text's next id), and the cards draft at least kSame of the reference's kept ones as it does. The
// reference is fp32 and the model's linears are not, so near ties may fall the other way: where the text does not
// follow the reference's drafts either, whether the two agree is printed and not held.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "golden/family_run.h"

namespace {
using namespace family;
constexpr double kKept = 0.9, kSame = 0.9;

struct Reference {
  std::string name;
  Ids ids;
  uint32_t prompt = 0;
  struct Drafts {
    uint32_t pos = 0;
    Ids ids;
  };
  std::vector<Drafts> at;   // rising positions

  explicit Reference(const std::string& path) : name(path.substr(path.rfind('/') + 1)) {
    std::ifstream in(path);
    if (!in) std::printf("SKIP: no reference %s\n", path.c_str()), std::exit(77);
    const auto numbers = [&in] {
      std::string line;
      std::getline(in, line);
      std::istringstream s(line);
      return Ids(std::istream_iterator<uint32_t>(s), {});
    };
    ids = numbers();
    prompt = numbers().at(0);
    for (Ids row; !(row = numbers()).empty();) at.push_back({row[0], {row.begin() + 1, row.end()}});
    CHECK(prompt > 0 && !at.empty() && at.front().pos >= prompt && at.back().pos < ids.size());
  }
};

// The drafts for the positions behind `pos` that the text goes on with.
uint32_t kept(const Ids& text, uint32_t pos, std::span<const uint32_t> drafts) {
  uint32_t n = 0;
  while (n < drafts.size() && pos + 1 + n < text.size() && text[pos + 1 + n] == drafts[n]) ++n;
  return n;
}

bool compare(Run& t, const Reference& ref) {
  mqb::speculation::SpeculationEngine& d = t.copy().drafters();
  const uint32_t depth = std::min(t.ask().draft_most, uint32_t(ref.at[0].ids.size())), R = t.requests();
  t.prompt(0, {ref.ids.data(), ref.prompt});
  const Run::Chat chat = t.save(0);
  for (uint32_t q = 1; q < R; ++q) t.load(q, chat);

  std::vector<uint32_t> equal(depth, 0);
  uint32_t shown = 0, ours = 0, theirs = 0, same = 0;   // kept drafts, and the reference's kept ones the cards draft too
  for (uint32_t p = ref.prompt, a = 0; a < ref.at.size(); ++p) {
    if (ref.at[a].pos == p) {
      const Ids& want = ref.at[a++].ids;
      std::vector<mqb::speculation::Ask> asks;
      for (uint32_t q = 0; q < R; ++q) asks.push_back({.request = q, .pos = p, .anchor = ref.ids[p], .depth = depth});
      d.draft(t.source(), asks);
      for (uint32_t q = 0; q < R; ++q) {
        const std::span<const uint32_t> got = d.offer(t.source(), q).ids;
        CHECK_EQ(got.size(), size_t(depth));
        const uint32_t held = kept(ref.ids, p, std::span(want).first(depth));
        ours += kept(ref.ids, p, got), theirs += held;
        for (uint32_t j = 0; j < depth; ++j) equal[j] += got[j] == want[j], same += j < held && got[j] == want[j];
        if (got[0] != want[0] && shown++ < 4)
          std::printf("  position %u, request %u: %u, the reference %u\n", p, q, got[0], want[0]);
      }
    }
    if (a < ref.at.size())
      for (uint32_t q = 0; q < R; ++q) t.one(q, ref.ids[p], nullptr, &ref.ids[p + 1]);
  }

  const double n = double(ref.at.size()) * R;
  uint32_t all = 0;
  std::printf("%s: %zu positions from %u, %u requests; the reference's drafts by depth:", ref.name.c_str(), ref.at.size(),
              ref.at[0].pos, R);
  for (const uint32_t e : equal) std::printf(" %.3f", e / n), all += e;
  std::printf("; all %.3f\n", all / (n * depth));
  std::printf("%s: the text keeps %.2f drafts a position, %.2f of the reference's, of which the cards draft %.3f\n",
              ref.name.c_str(), ours / n, theirs / n, theirs ? double(same) / theirs : 1.0);
  std::fflush(stdout);
  CHECK(theirs != 0);
  return ours >= kKept * theirs && same >= kSame * theirs;
}
}  // namespace

int main(int argc, char** argv) {
  const Args args(argc, argv);
  if (args.files.size() < 2 || args.draft.empty()) {
    std::fprintf(stderr, "usage: family_drafts_test <snapshot> --draft D <reference>...\n");
    return 2;
  }
  std::vector<Reference> refs;
  size_t longest = 0;
  for (size_t i = 1; i < args.files.size(); ++i) longest = std::max(longest, refs.emplace_back(args.files[i]).ids.size());
  Run run(args, uint32_t(longest) + 16, 1);
  std::string short_of;   // every text is read before the test judges
  for (const Reference& r : refs)
    if (!compare(run, r)) short_of += " " + r.name;
  if (!short_of.empty()) std::printf("fewer drafts kept than the reference's allow:%s\n", short_of.c_str());
  CHECK(short_of.empty());
  std::printf("family_drafts_test OK\n");
  return 0;
}
