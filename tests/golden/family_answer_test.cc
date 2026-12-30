// A text decode wrote, against the same text read by the prompt pass, whatever the model.
//   family_answer_test <snapshot> {<ids of a prompt> <fp32>}... and family_run.h's options
//   family_answer_test <snapshot> <ids of a prompt>... --answer <ids> {--ask <ids>}... and family_run.h's options
// A reference is family_judge_test's: the ids behind the prompt are its tokens, and it has fp32's row behind each. With
// --answer the ids behind every prompt are that file's, and each ask, the ids of the turn behind the answer, is read
// after it by the prompt pass. The answer comes in three ways:
//   decode   one row at a time behind the prompt
//   read     by the prompt pass, with the prompt's last rows and the ask in one call
//   cut      by the prompt pass, the prompt's rest, the answer and the ask in a call each
// A row's lead is by how much its first id lies above its second, in nats; the two ids are fp32's, or read's where
// there is no reference.
//   --most-ulp N   the bar, for a model with one of its own
// Held: decode's top lies no further below read's, and read's below decode's, than golden::KeepBar allows.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "golden/family_run.h"
#include "golden/forced_judge.h"

namespace {
using namespace family;
using Row = std::vector<float>;

// A request takes a chat up from this grid, as the prefix cache keeps it.
constexpr size_t kGrid = 64, kBefore = 8;

double kl_of(const Row& a, const Row& b, uint32_t n) {   // KL(a || b), natural log
  const auto norm = [n](const Row& r) {
    const double m = *std::max_element(r.begin(), r.begin() + n);
    double z = 0;
    for (uint32_t i = 0; i < n; ++i) z += std::exp(double(r[i]) - m);
    return m + std::log(z);
  };
  const double la = norm(a), lb = norm(b);
  double kl = 0;
  for (uint32_t i = 0; i < n; ++i) kl += std::exp(double(a[i]) - la) * ((double(a[i]) - la) - (double(b[i]) - lb));
  return kl;
}
uint32_t top_of(const Row& r, uint32_t n) { return uint32_t(std::max_element(r.begin(), r.begin() + n) - r.begin()); }
uint32_t second_of(const Row& r, uint32_t n, uint32_t top) {
  uint32_t best = top == 0 ? 1 : 0;
  for (uint32_t i = 0; i < n; ++i)
    if (i != top && r[i] > r[best]) best = i;
  return best;
}
// The furthest either way's top lies below the other's, in bf16 ulp of the row it is looked up in.
double apart(const Row& a, const Row& b, uint32_t n) {
  const auto below = [n](const Row& r, uint32_t id) {
    const golden::JudgedRow j = golden::judge_row(r.data(), uint32_t(r.size()), n);
    return (double(r[j.top]) - double(r[id])) / j.ulp;
  };
  return std::max(below(a, top_of(b, n)), below(b, top_of(a, n)));
}

struct Case {
  std::string name;
  Ids prompt, answer;
  std::vector<Row> fp32;   // behind each id of the answer, where there is a reference
};

// How one way's rows lie against another's.
struct Spread {
  double kl = 0, square = 0, most = 0;
  uint32_t rows = 0, others = 0;   // ... and those with another top
  void add(const Row& want, const Row& got, uint32_t used) {
    const uint32_t a = top_of(want, used), b = second_of(want, used, a);
    const double d = (double(got[a]) - double(got[b])) - (double(want[a]) - double(want[b]));
    kl += kl_of(want, got, used), square += d * d, most = std::max(most, std::abs(d)), ++rows;
    others += top_of(got, used) != a;
  }
  void say(const char* what) const {
    std::printf("  %-22s %3u rows: mean KL %.5f, the lead moves by %.3f nats root mean square, %.3f at most; "
                "another top in %u\n", what, rows, kl / rows, std::sqrt(square / rows), most, others);
  }
};

struct Turns {
  Run& t;
  const Case& c;
  size_t cut = 0;        // where the chat is kept: on the grid, a few rows before the prompt's end
  Run::Chat kept;

  Turns(Run& run, const Case& of) : t(run), c(of), cut((of.prompt.size() - kBefore) / kGrid * kGrid) {
    t.prompt(0, {c.prompt.data(), cut});
    kept = t.save(0);
  }
  Row read(const Ids& ids) {
    const mqb::prefill::Run run{.request = 0, .ids = ids, .last = true};
    t.read({&run, 1});
    t.head(0);   // the row is the head's once its id is taken
    Row row(t.cards().facts().vocab);
    t.conductor().read_head(0, row.data(), row.size());
    return row;
  }
  Ids rest() const { return {c.prompt.begin() + std::ptrdiff_t(cut), c.prompt.end()}; }
  // `n` ids of the answer, then the ask, by the prompt pass: in one call with the prompt's rest, or in a call each
  Row whole(size_t n, const Ids& ask) {
    t.load(0, kept);
    return read(join(join(rest(), {c.answer.data(), n}), ask));
  }
  Row apiece(size_t n, const Ids& ask) {
    t.load(0, kept);
    read(rest());
    Row row = read({c.answer.begin(), c.answer.begin() + std::ptrdiff_t(n)});
    return ask.empty() ? row : read(ask);
  }
  // the answer one row at a time; its rows, where asked for; then the ask
  Row stepped(const Ids& ask, std::vector<Row>* rows) {
    t.load(0, kept);
    read(rest());
    t.conductor().set_pending(0, c.answer[0]);
    for (size_t i = 0; i < c.answer.size(); ++i) {
      Row row;
      t.one(0, c.answer[i], rows ? &row : nullptr, &c.answer[std::min(i + 1, c.answer.size() - 1)]);
      if (rows) rows->push_back(std::move(row));
    }
    return ask.empty() ? Row{} : read(ask);
  }
};

bool compare(Run& t, const Case& c, const std::vector<std::pair<std::string, Ids>>& asks, const golden::KeepBar& bar) {
  Turns turns(t, c);
  const uint32_t used = t.family().info().vocab_used;
  double most = 0;
  Spread decode, cut, decode32, read32, cut32;
  std::vector<Row> rows;
  turns.stepped({}, &rows);
  std::printf("%s, %zu ids and %zu behind them\n", c.name.c_str(), c.prompt.size(), c.answer.size());
  for (size_t i = 0; i < c.answer.size(); ++i) {
    const Row read = turns.whole(i + 1, {}), apiece = turns.apiece(i + 1, {});
    decode.add(read, rows[i], used), cut.add(read, apiece, used);
    most = std::max(most, apart(read, rows[i], used));
    if (c.fp32.empty()) continue;
    decode32.add(c.fp32[i], rows[i], used), read32.add(c.fp32[i], read, used), cut32.add(c.fp32[i], apiece, used);
  }
  decode.say("decode against read"), cut.say("cut against read");
  if (!c.fp32.empty())
    decode32.say("decode against fp32"), read32.say("read against fp32"), cut32.say("cut against fp32");
  Spread asked, asked_cut;
  for (const auto& [what, ask] : asks) {
    const Row read = turns.whole(c.answer.size(), ask), apiece = turns.apiece(c.answer.size(), ask),
              got = turns.stepped(ask, nullptr);
    const uint32_t a = top_of(read, used), b = second_of(read, used, a);
    const auto lead = [a, b](const Row& r) { return double(r[a]) - double(r[b]); };
    asked.add(read, got, used), asked_cut.add(read, apiece, used);
    most = std::max(most, apart(read, got, used));
    std::printf("  %-16s id %u over %u by %.3f nats read, %.3f cut, %.3f behind decode\n", what.c_str(), a, b,
                lead(read), lead(apiece), lead(got));
    std::fflush(stdout);
  }
  if (!asks.empty()) asked.say("asks, decode"), asked_cut.say("asks, cut");
  const bool ok = most <= bar.most_ulp;
  std::printf("%s: a top at most %.2f bf16 ulp below the other's, of %.0f%s\n", c.name.c_str(), most, bar.most_ulp,
              ok ? "" : "  FAIL");
  std::fflush(stdout);
  return ok;
}

// The reference's ids behind the prompt, up to its first end of turn, and fp32's row behind each.
void take(Case& c, const std::string& path) {
  if (!golden::exists(path)) std::printf("SKIP: no reference %s\n", path.c_str()), std::exit(77);
  const golden::Golden g(path);
  const uint32_t gen = uint32_t(g.dim("tokens", 1, 0)), n = uint32_t(g.dim("logits", 2, 0));
  const uint32_t width = uint32_t(g.dim("logits", 2, 1));
  CHECK(n > gen);
  const int32_t* const tokens = g.i32("tokens", gen);
  c.answer.assign(tokens, tokens + gen);
  c.answer.resize(std::min<size_t>(golden::turn_end(c.answer.data(), c.answer.size()), gen));
  const float* const rows = g.f32("logits", size_t(n) * width) + size_t(n - gen) * width;
  for (size_t i = 0; i < c.answer.size(); ++i) c.fp32.emplace_back(rows + i * width, rows + (i + 1) * width);
}
}  // namespace

int main(int argc, char** argv) {
  golden::KeepBar bar;
  Ids answer;
  std::vector<std::pair<std::string, Ids>> asks;
  Args args(argc, argv, [&](int& i) {
    const std::string a = argv[i];
    if ((a != "--answer" && a != "--ask" && a != "--most-ulp") || i + 1 >= argc) return false;
    const std::string value = argv[++i];
    if (a == "--answer") answer = read_ids(value);
    else if (a == "--ask") asks.emplace_back(value.substr(value.rfind('/') + 1), read_ids(value));
    else bar.most_ulp = std::stod(value);
    return true;
  });
  const size_t each = answer.empty() ? 2 : 1;   // a prompt's files
  CHECK(args.files.size() > each && (args.files.size() - 1) % each == 0);
  golden::load_end_of_turn(args.files[0]);
  std::vector<Case> cases;
  size_t longest = 0, ask = 0;
  for (const auto& [what, ids] : asks) ask = std::max(ask, ids.size());
  for (size_t i = 1; i < args.files.size(); i += each) {
    Case c{.name = args.files[i].substr(args.files[i].rfind('/') + 1),
           .prompt = read_ids(args.files[i]), .answer = answer, .fp32 = {}};
    if (answer.empty()) take(c, args.files[i + 1].substr(0, args.files[i + 1].find(',')));
    if (c.prompt.size() <= kGrid + kBefore) continue;
    longest = std::max(longest, c.prompt.size() + c.answer.size() + ask + 16);
    cases.push_back(std::move(c));
  }
  CHECK(!cases.empty());
  if (args.requests == 0) args.requests = 1;
  Run t(args, uint32_t(longest), 1);
  bool ok = true;
  for (const Case& c : cases) ok &= compare(t, c, asks, bar);
  CHECK(ok);
  std::printf("family_answer_test ok\n");
}
