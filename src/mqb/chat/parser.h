#pragma once
// The frame every chat format's output parser stands in: what a parsed output is, the deltas a stream gives, the calls a
// model ends its open reasoning with, call ids, and the repair of raw control characters in a call's JSON.
// Pure host code: no engine, no tokenizer.
//
// Calls in open thinking, every format's alike: the model can write its calls while its reasoning is still open and end
// there. When the model ends the output itself (EOS) and the open reasoning ends in one or more complete calls - only
// whitespace between and after them, each naming a tool of the request - those are calls and the reasoning is the text
// before the first. Any other call text in the reasoning is reasoning, verbatim: one followed by more text or by the
// reasoning's close, a cut one, one of an unknown tool, one before a finish by length.
// So a stream holds the reasoning back from a call marker on for as long as such an ending is still possible: the text
// after the marker so far is the start of a call to one of the request's tools in the format's own layout, or whole
// such calls. The first byte that breaks this, or more than OutputParser::kMaxHeld bytes of it, releases the held text
// as reasoning. Nothing is sent meanwhile, as while a call after the reasoning is being written.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace mqb::chat {

struct ToolCall {
  std::string id;            // "call_" + 24 hex chars
  std::string name;
  // An object, keys in the order the model wrote them (ordered_json): the response's arguments string keeps that
  // order, so a client echoing it back is rendered as the turn was generated (the session's prefix stays a prefix).
  nlohmann::ordered_json arguments;
};

struct ParsedOutput {
  std::string reasoning;  // empty when thinking is off or none was produced
  std::string content;    // text outside reasoning and outside tool calls
  std::vector<ToolCall> tool_calls;
};

struct Delta {
  enum Kind { Reasoning, Content, Call } kind = Content;
  std::string text;    // Reasoning / Content
  ToolCall call;       // Call (complete)
  uint32_t index = 0;  // Call: its position among this output's calls
  // A call the open reasoning ended in: the bytes of the output from the first such call's marker on (0: any other
  // call).
  size_t open_bytes = 0;
  // A Messages API request's first delta after the reasoning: the ids generated up to it (the thinking block's
  // signature covers them). Empty on every other delta.
  std::vector<uint32_t> reasoning_ids;
};

// What the server reads a chat request's generated text with. The format of the served model makes one per request
// (Format::parser, mqb/chat/format.h).
struct OutputParser {
  virtual ~OutputParser() = default;
  std::vector<Delta> push(const std::string& piece);  // a detokenised piece (a marker's code is never split over two)
  std::vector<Delta> finish(bool eos = true);         // end of generation; `eos`: the model ended it (not the length)

  // Off for a request that names no tools: the format's tool-call markup is content, verbatim, and no call is emitted
  // (vLLM parses calls only when the request gives tools). Reasoning is read either way.
  void set_parse_calls(bool on) { parse_calls_ = on; }
  // Off: a call in open thinking is always reasoning (tool_choice none).
  void set_open_calls(bool on) { open_calls_ = on; }

  static constexpr size_t kMaxHeld = 256 << 10;   // the most text held back for calls in open thinking (~64k ids)

 protected:
  // What the format makes of buf_ so far: the deltas that are settled, their text erased from it. `final`: no more
  // comes; `eos`: finish()'s.
  virtual void run(std::vector<Delta>& out, bool final, bool eos) = 0;

  // The open reasoning's text from a call marker on, read as calls up to its end.
  struct Run {
    enum Kind { Dead, Open, Calls } kind = Open;   // it cannot be calls; not settled yet; whole calls
    std::vector<ToolCall> calls;                   // the whole ones, without ids
  };
  // The run that starts at the marker at `at`. A run Dead for a text is Dead for every text that continues it.
  // A format that marks its calls apart from its reasoning has none.
  virtual Run read_run(const std::string& /*text*/, size_t /*at*/) const {
    Run none;
    none.kind = Run::Dead;
    return none;
  }
  // The first `marker` of `text` before `end` whose run is not Dead (npos: none), and that run.
  size_t find_run(const std::string& text, const std::string& marker, size_t end, Run& run) const;
  // The run's calls as deltas; `bytes`: Delta::open_bytes.
  static void emit_run(std::vector<Delta>& out, Run& run, uint64_t seed, uint32_t& index, size_t bytes);
  bool reads_open_calls() const { return parse_calls_ && open_calls_; }

  std::string buf_;   // the text not settled yet
  bool parse_calls_ = true;
  bool open_calls_ = true;
};

// The whole of `text` through `stream` (push, then finish on EOS), its deltas folded into one ParsedOutput: every
// family's parse_output.
ParsedOutput fold_output(OutputParser& stream, const std::string& text);

// Length of the longest suffix of s that is a proper prefix of tag: text that may still become the tag once more
// pieces arrive. The formats' streams hold that much back.
size_t tag_prefix_suffix(const std::string& s, const std::string& tag);

// JSON text whose arrays and objects open more than `depth` deep (brackets inside its strings do not count). The
// server holds a JSON value in a tree it copies, prints and renders level by level on the call stack, so no JSON
// from outside - a request body, a call's arguments, a value a model wrote - is read past kMaxJsonDepth: a body is
// refused, a model's value stays the text it is.
inline constexpr size_t kMaxJsonDepth = 256;
bool json_nests_past(std::string_view text, size_t depth = kMaxJsonDepth);
// The refusal of a request body that does.
inline std::string body_too_deep() {
  return "the request body nests more than " + std::to_string(kMaxJsonDepth) + " levels deep";
}

// The call ids: "call_" + 24 hex chars from a seed a stream draws once.
uint64_t new_call_seed();
std::string make_call_id(uint64_t seed, uint32_t index);

// A call's body written as JSON: the trimmed `body` is {"name": <string without whitespace>,
// "arguments": <object | a string holding an object | null | absent>}; an argument the tool's schema
// types as a string but written as another JSON value becomes its JSON text. Fills call.name and
// call.arguments (not call.id); false when the body does not parse as such a call.
// A body (or a string-held arguments object) that does not parse is tried once more after
// escape_raw_controls: models write multi-line string arguments (file contents, patches) with RAW
// newlines / tabs inside the string - invalid JSON that would lose
// the call. Nothing outside string literals changes and no quote or brace is guessed; a body that
// still does not parse is not a call (the stream keeps it as content).
bool parse_json_call(const std::string& body, const nlohmann::json& tools, ToolCall& call);

// The JSON text with every raw control byte (< 0x20) INSIDE a string literal escaped (\n, \r, \t, \b,
// \f, else \u00XX), bytes outside string literals copied unchanged; a literal runs from its opening
// quote through backslash escapes to its closing quote. False when nothing was escaped or the text
// ends inside a literal (cut or unbalanced: not repaired). Exposed for tests.
bool escape_raw_controls(const std::string& text, std::string& out);

}  // namespace mqb::chat
