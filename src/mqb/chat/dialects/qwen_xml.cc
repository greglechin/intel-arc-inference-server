#include "mqb/chat/dialects/qwen_xml.h"

#include <algorithm>
#include <utility>

#include "mqb/chat/replies.h"
#include "mqb/chat/text.h"
#include "mqb/chat/types.h"

namespace mqb::chat {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;   // tool-call arguments keep the model's key order

constexpr const char* kThinkEnd = "</think>";
constexpr const char* kCallBegin = "<tool_call>";
constexpr const char* kCallEnd = "</tool_call>";
constexpr const char* kFunction = "<function=";
constexpr const char* kFunctionEnd = "</function>";
constexpr const char* kParameter = "<parameter=";
constexpr const char* kParameterEnd = "</parameter>";

bool starts_at(const std::string& s, size_t at, const char* tag) {
  return s.compare(at, std::char_traits<char>::length(tag), tag) == 0;
}

// "<tool_call>" + whitespace + "<function=" at `at`.
bool opens_call(const std::string& s, size_t at) {
  if (!starts_at(s, at, kCallBegin)) return false;
  at += std::char_traits<char>::length(kCallBegin);
  while (at < s.size() && is_ws(s[at])) ++at;
  return starts_at(s, at, kFunction);
}

// "</tool_call>" at `at`, after "</function>" + whitespace.
bool closes_call(const std::string& s, size_t at) {
  if (!starts_at(s, at, kCallEnd)) return false;
  while (at > 0 && is_ws(s[at - 1])) --at;
  const size_t fe = std::char_traits<char>::length(kFunctionEnd);
  return at >= fe && starts_at(s, at - fe, kFunctionEnd);
}

// A value may quote whole calls (a file about the call format): the position past the call quoted at `at`, the calls
// inside it included; npos when no whole call starts there.
size_t quoted_call_end(const std::string& s, size_t at) {
  if (!opens_call(s, at)) return std::string::npos;
  size_t depth = 0;
  for (size_t p = at; p != std::string::npos; p = s.find('<', p + 1)) {
    if (opens_call(s, p)) ++depth;
    else if (closes_call(s, p) && --depth == 0) return p + std::char_traits<char>::length(kCallEnd);
  }
  return std::string::npos;
}

// The "</tool_call>" that closes the call whose text after "<tool_call>" is `s`: the first one outside the calls it
// quotes. npos: still open.
size_t call_close(const std::string& s) {
  if (s.find(kCallEnd) == std::string::npos) return std::string::npos;
  for (size_t p = s.find('<'); p != std::string::npos; p = s.find('<', p)) {
    if (closes_call(s, p)) return p;
    if (!opens_call(s, p)) ++p;
    else if ((p = quoted_call_end(s, p)) == std::string::npos) return p;
  }
  return std::string::npos;
}

// The request's tool `name` is declared strict.
bool strict_tool(const std::string& name, const json& tools) {
  if (!tools.is_array()) return false;
  return std::ranges::any_of(tools, [&](const json& tool) {
    if (!tool.is_object()) return false;
    const json& fn = tool.contains("function") ? tool.at("function") : tool;
    return fn.is_object() && fn.contains("name") && fn.at("name") == name && fn.contains("strict") &&
           fn.at("strict") == true;
  });
}

// A call's text after "<tool_call>" (up to "</tool_call>" or the end of generation).
// False when the function tag is incomplete.
bool parse_call(const std::string& body, const json& tools, ToolCall& call) {
  const size_t f = body.find(kFunction);
  if (f == std::string::npos) return false;
  const size_t name_at = f + std::char_traits<char>::length(kFunction);
  const size_t gt = body.find('>', name_at);
  if (gt == std::string::npos) return false;
  const std::string name = body.substr(name_at, gt - name_at);
  if (name.find('\n') != std::string::npos || trim(name).empty()) return false;
  call.name = trim(name);
  call.arguments = ojson::object();
  const bool strict = strict_tool(call.name, tools);
  size_t past = 0;
  size_t pos = gt + 1;
  size_t fend = 0;   // the first "</function>" from `pos` on
  for (;;) {
    const size_t p = body.find(kParameter, pos);
    if (p == std::string::npos) break;
    if (fend < pos) fend = body.find(kFunctionEnd, pos);
    if (fend != std::string::npos && fend < p) break;
    const size_t key_at = p + std::char_traits<char>::length(kParameter);
    const size_t kgt = body.find('>', key_at);
    if (kgt == std::string::npos) break;
    const std::string key = trim(body.substr(key_at, kgt - key_at));
    const size_t vstart = kgt + 1;
    // The value ends at the first "</parameter>" followed (after whitespace) by the next parameter, the end of the
    // function or the end of the call. A value may quote parameters, tags and all: where such a close leaves an
    // opening "<parameter=" of the value's own text without its close, the value goes on to the first one that
    // leaves every opening closed, if there is one. Any other "</parameter>" is part of the value, as is a whole
    // call the value quotes. A strict tool's value holds no line that closes a parameter (call_params), so
    // it ends at the first. The bytes read past a first close are bounded by the call's size, over all its values.
    size_t end = std::string::npos;
    size_t opens = 0;                              // the value's own "<parameter=" not closed yet
    bool pairs = !strict && past <= body.size();   // a later close may still leave the value's pairs whole
    size_t first = std::string::npos;              // the first close the call goes on after
    size_t stop = body.size();                     // where the reading stopped
    for (size_t c = body.find('<', vstart); c != std::string::npos; c = body.find('<', c)) {
      if (const size_t q = quoted_call_end(body, c); q != std::string::npos) {
        c = q;
        continue;
      }
      if (!starts_at(body, c, kParameterEnd)) {
        if (pairs && starts_at(body, c, kParameter)) ++opens;
        ++c;
        continue;
      }
      size_t after = c + std::char_traits<char>::length(kParameterEnd);
      while (after < body.size() && is_ws(body[after])) ++after;
      const bool ends =
          after == body.size() || starts_at(body, after, kParameter) || starts_at(body, after, kFunctionEnd);
      if (ends && (end == std::string::npos || opens == 0)) end = c;
      if (first == std::string::npos) first = end;
      if (opens > 0) --opens;
      else pairs = false;   // this close has no opening in the value
      if (end != std::string::npos && !pairs) {
        stop = c;
        break;
      }
      ++c;
    }
    if (first != std::string::npos) past += stop - first;
    if (end == std::string::npos) break;  // cut mid-value: dropped
    std::string value = body.substr(vstart, end - vstart);
    if (!value.empty() && value.front() == '\n') value.erase(0, 1);
    if (!value.empty() && value.back() == '\n') value.pop_back();
    call.arguments[key] = convert_value(value, call.name, key, tools);
    pos = end + std::char_traits<char>::length(kParameterEnd);
  }
  return true;
}

}  // namespace

OutputStream::OutputStream(bool thinking, json tools)
    : state_(thinking ? State::ReasoningStart : State::Body),
      tools_(std::move(tools)),
      seed_(new_call_seed()) {}

void OutputStream::content(std::vector<Delta>& out, const std::string& input) {
  std::string text = input;
  if (skip_ws_) {
    size_t b = 0;
    while (b < text.size() && is_ws(text[b])) ++b;
    text.erase(0, b);
    if (text.empty()) return;
    skip_ws_ = false;
  }
  if (text.empty()) return;
  if (!seg_started_) {
    // A segment's leading whitespace waits: it is dropped if a call follows directly.
    size_t b = 0;
    while (b < text.size() && is_ws(text[b])) ++b;
    held_ws_ += text.substr(0, b);
    if (b == text.size()) return;
    text = held_ws_ + text.substr(b);
    held_ws_.clear();
    seg_started_ = true;
  }
  Delta d;
  d.kind = Delta::Content;
  d.text = std::move(text);
  out.push_back(std::move(d));
}

bool OutputStream::close_call(std::vector<Delta>& out, const std::string& body, bool) {
  ToolCall call;
  if (!parse_call(body, tools_, call)) return false;
  call.id = make_call_id(seed_, calls_);
  Delta d;
  d.kind = Delta::Call;
  d.call = std::move(call);
  d.index = calls_++;
  out.push_back(std::move(d));
  return true;
}

// Calls exactly as the checkpoint's layout has them: between the tags only whitespace, a value up to the
// "</parameter>" that parse_call ends it at, the calls it quotes whole.
OutputParser::Run OutputStream::read_run(const std::string& s, size_t at) const {
  Run run;
  size_t p = at;
  const auto skip_ws = [&] {
    while (p < s.size() && is_ws(s[p])) ++p;
  };
  // The tag at p: Calls when it is there whole (p moves past it), Open when the text ends inside it, Dead otherwise.
  const auto tag = [&](const char* t) {
    const size_t n = std::char_traits<char>::length(t), have = std::min(n, s.size() - p);
    if (s.compare(p, have, t, have) != 0) return Run::Dead;
    if (have < n) return Run::Open;
    p += n;
    return Run::Calls;
  };
  const auto stop = [&run](Run::Kind kind) {
    run.kind = kind;
    return run;
  };
  for (;;) {
    skip_ws();
    if (p == s.size()) return stop(run.calls.empty() ? Run::Open : Run::Calls);
    if (const Run::Kind k = tag(kCallBegin); k != Run::Calls) return stop(k);
    const size_t body = p;
    skip_ws();
    if (const Run::Kind k = tag(kFunction); k != Run::Calls) return stop(k);
    const size_t gt = s.find('>', p);
    if (!names_tool(tools_, s.substr(p, gt == std::string::npos ? gt : gt - p), gt != std::string::npos))
      return stop(Run::Dead);
    if (gt == std::string::npos) return stop(Run::Open);
    p = gt + 1;
    for (;;) {   // its parameters, up to "</function>"
      skip_ws();
      Run::Kind k = tag(kParameter);
      if (k == Run::Dead) {
        if (k = tag(kFunctionEnd); k != Run::Calls) return stop(k);
        break;
      }
      if (k == Run::Open) return stop(k);
      const size_t key_end = s.find_first_of(">\n", p);
      if (key_end == std::string::npos) return stop(Run::Open);
      if (s[key_end] == '\n') return stop(Run::Dead);
      size_t depth = 0;   // the calls the value quotes that are still open
      for (size_t c = s.find('<', key_end + 1);; c = s.find('<', c + 1)) {
        if (c == std::string::npos) return stop(Run::Open);
        if (opens_call(s, c)) {
          ++depth;
        } else if (closes_call(s, c)) {
          if (depth-- == 0) return stop(Run::Dead);
        } else if (depth == 0 && starts_at(s, c, kParameterEnd)) {
          p = c + std::char_traits<char>::length(kParameterEnd);
          const size_t past = p;
          skip_ws();
          const Run::Kind next = tag(kParameter), end = next == Run::Dead ? tag(kFunctionEnd) : next;
          if (end == Run::Open) return stop(Run::Open);
          p = past;
          if (end == Run::Calls) break;
        }
      }
    }
    skip_ws();
    const size_t close = p;
    if (const Run::Kind k = tag(kCallEnd); k != Run::Calls) return stop(k);
    ToolCall call;
    if (!parse_call(s.substr(body, close - body), tools_, call)) return stop(Run::Dead);
    run.calls.push_back(std::move(call));
  }
}

void OutputStream::run(std::vector<Delta>& out, bool final, bool eos) {
  const auto emit_reasoning = [&out](std::string text) {
    if (text.empty()) return;
    Delta d;
    d.kind = Delta::Reasoning;
    d.text = std::move(text);
    out.push_back(std::move(d));
  };
  for (;;) {
    switch (state_) {
      case State::ReasoningStart:
        if (buf_.empty()) {
          if (final) state_ = State::Reasoning;
          else return;
          continue;
        }
        if (buf_.front() == '\n') buf_.erase(0, 1);
        state_ = State::Reasoning;
        continue;
      case State::Reasoning: {
        const size_t i = buf_.find(kThinkEnd);
        if (i != std::string::npos) {
          emit_reasoning(rtrim(held_ws_ + buf_.substr(0, i)));
          held_ws_.clear();
          buf_.erase(0, i + std::char_traits<char>::length(kThinkEnd));
          state_ = State::Body;
          skip_ws_ = true;
          continue;
        }
        Run calls;
        const size_t m = find_run(buf_, kCallBegin, buf_.size(), calls);
        if (final && eos && m != std::string::npos && calls.kind == Run::Calls) {
          emit_reasoning(rtrim(held_ws_ + buf_.substr(0, m)));
          held_ws_.clear();
          emit_run(out, calls, seed_, calls_, buf_.size() - m);
          buf_.clear();
          state_ = State::Body;
          return;
        }
        if (final) {
          emit_reasoning(rtrim(held_ws_ + buf_));
          held_ws_.clear();
          buf_.clear();
          return;
        }
        const size_t keep = m != std::string::npos ? buf_.size() - m
                                                   : std::max(tag_prefix_suffix(buf_, kThinkEnd),
                                                              reads_open_calls() ? tag_prefix_suffix(buf_, kCallBegin) : 0);
        const std::string safe = buf_.substr(0, buf_.size() - keep);
        buf_.erase(0, safe.size());
        const std::string part = rtrim(safe);
        if (part.empty()) {
          held_ws_ += safe;
        } else {
          emit_reasoning(held_ws_ + part);
          held_ws_ = safe.substr(part.size());
        }
        return;
      }
      case State::Body: {
        const size_t i = parse_calls_ ? buf_.find(kCallBegin) : std::string::npos;
        if (i != std::string::npos) {
          content(out, buf_.substr(0, i));
          held_ws_.clear();
          seg_started_ = false;
          buf_.erase(0, i + std::char_traits<char>::length(kCallBegin));
          state_ = State::Call;
          continue;
        }
        if (final) {
          content(out, buf_);
          buf_.clear();
          // Whitespace alone: kept only for a text with no calls at all.
          if (!held_ws_.empty() && calls_ == 0 && !skip_ws_) {
            Delta d;
            d.kind = Delta::Content;
            d.text = held_ws_;
            out.push_back(std::move(d));
          }
          held_ws_.clear();
          return;
        }
        const size_t keep = parse_calls_ ? tag_prefix_suffix(buf_, kCallBegin) : 0;
        content(out, buf_.substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      case State::Call: {
        // Closed by "</function>" + whitespace + "</tool_call>" outside a quoted call.
        size_t j = call_close(buf_);
        // A value that quotes only a call's opening took the real close for the quoted call's: the text ends on a
        // close, and the first one is the call's.
        if (final && j == std::string::npos) {
          const std::string all = rtrim(buf_);
          if (all.ends_with(kCallEnd) && closes_call(all, all.rfind(kCallEnd)))
            for (j = buf_.find(kCallEnd); !closes_call(buf_, j);) j = buf_.find(kCallEnd, j + 1);
        }
        if (j != std::string::npos) {
          const size_t past = j + std::char_traits<char>::length(kCallEnd);
          if (!close_call(out, buf_.substr(0, j), true)) content(out, std::string(kCallBegin) + buf_.substr(0, past));
          buf_.erase(0, past);
          state_ = State::Body;
          skip_ws_ = true;
          seg_started_ = false;
          continue;
        }
        if (final) {
          if (drop_cut_calls_) {
            // only a call whose </function> closed is complete; a cut one is dropped and stripped. A closed block
            // that holds no <function=...> at all is not a call: it stays content, as in the Qwen stream.
            const std::string tail = rtrim(buf_);
            const size_t fe = std::char_traits<char>::length(kFunctionEnd);
            if (tail.size() >= fe && tail.compare(tail.size() - fe, fe, kFunctionEnd) == 0) {
              if (!close_call(out, buf_, true)) content(out, std::string(kCallBegin) + buf_);
            } else if (buf_.find(kFunction) == std::string::npos && buf_.find(kCallEnd) != std::string::npos) {
              content(out, std::string(kCallBegin) + buf_);
            }
          } else if (!close_call(out, buf_, true)) {
            content(out, std::string(kCallBegin) + buf_);
          }
          buf_.clear();
          state_ = State::Body;
          return;
        }
        return;
      }
    }
  }
}

ParsedOutput parse_output(const std::string& text, bool thinking, const json& tools) {
  OutputStream stream(thinking, tools);
  return fold_output(stream, text);
}

QwenXml::QwenXml(Facts facts, std::string think, std::string gap)
    : Format(facts), think_(std::move(think)), gap_(std::move(gap)) {}

Prompt QwenXml::prompt(const Ask& ask, TemplateIface& tmpl) const {
  return {.text = tmpl.render(ask.messages, ask.tools, ask.enable_thinking)};
}

GuardTags QwenXml::guard_tags(const std::string& prompt, bool) const {
  return {.sections = {{GuardSection::Think, "<think>", kThinkEnd}, {GuardSection::Call, kCallBegin, kCallEnd}},
          .starts_thinking = prompt.ends_with(think_),
          .close_text = "\n</think>\n\n"};   // what the chat templates write between the reasoning and the answer
}

std::unique_ptr<OutputParser> QwenXml::parser(const std::string& prompt, const json& tools) const {
  return std::make_unique<OutputStream>(prompt.ends_with(think_), tools);
}

// <tool_call>\n, and for a named tool <function=NAME>\n behind it.
CallOpening QwenXml::call_opening(const std::string& prompt, const std::string& name, bool) const {
  return {.start = prompt.ends_with(think_) ? CallOpening::Think : CallOpening::Due,
          .think_close = kThinkEnd,
          .after_close = gap_,
          .call = "<tool_call>\n" + (name.empty() ? "" : "<function=" + name + ">\n")};
}

// The first turn that opens with another role than system (the tools are in the system turn).
uint32_t QwenXml::system_end(std::span<const uint32_t> ids, std::span<const uint32_t> marks) const {
  for (uint32_t i = 0; i < ids.size(); ++i)
    if (ids[i] == marks[0] && (i + 1 == ids.size() || ids[i + 1] != marks[1])) return i;
  return 0;
}

std::vector<std::string> QwenXml::reply_markers() const { return {"<think>", kThinkEnd, kCallBegin, kCallEnd}; }

uint32_t QwenXml::reply(SchemaRules& rules, const OutputSpec& spec) const {
  // <function=NAME>, a strict tool's parameters as its schema has them, </function>
  const auto call = [&](std::span<const ojson* const> fns, uint32_t rule) {
    grammar::Grammar& g = rules.grammar();
    const uint32_t close = *spec.marker(kCallEnd);
    const uint32_t names = g.add_rule(), tail = rules.ws_bounded(4);
    for (const ojson* fn : fns) {
      const std::string name = fn->at("name").get<std::string>();
      std::vector<grammar::Elem> e = g.lit(name + ">");
      if (spec.strict(*fn)) {
        SchemaRules own(g, tool_parameters(*fn), true, "tools." + name + ".parameters");
        e.push_back(g.byte('\n'));
        e.push_back(grammar::Grammar::ref(call_params(own, tool_parameters(*fn), "", kQwenParam, name)));
        e.append_range(g.lit(kFunctionEnd));
        e.push_back(grammar::Grammar::ref(tail));
      } else {
        e.push_back(g.free({close}));
      }
      e.push_back(g.marker({close}));
      g.alt(names, e);
    }
    std::vector<grammar::Elem> e = g.lit("\n<function=");
    e.push_back(grammar::Grammar::ref(names));
    g.alt(rule, e);
  };
  return marked_reply(rules, spec, {.think_open = "<think>", .think_close = kThinkEnd, .call_open = kCallBegin,
                                    .call_close = kCallEnd, .calls = call});
}

const Format& qwen_xml() {
  static const QwenXml format(Facts{.name = "qwen"});
  return format;
}

}  // namespace mqb::chat
