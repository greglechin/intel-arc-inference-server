#include "model/inkling2/chat_output.h"

#include <algorithm>
#include <utility>

#include "mqb/chat/json_exact.h"
#include "mqb/chat/text.h"
#include "mqb/chat/types.h"

namespace model::inkling2 {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

const std::string kHeader = "<|message_model|>";
const std::string kThink = "<|content_thinking|>";
const std::string kText = "<|content_text|>";
const std::string kToolError = "<|content_tool_error|>";
const std::string kToolText = "<|content_invoke_tool_text|>";
const std::string kToolJson = "<|content_invoke_tool_json|>";
const std::string kEnd = "<|end_message|>";
const std::string kEndTurn = "<|content_model_end_sampling|>";

// The text from `at` to the end is a proper prefix of `tag`.
bool prefix_of(const std::string& s, size_t at, const std::string& tag) {
  const size_t n = s.size() - at;
  return n < tag.size() && tag.compare(0, n, s, at, n) == 0;
}

// Longest suffix of s that is a proper prefix of any of the tags.
size_t held_back(const std::string& s, std::initializer_list<const std::string*> tags) {
  size_t keep = 0;
  for (const std::string* t : tags) keep = std::max(keep, mqb::chat::tag_prefix_suffix(s, *t));
  return keep;
}

// One call block's JSON -> the call, by parse_json_call's rules over {"name": ..., "arguments": ...}.
bool parse_call(const std::string& block_name, const std::string& body, const json& tools, mqb::chat::ToolCall& call) {
  if (mqb::chat::json_nests_past(body)) return false;   // too deep to hold as a call: content
  ojson obj = mqb::chat::parse_exact(body);   // an integer of any length keeps its digits (mqb/chat/json_exact.h)
  if (obj.is_discarded()) {
    std::string repaired;
    if (mqb::chat::escape_raw_controls(body, repaired)) obj = mqb::chat::parse_exact(repaired);
  }
  if (obj.is_discarded() || !obj.is_object()) return false;
  const ojson* args = obj.contains("args") ? &obj.at("args") : obj.contains("arguments") ? &obj.at("arguments") : nullptr;
  if (args == nullptr || !(args->is_object() || args->is_string())) return false;
  const std::string name = obj.contains("name") && obj.at("name").is_string() ? obj.at("name").get<std::string>()
                                                                               : mqb::chat::trim(block_name);
  if (name.empty()) return false;
  ojson call_body = ojson::object();
  call_body["name"] = name;
  call_body["arguments"] = *args;
  return mqb::chat::parse_json_call(mqb::chat::dump_exact(call_body), tools, call);
}

}  // namespace

Inkling2OutputStream::Inkling2OutputStream(json tools, bool in_text)
    : state_(in_text ? State::Text : State::Between), tools_(std::move(tools)), text_start_(in_text),
      seed_(mqb::chat::new_call_seed()) {}

void Inkling2OutputStream::emit(std::vector<mqb::chat::Delta>& out, mqb::chat::Delta::Kind kind, std::string text) {
  if (text.empty()) return;
  if (!out.empty() && out.back().kind == kind && kind != mqb::chat::Delta::Call) {
    out.back().text += text;
    return;
  }
  mqb::chat::Delta d;
  d.kind = kind;
  d.text = std::move(text);
  out.push_back(std::move(d));
}

mqb::chat::OutputParser::Run Inkling2OutputStream::read_run(const std::string& s, size_t at) const {
  Run run;
  const auto dead = [&run] {
    run.kind = Run::Dead;
    return run;
  };
  for (size_t p = at;;) {
    for (;;) {   // whitespace, and the turn's end between blocks
      if (p < s.size() && mqb::chat::is_ws(s[p])) ++p;
      else if (s.compare(p, kEndTurn.size(), kEndTurn) == 0) p += kEndTurn.size();
      else break;
    }
    if (p == s.size()) {
      if (!run.calls.empty()) run.kind = Run::Calls;
      return run;
    }
    if (prefix_of(s, p, kHeader) || prefix_of(s, p, kEndTurn)) return run;
    if (s.compare(p, kHeader.size(), kHeader) != 0) return dead();
    p += kHeader.size();
    const size_t j = s.find('<', p);
    const std::string name = s.substr(p, j == std::string::npos ? j : j - p);
    if (!mqb::chat::names_tool(tools_, name, j != std::string::npos)) return dead();
    if (j == std::string::npos || prefix_of(s, j, kToolJson)) return run;
    if (s.compare(j, kToolJson.size(), kToolJson) != 0) return dead();
    p = j + kToolJson.size();
    const size_t e = s.find(kEnd, p);
    if (e == std::string::npos) return run;
    mqb::chat::ToolCall c;
    if (!parse_call(name, s.substr(p, e - p), tools_, c) || !mqb::chat::names_tool(tools_, c.name)) return dead();
    run.calls.push_back(std::move(c));
    p = e + kEnd.size();
  }
}

void Inkling2OutputStream::run(std::vector<mqb::chat::Delta>& out, bool final, bool eos) {
  for (;;) {
    switch (state_) {
      case State::Between: {
        if (buf_.empty()) return;
        if (buf_.starts_with(kHeader)) {
          buf_.erase(0, kHeader.size());
          state_ = State::Header;
          continue;
        }
        if (buf_.starts_with(kEndTurn)) {   // the turn's end between blocks: not text
          buf_.erase(0, kEndTurn.size());
          continue;
        }
        if (!final && (prefix_of(buf_, 0, kHeader) || prefix_of(buf_, 0, kEndTurn))) return;
        // Text outside a block: content as it is, up to the next header or turn end.
        const size_t h = std::min(buf_.find(kHeader), buf_.find(kEndTurn));
        if (h != std::string::npos) {
          emit(out, mqb::chat::Delta::Content, buf_.substr(0, h));
          buf_.erase(0, h);
          continue;
        }
        const size_t keep = final ? 0 : held_back(buf_, {&kHeader, &kEndTurn});
        emit(out, mqb::chat::Delta::Content, buf_.substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      case State::Header: {
        bool waiting = false;
        bool opened = false;
        for (const auto& [tag, kind] : {std::pair{&kThink, mqb::chat::Delta::Reasoning}, std::pair{&kText, mqb::chat::Delta::Content},
                                        std::pair{&kToolError, mqb::chat::Delta::Content}, std::pair{&kToolText, mqb::chat::Delta::Content}}) {
          if (buf_.starts_with(*tag)) {
            buf_.erase(0, tag->size());
            kind_ = kind;
            state_ = State::Text;
            text_start_ = tag == &kText;
            opened = true;
            break;
          }
          if (prefix_of(buf_, 0, *tag)) waiting = true;
        }
        if (opened) continue;
        if (!final && (buf_.empty() || waiting || prefix_of(buf_, 0, kToolJson) || prefix_of(buf_, 0, kEnd))) return;
        if (buf_.starts_with("<|") && !buf_.starts_with(kToolJson) && !buf_.starts_with(kEnd)) {
          kind_ = mqb::chat::Delta::Content;   // another block's marker: a content block that holds it
          state_ = State::Text;
          continue;
        }
        name_.clear();
        state_ = State::Name;
        continue;
      }
      case State::Text: {
        if (text_start_ && parse_calls_) {   // NAME and the call marker first: a call block
          const size_t j = buf_.find('<');
          if (mqb::chat::names_tool(tools_, buf_.substr(0, j), j != std::string::npos)) {
            if (j != std::string::npos && buf_.compare(j, kToolJson.size(), kToolJson) == 0) {
              text_start_ = false;
              state_ = State::Name;
              continue;
            }
            if (!final && (j == std::string::npos || prefix_of(buf_, j, kToolJson))) return;
          }
        }
        text_start_ = false;
        const size_t e = buf_.find(kEnd);
        const bool open_calls = kind_ == mqb::chat::Delta::Reasoning && reads_open_calls();
        Run calls;
        const size_t m = open_calls ? find_run(buf_, kHeader, std::min(e, buf_.size()), calls) : std::string::npos;
        if (m != std::string::npos && (!final || (eos && calls.kind == Run::Calls))) {
          emit(out, kind_, buf_.substr(0, m));
          buf_.erase(0, m);
          if (!final) return;
          emit_run(out, calls, seed_, calls_, buf_.size());
          buf_.clear();
          state_ = State::Between;
          return;
        }
        if (e != std::string::npos) {
          emit(out, kind_, buf_.substr(0, e));
          buf_.erase(0, e + kEnd.size());
          state_ = State::Between;
          continue;
        }
        const size_t keep = final        ? 0
                            : open_calls ? held_back(buf_, {&kEnd, &kHeader})
                                         : mqb::chat::tag_prefix_suffix(buf_, kEnd);
        emit(out, kind_, buf_.substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      case State::Name: {
        const size_t j = buf_.find(kToolJson), e = buf_.find(kEnd);
        if (j != std::string::npos && (e == std::string::npos || j < e)) {
          if (!parse_calls_) {   // no tools: the block is content, its name and JSON (the marker is a special token)
            emit(out, mqb::chat::Delta::Content, buf_.substr(0, j));
            buf_.erase(0, j + kToolJson.size());
            kind_ = mqb::chat::Delta::Content;
            state_ = State::Text;
            continue;
          }
          name_ = buf_.substr(0, j);
          buf_.erase(0, j + kToolJson.size());
          state_ = State::Call;
          continue;
        }
        if (e != std::string::npos) {   // a name with no call: text
          emit(out, mqb::chat::Delta::Content, buf_.substr(0, e));
          buf_.erase(0, e + kEnd.size());
          state_ = State::Between;
          continue;
        }
        if (final) {   // cut inside the call's name: dropped (no tools: content)
          if (!parse_calls_) emit(out, mqb::chat::Delta::Content, buf_);
          buf_.clear();
          state_ = State::Between;
        }
        return;
      }
      case State::Call: {
        const size_t e = buf_.find(kEnd);
        if (e == std::string::npos) {
          if (final) {   // cut inside the call: dropped - neither a call nor content
            buf_.clear();
            state_ = State::Between;
          }
          return;
        }
        const std::string body = buf_.substr(0, e);
        buf_.erase(0, e + kEnd.size());
        mqb::chat::ToolCall c;
        if (parse_call(name_, body, tools_, c)) {
          c.id = mqb::chat::make_call_id(seed_, calls_);
          mqb::chat::Delta d;
          d.kind = mqb::chat::Delta::Call;
          d.call = std::move(c);
          d.index = calls_++;
          out.push_back(std::move(d));
        } else {
          emit(out, mqb::chat::Delta::Content, name_ + kToolJson + body);   // not a call: verbatim
        }
        state_ = State::Between;
        continue;
      }
    }
  }
}

mqb::chat::ParsedOutput parse_output_inkling2(const std::string& text, const json& tools) {
  Inkling2OutputStream stream(tools);
  return mqb::chat::fold_output(stream, text);
}

}  // namespace model::inkling2
