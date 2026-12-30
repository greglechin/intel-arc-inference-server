#include "model/mistral5/chat_output.h"

#include <algorithm>
#include <utility>

#include "mqb/chat/json_exact.h"
#include "mqb/chat/types.h"

namespace model::mistral5 {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using namespace mqb::chat;
using namespace mistral_mark;

bool at_marker(std::string_view s, size_t at, std::string_view code) { return s.substr(at, code.size()) == code; }

// `text`: a call behind its marker, NAME[ARGS]JSON. `ended`: the model ended it, so no arguments at all are {}.
bool parse_call(std::string_view text, bool ended, const json& tools, ToolCall& call) {
  const size_t name_end = text.find(kLead), args = text.find(kArgs);
  if (args == std::string_view::npos || (name_end != args && !at_marker(text, name_end, kCallId))) return false;
  const std::string body(text.substr(args + kArgs.size()));
  if (body.find(kLead) != std::string::npos || json_nests_past(body)) return false;
  ojson object = ojson::object();
  if (body.find_first_not_of(" \t\r\n") != std::string::npos) {
    object = parse_exact(body);
    std::string repaired;
    if (object.is_discarded() && escape_raw_controls(body, repaired)) object = parse_exact(repaired);
  } else if (!ended) {
    return false;
  }
  if (!object.is_object()) return false;
  ojson whole;
  whole["name"] = std::string(text.substr(0, name_end));
  whole["arguments"] = std::move(object);
  return parse_json_call(dump_exact(whole), tools, call);
}

}  // namespace

MistralOutputStream::MistralOutputStream(json tools) : tools_(std::move(tools)), seed_(new_call_seed()) {}

void MistralOutputStream::emit(std::vector<Delta>& out, Delta::Kind kind, std::string text) {
  if (text.empty()) return;
  Delta d;
  d.kind = kind;
  d.text = mqb::chat::spelled(kMarkers, text);
  out.push_back(std::move(d));
}

OutputParser::Run MistralOutputStream::read_run(const std::string& s, size_t at) const {
  Run run;
  const auto dead = [&run] {
    run.kind = Run::Dead;
    return run;
  };
  for (size_t p = at; p < s.size();) {
    if (!at_marker(s, p, kCall)) return dead();
    p += kCall.size();
    const size_t name_end = s.find(kLead, p);
    if (!names_tool(tools_, s.substr(p, name_end == std::string::npos ? name_end : name_end - p),
                    name_end != std::string::npos))
      return dead();
    if (name_end == std::string::npos) return run;
    size_t args = name_end;
    if (at_marker(s, args, kCallId)) args = s.find(kLead, args + kCallId.size());
    if (args == std::string::npos) return run;
    if (!at_marker(s, args, kArgs)) return dead();
    const size_t body = args + kArgs.size(), end = std::min(s.find(kLead, body), s.size());
    const size_t first = s.find_first_not_of(" \t\r\n", body);
    if (first < end && s[first] != '{') return dead();
    ToolCall c;
    // the last call is read only where its object may be whole
    const size_t last = s.find_last_not_of(" \t\r\n");
    if (end == s.size() && s[last] != '}') return run;
    if (!parse_call(std::string_view(s).substr(p, end - p), end != s.size(), tools_, c)) {
      if (end != s.size()) return dead();
      return run;
    }
    run.calls.push_back(std::move(c));
    p = end;
  }
  run.kind = Run::Calls;
  return run;
}

void MistralOutputStream::run(std::vector<Delta>& out, bool final, bool eos) {
  for (;;) {
    switch (state_) {
      case State::Body: {
        const size_t think = buf_.find(kThink), close = buf_.find(kThinkEnd),
                     call = parse_calls_ ? buf_.find(kCall) : std::string::npos;
        const size_t at = std::min({think, close, call});
        emit(out, Delta::Content, buf_.substr(0, at));
        if (at == std::string::npos) {
          buf_.clear();
          return;
        }
        buf_.erase(0, at + kThink.size());   // (the codes are of one length)
        if (at == think) state_ = State::Think;
        else if (at == call) state_ = State::Call;
        continue;
      }
      case State::Think: {
        const size_t close = buf_.find(kThinkEnd);
        if (close != std::string::npos) {
          emit(out, Delta::Reasoning, buf_.substr(0, close));
          buf_.erase(0, close + kThinkEnd.size());
          state_ = State::Body;
          continue;
        }
        Run calls;
        const size_t m = find_run(buf_, std::string(kCall), buf_.size(), calls);
        if (final && eos && m != std::string::npos && calls.kind == Run::Calls) {
          emit(out, Delta::Reasoning, buf_.substr(0, m));
          emit_run(out, calls, seed_, calls_, mqb::chat::spelled(kMarkers, std::string_view(buf_).substr(m)).size());
          buf_.clear();
          return;
        }
        const size_t end = final ? std::string::npos : m;
        emit(out, Delta::Reasoning, buf_.substr(0, end));
        buf_.erase(0, end);
        return;
      }
      case State::Call: {
        const size_t end = std::min({buf_.find(kCall), buf_.find(kThink), buf_.find(kThinkEnd)});
        if (end == std::string::npos && !final) return;
        const std::string body = buf_.substr(0, end);
        buf_.erase(0, end);
        state_ = State::Body;
        const bool ended = end != std::string::npos || eos;
        ToolCall c;
        if (parse_call(body, ended, tools_, c)) {
          c.id = make_call_id(seed_, calls_);
          Delta d;
          d.kind = Delta::Call;
          d.call = std::move(c);
          d.index = calls_++;
          out.push_back(std::move(d));
        } else if (ended) {
          emit(out, Delta::Content, std::string(kCall) + body);
        }
        continue;
      }
    }
  }
}

}  // namespace model::mistral5
