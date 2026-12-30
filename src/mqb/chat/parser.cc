#include "mqb/chat/parser.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <utility>

#include "mqb/chat/json_exact.h"
#include "mqb/chat/text.h"
#include "mqb/chat/types.h"

namespace mqb::chat {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;   // tool-call arguments keep the model's key order

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

uint64_t next_seed() {
  static const uint64_t nonce = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count()) ^
      static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
  static std::atomic<uint64_t> counter{0};
  return splitmix64(nonce + 0x632BE59BD9B4E019ull * ++counter);
}

std::string call_id(uint64_t seed, uint32_t index) {
  const uint64_t a = splitmix64(seed ^ (2ull * index + 1));
  const uint64_t b = splitmix64(a);
  std::string buf;
  buf = std::format("call_{:016x}{:08x}", static_cast<unsigned long long>(a),
    static_cast<unsigned long long>(b & 0xFFFFFFFFull));
  return buf;
}

}  // namespace

bool json_nests_past(std::string_view text, size_t depth) {
  size_t open = 0;
  bool in_string = false, escaped = false;
  for (const char c : text) {
    if (in_string) {
      if (escaped) escaped = false;
      else if (c == '\\') escaped = true;
      else if (c == '"') in_string = false;
    } else if (c == '"') {
      in_string = true;
    } else if (c == '[' || c == '{') {
      if (++open > depth) return true;
    } else if ((c == ']' || c == '}') && open > 0) {
      --open;
    }
  }
  return false;
}

bool escape_raw_controls(const std::string& text, std::string& out) {
  out.clear();
  out.reserve(text.size() + 16);
  bool in_string = false, escaped = false, changed = false;
  for (const char ch : text) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (!in_string) {
      in_string = c == '"';
      out += ch;
    } else if (escaped) {
      escaped = false;
      out += ch;   // a backslash before a raw control byte stays invalid JSON: not repaired
    } else if (c == '\\') {
      escaped = true;
      out += ch;
    } else if (c == '"') {
      in_string = false;
      out += ch;
    } else if (c < 0x20) {
      changed = true;
      switch (c) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default: {
          std::string u;
          u = std::format("\\u{:04x}", static_cast<unsigned>(c));
          out += u;
        }
      }
    } else {
      out += ch;
    }
  }
  return changed && !in_string;
}

namespace {

// parse_exact; when that fails, once more after escape_raw_controls' repair. Discarded when it nests past
// kMaxJsonDepth: too deep to hold as a call.
ojson parse_repaired(const std::string& text) {
  if (json_nests_past(text)) return ojson(nlohmann::detail::value_t::discarded);
  ojson j = parse_exact(text);
  std::string fixed;
  if (j.is_discarded() && escape_raw_controls(text, fixed)) j = parse_exact(fixed);
  return j;
}

}  // namespace

bool parse_json_call(const std::string& body, const json& tools, ToolCall& call) {
  const ojson j = parse_repaired(trim(body));
  if (j.is_discarded() || !j.is_object() || !j.contains("name") || !j.at("name").is_string()) return false;
  const std::string name = j.at("name").get<std::string>();
  if (name.empty() || std::any_of(name.begin(), name.end(), is_ws)) return false;
  ojson args = j.contains("arguments") ? j.at("arguments") : ojson::object();
  if (args.is_string()) args = parse_repaired(args.get<std::string>());
  if (args.is_null()) args = ojson::object();
  if (args.is_discarded() || !args.is_object()) return false;
  type_arguments(args, name, tools);
  call.name = name;
  call.arguments = std::move(args);
  return true;
}

size_t OutputParser::find_run(const std::string& text, const std::string& marker, size_t end, Run& run) const {
  if (!reads_open_calls()) return std::string::npos;
  for (size_t at = text.find(marker); at < end; at = text.find(marker, at + 1)) {
    if (text.size() - at > kMaxHeld) continue;
    run = read_run(text, at);
    if (run.kind != Run::Dead) return at;
  }
  return std::string::npos;
}

void OutputParser::emit_run(std::vector<Delta>& out, Run& run, uint64_t seed, uint32_t& index, size_t bytes) {
  for (ToolCall& call : run.calls) {
    Delta d;
    d.kind = Delta::Call;
    d.call = std::move(call);
    d.call.id = make_call_id(seed, index);
    d.index = index++;
    d.open_bytes = bytes;
    out.push_back(std::move(d));
  }
}

uint64_t new_call_seed() { return next_seed(); }

std::string make_call_id(uint64_t seed, uint32_t index) { return call_id(seed, index); }

size_t tag_prefix_suffix(const std::string& s, const std::string& tag) {
  const size_t max = std::min(s.size(), tag.size() - 1);
  for (size_t n = max; n > 0; --n) {
    if (s.compare(s.size() - n, n, tag, 0, n) == 0) return n;
  }
  return 0;
}

std::vector<Delta> OutputParser::push(const std::string& piece) {
  buf_ += piece;
  std::vector<Delta> out;
  run(out, false, false);
  return out;
}

std::vector<Delta> OutputParser::finish(bool eos) {
  std::vector<Delta> out;
  run(out, true, eos);
  return out;
}

ParsedOutput fold_output(OutputParser& stream, const std::string& text) {
  std::vector<Delta> deltas = stream.push(text);
  std::vector<Delta> tail = stream.finish();
  deltas.insert(deltas.end(), std::make_move_iterator(tail.begin()),
                std::make_move_iterator(tail.end()));
  ParsedOutput out;
  for (Delta& d : deltas) {
    if (d.kind == Delta::Reasoning) out.reasoning += d.text;
    else if (d.kind == Delta::Content) out.content += d.text;
    else out.tool_calls.push_back(std::move(d.call));
  }
  return out;
}

}  // namespace mqb::chat
