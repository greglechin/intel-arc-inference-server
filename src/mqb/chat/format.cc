#include "mqb/chat/format.h"

#include <format>

namespace mqb::chat {
namespace {

// `text` with every `from` of the markers as its `to`.
std::string replaced(std::span<const Marker> markers, std::string_view text, std::string_view Marker::* from,
                     std::string_view Marker::* to) {
  std::string out;
  for (size_t i = 0; i < text.size();) {
    const Marker* hit = nullptr;
    for (const Marker& m : markers)
      if (text.substr(i).starts_with(m.*from)) {
        hit = &m;
        break;
      }
    if (hit) out += hit->*to, i += (hit->*from).size();
    else out += text[i++];
  }
  return out;
}

}  // namespace

std::string coded(std::span<const Marker> markers, std::string_view text) {
  return replaced(markers, text, &Marker::text, &Marker::code);
}
std::string spelled(std::span<const Marker> markers, std::string_view text) {
  return replaced(markers, text, &Marker::code, &Marker::text);
}

// What a prompt writes after the close and the model has not written yet.
void Format::reasoned(std::string_view after, CallOpening& opening) const {
  if (opening.after_close.starts_with(after)) opening.prefix = opening.after_close.substr(after.size());
}

float default_presence_penalty(const Presence& presence, bool thinking) {
  return float(thinking ? presence.thinking_on : presence.thinking_off);
}

std::string loop_default_line(const Presence& presence, bool override_presence, float override_value) {
  const std::string tail = " for sampled requests that name no presence_penalty; ids inside a tool call exempt";
  if (override_presence)
    return override_value == 0.0f ? "loop default: off (--override-generation-config presence_penalty 0)"
                                  : std::format("loop default: presence penalty {:.2f} (--override-generation-config){}",
                                                override_value, tail);
  const float off = default_presence_penalty(presence, false), on = default_presence_penalty(presence, true);
  const std::string value = off == on ? std::format("presence penalty {:.2f}", off)
                                      : std::format("presence penalty {:.2f} with thinking off, {:.2f} with it on", off, on);
  return "loop default: " + value +
         (presence.card ? " (built in: the model card's)" : " (built in: the model card names none)") + tail;
}

std::string reasoning_close(const Format& format) {
  for (const GuardSection& s : format.guard_tags("", false).sections)
    if (s.kind == GuardSection::Think) return spelled(format.markers(), s.close);
  return "";
}

std::unique_ptr<OutputParser> output_parser(const Format& format, const std::string& prompt, const nlohmann::json& tools) {
  std::unique_ptr<OutputParser> parser = format.parser(prompt, tools);
  // A request without tools gets the call markup as content (a client's compaction call sends none and reads text).
  parser->set_parse_calls(tools.is_array() && !tools.empty());
  return parser;
}

bool SystemEnd::opens(const Format& format, std::string_view prompt) {
  const std::vector<std::string> marks = format.system_marks();
  return !marks.empty() && prompt.starts_with(marks[0]);
}

SystemEnd::SystemEnd(const Format& format, TokIface& tok) : format_(format) {
  for (const std::string& marker : format.system_marks()) {
    const std::vector<uint32_t> id = tok.encode(marker);
    if (id.size() != 1) {
      marks_.clear();
      return;
    }
    marks_.push_back(id[0]);
  }
}

}  // namespace mqb::chat
