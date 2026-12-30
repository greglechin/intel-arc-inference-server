#pragma once
// The two kinds of reply a model writes, as grammar rules (Format::reply): text with marked reasoning and calls in it,
// and a list of messages. A format says with what markers and texts, and how a call is written.
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/schema_rules.h"
#include "mqb/chat/structured_output.h"

namespace mqb::chat {

// Markers are given as their texts (OutputSpec::marker); an empty one: the format has none.
struct MarkedReply {
  std::string think_open{}, think_close{}, call_open{};
  // Empty: a call has no close of its own, and behind it stands another call or the end of the turn, no text.
  std::string call_close{};
  bool opens_thinking = false;   // the model may open its own reasoning first
  // What may stand between a call's open marker and its end, the close with it, as alternatives of `rule`. Asked where a
  // tool of `fns` (the request's functions) is strict, and always where a call has no close.
  std::function<void(std::span<const nlohmann::ordered_json* const> fns, uint32_t rule)> calls{};
};
uint32_t marked_reply(SchemaRules& c, const OutputSpec& spec, const MarkedReply& reply);

struct MessageReply {
  std::string start;     // opens a message ...
  std::string role{};    // ... with this text behind it
  std::string end;       // ends a message
  // Every message has its end marker, the last one before the end of the turn too; false: the end of the turn may stand
  // in its place.
  bool closed = false;
  bool opened = false;   // the prompt ended behind what opens a message
  // What says where a message goes: a text, then a marker.
  struct Head {
    std::string text, marker;
  };
  Head reasoning, answer;
  std::optional<Head> commentary{};
  Head call;                 // its text is followed by the tool's name
  bool namespaces = false;   // a tool of type "namespace" is called by its members, as NAME.MEMBER
  // A strict tool's call behind its head, up to the message's end.
  std::function<std::vector<grammar::Elem>(const nlohmann::ordered_json& fn, const std::string& name)> strict;
};
uint32_t message_reply(SchemaRules& c, const OutputSpec& spec, const MessageReply& reply);

}  // namespace mqb::chat
