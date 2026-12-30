#pragma once
// Structured output: a request's response_format (OpenAI's json_object and json_schema, the Messages API's
// output_config.format) and its strict tools, as the grammar (mqb/chat/grammar.h) the sampler's logits are masked with.
// Pure host code: no engine, no tokenizer.
//
// JSON Schema to grammar (our own, after llama.cpp's json-schema-to-grammar and xgrammar's builtin JSON grammar):
//
//   type               string, number, integer, boolean, null, object, array, or a list of them
//   object             properties in the order the schema gives them, the ones `required` names always written, the
//                      others optional; additionalProperties false, true or a schema (absent: none beside the
//                      properties, as xgrammar's strict mode, or any member when there are no properties)
//   array              items, prefixItems, minItems, maxItems
//   string             minLength, maxLength (in characters)
//   enum, const        their JSON texts as written by the schema (a string's escapes as the JSON writer makes them)
//   anyOf              any of the schemas; allOf of one schema is that schema
//   $ref, $defs        "#", "#/$defs/NAME", "#/definitions/NAME" and other pointers into the schema (recursion too)
//   annotations        title, description, default, examples, $schema, $id, $comment, ... are read past
//
// Anything else that constrains a value (pattern, format, minimum, maximum, multipleOf, oneOf, not, if/then/else,
// uniqueItems, patternProperties, ...) refuses a strict schema with a 400 naming the keyword; a schema that is not
// strict is enforced without it. Whitespace between tokens is bounded (a space, or a newline and up to 40 spaces or
// tabs of indent), numbers to 20 integer and 20 fraction digits: a model cannot loop inside the JSON on whitespace or
// digits.
//
// The output grammar: the reasoning (free, up to the model's close of it; where the answer is JSON or holds a required
// call the EOS cannot end it), then the answer. With a response_format the
// answer is the JSON value and then the EOS; where the request may call tools the answer may instead be calls, each
// followed by another call or the EOS. A call is left alone (free up to its close) unless its tool is strict: then its
// function name is one of the tools' and its arguments follow the tool's parameter schema, in the format's call syntax
// (mqb/chat/replies.h; a string-typed parameter between tags as raw text up to its close). Without a response_format the
// answer is free text and calls. A format that writes a reply as a list of messages has any number of reasoning ones;
// with a response_format the one message to the user is the JSON value and ends the reply, or calls stand in its place,
// and no other content is written beside it.
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/grammar.h"

namespace mqb::chat {

class Format;   // mqb/chat/format.h

struct StructuredOutput {
  bool json = false;              // the answer is a JSON value
  nlohmann::ordered_json schema;  // with json: the schema it follows (null: any JSON object - json_object)
  bool strict = false;            // a keyword the grammar cannot enforce refuses the request
  std::vector<std::string> strict_tools;   // the tools declared strict, by name
  bool any() const { return json || !strict_tools.empty(); }
};

// A strict schema keyword the grammar cannot enforce, or a schema that is not one: the message names the keyword and
// where it is ("response_format.json_schema.schema/properties/age: \"minimum\" is not enforced ..."). A 400.
struct SchemaError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// OpenAI's `response_format` (null or absent: none; {"type": "text"}: none; json_object; json_schema with its
// json_schema.schema and json_schema.strict) into `out`, checked (SchemaError).
void read_response_format(const nlohmann::ordered_json& response_format, StructuredOutput& out);
// The Messages API's output_config.format (or the earlier output_format): {"type": "json_schema", "schema": ...},
// always strict. Null: none.
void read_output_format(const nlohmann::ordered_json& format, StructuredOutput& out);
// The strict tools of an OpenAI tools array (function.strict true), each one's parameter schema checked as strict.
void read_strict_tools(const nlohmann::ordered_json& tools, StructuredOutput& out);
// `schema` compiled to check it (SchemaError); `where` names it in the message.
void check_schema(const nlohmann::ordered_json& schema, bool strict, const std::string& where);

// One request's output, as its grammar is built from it.
struct OutputSpec {
  StructuredOutput out;
  nlohmann::ordered_json tools;   // the request's (OpenAI form)
  const Format* format = nullptr;   // a chat request's; null: the output is the answer alone
  bool calls_allowed = false;   // tools given and tool_choice not none
  bool call_required = false;   // tool_choice required or a named tool: the server writes the call after the reasoning
  bool starts_thinking = false; // the prompt ended in the reasoning's open
  bool in_answer = false;       // the prompt ended inside the message that is the answer
  // The ids of the format's markers (Format::reply_markers) that are one token each, by their texts.
  std::map<std::string, uint32_t> markers;
  std::vector<uint32_t> eos;
  std::optional<uint32_t> marker(const std::string& text) const;
  bool strict(const nlohmann::ordered_json& fn) const;   // the tool's function `fn` is one of the strict ones
};
// The grammar of one request's output (OutputSpec's); null: nothing of it is constrained. Throws SchemaError where
// OutputSpec's schema does, and for a marker the grammar cannot do without.
std::shared_ptr<const grammar::Grammar> output_grammar(const OutputSpec& spec);
// The key a grammar is cached by: every field of the spec.
std::string output_grammar_key(const OutputSpec& spec);

}  // namespace mqb::chat
