#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/deps.h"
#include "server/toolcall.h"

namespace server {

struct Request {
  bool chat = false;
  // In the request body's key order: the chat template prints it (tools via tojson, call arguments via | items), and
  // transformers / vLLM render a client's dicts in their order - a sorted copy is another prompt (the
  // server's ids then differ from the reference set's), and a sorted echo of the model's own call is not the ids it generated.
  nlohmann::ordered_json messages;
  nlohmann::ordered_json tools;
  bool enable_thinking = true;
  // chat_template_kwargs as sent (an object; enable_thinking included). Which of
  // them reach the template, and which the output parser reads, is the model's
  // (server/chat_format.h).
  nlohmann::json template_kwargs = nlohmann::json::object();
  std::string prompt;
  std::optional<uint32_t> max_tokens;
  uint32_t min_tokens = 0;
  bool ignore_eos = false;
  bool stream = false;
  bool include_usage = false;
  std::vector<std::string> stop;
  bool return_token_ids = false;
  Sampling sampling;
  std::string model;
  // the OpenAI top-level `reasoning_effort` as sent (null when absent). Which models read it, and how, is
  // the chat format's (Kolibri-1 hands it to its template);
  // every other model ignores it, as before.
  nlohmann::json reasoning_effort;
};

struct BadRequest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

Request parse_request(const std::string& body, bool chat);
// with the model's sampling defaults - what a request that names no temperature / top_p /
// top_k samples with (b70-serve sets them for every model from its generation_config.json). The two-argument form
// is this one with Sampling{}.
Request parse_request(const std::string& body, bool chat, const Sampling& defaults);
// generation_config.json's sampling fields as defaults: do_sample true -> sampled (greedy when it is
// false or absent, or temperature is 0), temperature / top_p / top_k / repetition_penalty / min_p / presence_penalty /
// frequency_penalty where present (vLLM takes those from the file too), and for a field
// the file does not name Hugging Face's GenerationConfig default (temperature 1.0, top_k 50, top_p 1.0, penalty 1.0;
// before it, Sampling{}'s top_k 20 / top_p 0.95, which no served model's file left to the default).
// Throws std::invalid_argument naming a field of the wrong type or range.
Sampling generation_sampling(const nlohmann::json& generation_config);
// generation_config.json's `eos_token_id` - an integer or a non-empty list of integers (HF allows both); anything
// else throws std::invalid_argument naming the key. (b70-serve's eos_ids, which used to hold this, calls it.)
std::vector<uint32_t> generation_eos_ids(const nlohmann::json& generation_config);
// generation_config.json's `stop_strings` - absent: none; a string, or a list of strings (Hugging Face
// allows both; openvino.genai's reader fixed the string form, d54d3768). Anything else throws std::invalid_argument
// naming the key. b70-serve merges them with every request's `stop` (Options::stop_strings).
std::vector<std::string> generation_stop_strings(const nlohmann::json& generation_config);

std::string error_body(const std::string& message, const std::string& type);

struct Usage {
  uint32_t prompt_tokens = 0;
  uint32_t completion_tokens = 0;
  uint32_t cached_tokens = 0;  // chat: usage.prompt_tokens_details.cached_tokens
  // chat: usage.completion_tokens_details.reasoning_tokens - the generated ids up to the last one whose text was
  // reasoning (0 when none was); the answer is the ids after them.
  uint32_t reasoning_tokens = 0;
  // The llama.cpp server's `timings` object (--request-timings), in the response where it puts it: the counts follow
  // from the ones above (prompt_n = prompt_tokens - cached_tokens, cache_n = cached_tokens, predicted_n =
  // completion_tokens). prompt_ms: the start of the request's work to its first generated id - template, tokenizing,
  // image encoding, prefix-cache restore and prefill - without the time it queued behind other requests;
  // predicted_ms: the first generated id to the last. Without `timings` the response has none.
  bool timings = false;
  double prompt_ms = 0, predicted_ms = 0;
  // Drafts the speculative proposers (MTP, DFlash, prompt lookup) made, and the ones kept; `timings` leaves both out
  // when none were made, as llama.cpp does.
  uint32_t draft_n = 0, draft_n_accepted = 0;
};

std::string completion_body(const Request& r, const std::string& id, uint64_t created,
                            const std::string& text, const std::string& finish_reason, Usage u,
                            const std::vector<uint32_t>* prompt_ids,
                            const std::vector<uint32_t>* out_ids,
                            const ParsedOutput* parsed = nullptr);  // chat: reasoning, calls
std::string stream_frame_role(const Request& r, const std::string& id, uint64_t created);
std::string stream_frame_text(const Request& r, const std::string& id, uint64_t created,
                              const std::string& text);
std::string stream_frame_reasoning(const Request& r, const std::string& id, uint64_t created,
                                   const std::string& text);
std::string stream_frame_tool_call(const Request& r, const std::string& id, uint64_t created,
                                   const ToolCall& call, uint32_t index);
// `timings`: the request's usage when this is the last frame (no usage chunk follows): its `timings`, if it has them,
// go in this frame.
std::string stream_frame_finish(const Request& r, const std::string& id, uint64_t created,
                                const std::string& finish_reason, const Usage* timings = nullptr);
std::string stream_frame_usage(const Request& r, const std::string& id, uint64_t created,
                               Usage u);
inline const char* kDone = "data: [DONE]\n\n";
std::string models_body(const std::string& served_name, uint64_t created, uint32_t max_len);

}  // namespace server
