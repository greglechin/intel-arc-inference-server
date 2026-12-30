#pragma once
// Tool calls as XML parameters and a <think> block, a dialect several models write. In the generated text:
//   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
// (vLLM's qwen3_xml / qwen3_coder format; tools/toolcall/score.py is the reference reading). With thinking on the prompt
// ends in the reasoning's open tag, so the output up to "</think>" is reasoning.
//
// QwenXml is the whole format of a model that writes its prompt with the checkpoint's template; a model whose prompt is
// another's derives from it and says what differs.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/format.h"
#include "mqb/chat/parser.h"
#include "mqb/chat/schema_rules.h"

namespace mqb::chat {

// thinking: the prompt ended in "<think>\n". tools: the request's "tools" array or null.
ParsedOutput parse_output(const std::string& text, bool thinking, const nlohmann::json& tools);

// Incremental form of parse_output: the concatenation of the deltas of any split of
// a text equals parse_output of the whole text (call ids aside, which each stream
// draws itself). Holds back only what may still be a tag, a call until it closes, and calls in open thinking (above).
class OutputStream : public OutputParser {
 public:
  OutputStream(bool thinking, nlohmann::json tools);

  // A call still open when generation ends is DROPPED - neither a call nor content - unless its </function> had closed
  // (only </tool_call> missing: the call is complete). On by default for every model: a call cut
  // by max_tokens is never executed with only the parameters that closed. Off: the call is emitted with those.
  void set_drop_cut_calls(bool on) { drop_cut_calls_ = on; }

 private:
  enum class State { ReasoningStart, Reasoning, Body, Call };
  void run(std::vector<Delta>& out, bool final, bool eos) override;
  Run read_run(const std::string& text, size_t at) const override;
  void content(std::vector<Delta>& out, const std::string& text);
  bool close_call(std::vector<Delta>& out, const std::string& body, bool final);

  State state_;
  nlohmann::json tools_;
  std::string held_ws_;     // Reasoning: trailing whitespace; Body: leading ws of a segment
  bool skip_ws_ = false;    // Body: drop whitespace until the next non-space (after a tag)
  bool seg_started_ = false;
  uint32_t calls_ = 0;
  uint64_t seed_;
  bool drop_cut_calls_ = true;
};

// How the dialect writes a call's parameter.
inline const ParamSyntax kQwenParam = {"<parameter=", ">\n", "\n</parameter>"};

class QwenXml : public Format {
 public:
  // `think`: what the prompt ends in where the output opens with reasoning; `gap`: what stands between the reasoning's
  // close and the answer.
  explicit QwenXml(Facts facts, std::string think = "<think>\n", std::string gap = "\n\n");

  Prompt prompt(const Ask& ask, TemplateIface& tmpl) const override;
  GuardTags guard_tags(const std::string& prompt, bool calls) const override;
  std::unique_ptr<OutputParser> parser(const std::string& prompt, const nlohmann::json& tools) const override;
  CallOpening call_opening(const std::string& prompt, const std::string& name, bool thinking) const override;
  std::vector<std::string> call_markers() const override { return {"<tool_call>"}; }
  std::vector<std::string> system_marks() const override { return {"<|im_start|>", "system"}; }
  uint32_t system_end(std::span<const uint32_t> ids, std::span<const uint32_t> marks) const override;
  std::vector<std::string> reply_markers() const override;
  uint32_t reply(SchemaRules& rules, const OutputSpec& spec) const override;

 private:
  std::string think_, gap_;
};
// The dialect with the checkpoint's own template.
const Format& qwen_xml();

}  // namespace mqb::chat
