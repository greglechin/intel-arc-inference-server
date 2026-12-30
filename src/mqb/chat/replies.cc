#include "mqb/chat/replies.h"

#include <algorithm>

namespace mqb::chat {
namespace {
using ojson = nlohmann::ordered_json;
using grammar::Elem;
using grammar::Grammar;
}  // namespace

uint32_t marked_reply(SchemaRules& c, const OutputSpec& spec, const MarkedReply& reply) {
  Grammar& g = c.grammar();
  const std::optional<uint32_t> think_open = spec.marker(reply.think_open), think_close = spec.marker(reply.think_close),
                                call_open = spec.marker(reply.call_open), call_close = spec.marker(reply.call_close);
  if ((spec.starts_thinking || reply.opens_thinking) && !think_close)
    throw SchemaError("structured output: the model's close of its reasoning is not one token");
  const uint32_t lead = c.ws_bounded(8);
  const Elem eos = g.marker(spec.eos);

  // one call after its open marker
  const bool ends = !reply.call_close.empty();
  const bool calls = spec.calls_allowed && call_open && (!ends || call_close);
  uint32_t call = Grammar::kNoRule;
  if (calls) {
    std::vector<const ojson*> fns;
    if (spec.tools.is_array())
      for (const ojson& t : spec.tools)
        if (const ojson* fn = tool_function(t)) fns.push_back(fn);
    call = g.add_rule();
    if (ends && std::ranges::none_of(fns, [&](const ojson* fn) { return spec.strict(*fn); }))
      g.alt(call, {g.free({*call_close}), g.marker({*call_close})});
    else
      reply.calls(fns, call);
  }

  const uint32_t answer = g.add_rule();
  // what follows a call: more of the answer, or only another call or the end of the turn
  uint32_t called = answer;
  if (calls && !ends) {
    called = g.add_rule();
    g.alt(called, {g.marker({*call_open}), Grammar::ref(call), Grammar::ref(called)});
    g.alt(called, {eos});
  }
  if (spec.out.json) {
    const uint32_t value = spec.out.schema.is_null() ? c.any_object() : c.value(spec.out.schema, "");
    g.alt(answer, {Grammar::ref(lead), Grammar::ref(value), Grammar::ref(lead), eos});
    if (calls) {   // calls in place of the JSON: each followed by another or the EOS
      const uint32_t after = g.add_rule();
      g.alt(after, {Grammar::ref(lead), g.marker({*call_open}), Grammar::ref(call), Grammar::ref(after)});
      g.alt(after, {Grammar::ref(lead), eos});
      g.alt(answer, {Grammar::ref(lead), g.marker({*call_open}), Grammar::ref(call), Grammar::ref(after)});
    }
  } else if (calls) {   // free text, its calls held to their tools
    std::vector<uint32_t> stop = spec.eos;
    stop.push_back(*call_open);
    g.alt(answer, {g.free(stop), g.marker({*call_open}), Grammar::ref(call), Grammar::ref(called)});
    g.alt(answer, {g.free(stop), eos});
  } else {
    g.alt(answer, {g.free({})});
  }

  uint32_t begin = answer;
  if (calls && spec.call_required && !spec.out.json) {
    // the text before the required call neither ends the reply nor opens a reasoning
    std::vector<uint32_t> stop = spec.eos;
    stop.push_back(*call_open);
    if (think_open) stop.push_back(*think_open);
    begin = g.seq({g.free(stop), g.marker({*call_open}), Grammar::ref(call), Grammar::ref(called)});
  }

  std::vector<Elem> root;
  // with a JSON answer or a required call the reasoning may not end the reply
  std::vector<uint32_t> stop = spec.out.json || spec.call_required ? spec.eos : std::vector<uint32_t>{};
  if (think_close) stop.push_back(*think_close);
  if (spec.starts_thinking) {
    root = {g.free(stop), g.marker({*think_close})};
  } else if (reply.opens_thinking && think_open) {
    const uint32_t think = g.add_rule();
    g.alt(think, {});
    g.alt(think, {Grammar::ref(lead), g.marker({*think_open}), g.free(stop), g.marker({*think_close})});
    root = {Grammar::ref(think)};
  }
  root.push_back(Grammar::ref(begin));
  return g.seq(root);
}

// From where the prompt ended. `first` is a message before any call, `later` one after a call; both begin behind what
// opens a message.
uint32_t message_reply(SchemaRules& c, const OutputSpec& spec, const MessageReply& reply) {
  const bool json = spec.out.json, must = spec.calls_allowed && spec.call_required;
  if (!json && !spec.calls_allowed) return Grammar::kNoRule;
  Grammar& g = c.grammar();
  const auto id = [&](const std::string& marker) {
    if (const auto one = spec.marker(marker)) return *one;
    throw SchemaError("structured output: a marker of the model's message format is not one token");
  };
  std::vector<uint32_t> stop = spec.eos;
  for (const std::string& marker : {reply.start, reply.end, reply.call.marker}) stop.push_back(id(marker));
  const Elem eos = g.marker(spec.eos), end = g.marker({id(reply.end)}), free = g.free(stop);
  const uint32_t first = g.add_rule(), later = g.add_rule();
  // the next message after one that ended (its end marker is this rule's where a message does not hold its own)
  const auto next = [&](uint32_t message) {
    std::vector<Elem> e;
    if (!reply.closed) e.push_back(end);
    e.push_back(g.marker({id(reply.start)}));
    e.append_range(g.lit(reply.role));
    e.push_back(Grammar::ref(message));
    return g.seq(e);
  };
  const uint32_t to_first = next(first), to_later = next(later);
  // what follows a message that is neither the JSON answer nor a call: the reply may end there unless it owes one
  const uint32_t open_end = g.add_rule(), after_call = g.add_rule();
  g.alt(open_end, {Grammar::ref(to_first)});
  if (!json && !must) g.alt(open_end, {eos});
  g.alt(after_call, {Grammar::ref(to_later)});
  g.alt(after_call, {eos});
  if (!reply.closed) g.alt(after_call, {end, eos});

  const auto opened = [&](const MessageReply::Head& head) {
    std::vector<Elem> e = g.lit(head.text);
    e.push_back(g.marker({id(head.marker)}));
    return e;
  };
  const auto message = [&](std::vector<Elem> head, uint32_t after) {
    head.push_back(free);
    if (reply.closed) head.push_back(end);
    head.push_back(Grammar::ref(after));
    return head;
  };
  for (const auto& [rule, after] : {std::pair{first, open_end}, std::pair{later, after_call}}) {
    g.alt(rule, message(opened(reply.reasoning), after));
    if (json) continue;
    if (reply.commentary) g.alt(rule, message(opened(*reply.commentary), after));
    if (rule == later || !must) g.alt(rule, message(opened(reply.answer), after));
  }
  const uint32_t root = g.add_rule();
  if (json) {
    const Elem lead = Grammar::ref(c.ws_bounded(8));
    std::vector<Elem> e = {lead, Grammar::ref(spec.out.schema.is_null() ? c.any_object() : c.value(spec.out.schema, "")),
                           lead};
    if (reply.closed) e.push_back(end);
    e.push_back(eos);
    const uint32_t answer = g.seq(e);
    std::vector<Elem> head = opened(reply.answer);
    head.push_back(Grammar::ref(answer));
    g.alt(first, head);
    if (spec.in_answer) g.alt(root, {Grammar::ref(answer)});
  } else if (spec.in_answer) {
    g.alt(root, message({}, open_end));
  }

  if (spec.calls_allowed && spec.tools.is_array()) {
    const uint32_t call = g.add_rule();   // a call behind what opens its message, up to the message's end
    std::vector<std::string> begun;       // the texts a message may begin with
    if (!reply.reasoning.text.empty()) begun.push_back(reply.reasoning.text);
    if (reply.commentary && !reply.commentary->text.empty()) begun.push_back(reply.commentary->text);
    const auto name_of = [](const ojson& fn) { return fn.at("name").get<std::string>(); };
    const auto add = [&](const std::string& to, const ojson* strict) {
      begun.push_back(reply.call.text + to);
      std::vector<Elem> e = g.lit(begun.back());
      e.push_back(g.marker({id(reply.call.marker)}));
      if (strict) e.append_range(reply.strict(*strict, to));
      else e.push_back(free);
      if (reply.closed) e.push_back(end);
      g.alt(call, e);
    };
    for (const ojson& t : spec.tools) {
      const ojson* fn = tool_function(t);
      if (!fn) continue;
      if (reply.namespaces && t.contains("type") && t.at("type") == "namespace") {   // its members are the recipients
        if (t.contains("tools") && t.at("tools").is_array())
          for (const ojson& inner : t.at("tools"))
            if (const ojson* member = tool_function(inner)) add(name_of(*fn) + "." + name_of(*member), nullptr);
        continue;
      }
      add(name_of(*fn), spec.strict(*fn) ? fn : nullptr);
    }
    g.alt(first, {Grammar::ref(call), Grammar::ref(after_call)});
    g.alt(later, {Grammar::ref(call), Grammar::ref(after_call)});
    // a message the model has begun and the server closes as an empty one before it writes the call
    const std::vector<Elem> closed_empty =
        reply.closed ? std::vector<Elem>{end, Grammar::ref(to_first)} : std::vector<Elem>{Grammar::ref(to_first)};
    if (must) {
      const uint32_t empty = g.add_rule();
      g.alt(empty, closed_empty);
      if (!reply.closed) g.alt(empty, {g.marker({id(reply.call.marker)}), Grammar::ref(to_first)});
      for (const std::string& text : begun) {
        uint32_t rest = empty;
        for (size_t i = text.size(); i-- > 0;) {
          const uint32_t from = g.add_rule();
          g.alt(from, {g.byte(static_cast<unsigned char>(text[i])), Grammar::ref(rest)});
          if (i != 0) g.alt(from, {Grammar::ref(empty)});
          rest = from;
        }
        g.alt(first, {Grammar::ref(rest)});
      }
    }
    if (spec.in_answer) {   // the answer's message closed empty, or the call written into one that has its own end
      g.alt(root, closed_empty);
      if (reply.closed) g.alt(root, {Grammar::ref(call), Grammar::ref(after_call)});
    }
  }
  if (!spec.in_answer) g.alt(root, {Grammar::ref(reply.opened ? first : to_first)});
  return root;
}

}  // namespace mqb::chat
