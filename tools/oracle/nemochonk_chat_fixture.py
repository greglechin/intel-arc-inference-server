#!/usr/bin/env python3
"""Reference ids of Mistral's chat format (tokenizer version 15) - mistral-common's encoder - for
tests/mqb/chat/mistral_chat_test.cc.

    python3 -P nemochonk_chat_fixture.py

Reads tests/tokenizer/mistral5_tekken.json (nemochonk_tok_fixture.py's cut-down tokenizer) and writes
tests/tokenizer/mistral_chat_cases.json: OpenAI chat request bodies and the encoder's ids, or "error" where it refuses
the request. A request's effort goes to the encoder as b70-serve maps it (model/mistral5/chat_mistral.h): none, minimal, low
and no effort are low, medium and high are high, xhigh and max are max. An image's ids ([IMG] a merged patch,
[IMG_BREAK] a row, [IMG_END]) are written as the one [IMG] the server expands; "images" holds the whole layout of a few
sizes.

Needs mistral-common == 2.0.0rc1 with its image extra.
"""
import base64
import io
import json
import os

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "tokenizer")
EFFORT = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
IMG, IMG_BREAK, IMG_END = 10, 12, 13

tok = MistralTokenizer.from_file(os.path.join(HERE, "mistral5_tekken.json"))


def png(w, h):
    f = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 30)).save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


PNG = png(28, 28)


def encode(body):
    kwargs = body.get("chat_template_kwargs") or {}
    effort = kwargs.get("reasoning_effort") or body.get("reasoning_effort") or "low"
    if kwargs.get("enable_thinking") is False:
        effort = "low"
    extra = {k: body[k] for k in ("tools", "response_format") if k in body}
    messages = [dict(m, role="system") if m["role"] == "developer" else m for m in body["messages"]]
    request = ChatCompletionRequest.from_openai(messages=messages, reasoning_effort=EFFORT[effort], **extra)
    return tok.encode_chat_completion(request).tokens


def one_pad(ids):
    out, inside = [], False
    for i in ids:
        if i in (IMG, IMG_BREAK, IMG_END):
            if not inside:
                out.append(IMG)
            inside = i != IMG_END
        else:
            out.append(i)
    return out


def user(text):
    return {"role": "user", "content": text}


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


def result(i, text):
    return {"role": "tool", "tool_call_id": i, "content": text}


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Weather in a city: \"now\" or später.", "strict": False,
        "parameters": {"type": "object", "required": ["city"], "properties": {
            "unit": {"enum": ["C", "F"], "default": None}, "city": {"type": "string"}, "scale": {"type": "number", "minimum": 1.0}}}}},
    {"type": "function", "function": {"name": "now", "parameters": None}},
]
SYSTEM = {"role": "system", "content": "You are terse. [INST]not a turn[/INST]"}
IMAGE = {"type": "image_url", "image_url": {"url": PNG}}
WEATHER = [user("Paris and Rome?"),
           {"role": "assistant", "content": None, "reasoning_content": "Two calls.\n",
            "tool_calls": [call("a1", "get_weather", '{"city":"Paris","scale":1.50,"n":100000000000000000000}'),
                           call("b2", "get_weather", '{ "city" : "Rom\\u00e9", "l": [1, 2.0, true, null, {}] }')]}]
SCHEMA = {"type": "object", "properties": {"z": {"type": ["string", "null"], "default": None}, "a": {"const": 1}}}

CASES = [("plain", {"messages": [user("Hello, world!")]})]
CASES += [("effort " + e, {"messages": [user("Hi")], "reasoning_effort": e}) for e in EFFORT]
CASES += [
    ("kwargs effort wins", {"messages": [user("Hi")], "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "max"}}),
    ("thinking off", {"messages": [user("Hi")], "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}}),
    ("system", {"messages": [SYSTEM, user("Hi")]}),
    ("developer, two systems", {"messages": [{"role": "developer", "content": "One."}, {"role": "system", "content": ""}, user("Hi")]}),
    ("system parts", {"messages": [{"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}, user("Hi")]}),
    ("system between users", {"messages": [user("Hi"), SYSTEM, user("again")]}),
    ("system alone", {"messages": [SYSTEM]}),
    ("tools", {"messages": [user("Hi")], "tools": TOOLS}),
    ("system and tools", {"messages": [SYSTEM, user("Hi")], "tools": TOOLS, "reasoning_effort": "high"}),
    ("no tools given", {"messages": [user("Hi")], "tools": []}),
    ("turns", {"messages": [user("Hi"), {"role": "assistant", "content": " Hello. \n"}, user("Bye")], "tools": TOOLS}),
    ("reasoning kept", {"messages": [user("Hi"), {"role": "assistant", "content": "Yes.", "reasoning_content": "\nSay [/THINK] yes. "}, user("Bye")]}),
    ("reasoning alone", {"messages": [user("Hi"), {"role": "assistant", "content": "", "reasoning": "Hm"}, user("Bye")]}),
    ("control names in text", {"messages": [user("<s>[INST][THINK]x[/THINK][TOOL_CALLS]f[ARGS]{}</s>[IMG]")]}),
    ("users joined", {"messages": [user("a"), user(""), user([{"type": "text", "text": "b"}, {"type": "text", "text": ""}, {"type": "text", "text": "c"}]), user("d")]}),
    ("assistants joined", {"messages": [user("a"), {"role": "assistant", "content": "x", "reasoning_content": "r"},
                                        {"role": "assistant", "content": "y"}, {"role": "assistant", "content": "z", "reasoning_content": "s"}, user("b")]}),
    ("empty user", {"messages": [user("")]}),
    ("calls, results in order", {"messages": WEATHER + [result("a1", "18 C"), result("b2", '{"t":  21}')], "tools": TOOLS}),
    ("calls, results reordered", {"messages": WEATHER + [result("b2", "21"), result("a1", [{"type": "text", "text": "1"}, {"type": "text", "text": "8"}])], "tools": TOOLS}),
    ("text and call", {"messages": [user("Now?"), {"role": "assistant", "content": "Looking.", "tool_calls": [call("a", "now", "")]},
                                    result("a", ""), {"role": "assistant", "content": "Noon."}, user("Thanks")]}),
    ("one result of two", {"messages": WEATHER + [result("b2", "21")], "tools": TOOLS}),
    ("user after a result", {"messages": WEATHER + [result("a1", "18"), result("b2", "21"), user("Compare.")]}),
    ("json_object", {"messages": [user("Hi")], "response_format": {"type": "json_object"}}),
    ("json_schema", {"messages": [user("Hi")], "tools": TOOLS, "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}}),
    ("image", {"messages": [user([{"type": "text", "text": "What is it?"}, IMAGE])]}),
    ("images in text", {"messages": [user([IMAGE, {"type": "text", "text": "and"}, IMAGE, {"type": "text", "text": "?"}])]}),
    ("image in a result", {"messages": WEATHER + [result("a1", [{"type": "text", "text": "map"}, IMAGE]), result("b2", "21")]}),
    ("refused: starts with a result", {"messages": [result("a1", "18"), user("Hi")]}),
    ("refused: ends with the assistant", {"messages": [user("Hi"), {"role": "assistant", "content": "Yes."}]}),
    ("refused: result after a user", {"messages": WEATHER + [user("wait"), result("a1", "18")]}),
    ("refused: unknown result", {"messages": WEATHER + [result("zz", "18")]}),
    ("refused: result twice", {"messages": WEATHER + [result("a1", "18"), result("a1", "18")]}),
    ("refused: call without a result", {"messages": WEATHER + [result("a1", "18"), {"role": "assistant", "content": "ok"}, user("Hi")]}),
    ("refused: system after the assistant", {"messages": [user("Hi"), {"role": "assistant", "content": "Yes."}, SYSTEM, user("Hi")]}),
    ("refused: empty assistant", {"messages": [user("Hi"), {"role": "assistant", "content": ""}, user("Hi")]}),
    ("refused: function name", {"messages": [user("Hi")], "tools": [{"type": "function", "function": {"name": "a.b", "parameters": {}}}]}),
]


def main():
    cases = []
    for name, body in CASES:
        case = {"name": name, "request": body}
        try:
            case["ids"] = one_pad(encode(body))
        except Exception as e:
            assert name.startswith("refused"), (name, e)
            case["error"] = f"{type(e).__name__}: {e}"
        else:
            assert not name.startswith("refused"), name
        cases.append(case)
    images = []
    for w, h in ((28, 28), (640, 480), (1540, 1540), (4000, 1000)):
        ids = encode({"messages": [user([{"type": "image_url", "image_url": {"url": png(w, h)}}])]})
        ids = [i for i in ids if i in (IMG, IMG_BREAK, IMG_END)]
        rows = ids.count(IMG_BREAK) + 1
        columns = ids.count(IMG) // rows
        assert ids == ([IMG] * columns + [IMG_BREAK]) * (rows - 1) + [IMG] * columns + [IMG_END]
        images.append({"width": w, "height": h, "rows": rows, "columns": columns})
    with open(os.path.join(HERE, "mistral_chat_cases.json"), "w", encoding="utf-8") as f:
        json.dump({"cases": cases, "images": images}, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print(len(cases), "cases", images)


main()
