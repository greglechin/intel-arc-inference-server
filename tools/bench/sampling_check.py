#!/usr/bin/env python3
"""logit_bias, the presence and frequency penalties and min_p against a running b70-serve (stdlib only).

    python3 tools/bench/sampling_check.py [--url http://localhost:8000] [--requests N] [--case NAME]
        [--opener TEXT | --ban-id ID] [--max-tokens 256] [--timeout 600]

The check is the request that showed these fields being dropped: one that bans the tool-call opener with logit_bias
must not open a tool call. It takes one conversation of tests/golden/toolcall (its tools and messages; the model
answers it with a tool call) and sends it as:
  plain           as it is, greedy, thinking off: must answer with a tool call, else the case proves nothing here
  banned          greedy, logit_bias -100 on the opener (its id from /tokenize), reasoning_effort "none": must answer
                  in text - finish_reason stop or length, no tool call, the opener nowhere in the content
  banned sampled  as banned, at temperature 0.7, top-p 0.8, top-k 20, min_p 0.05, presence_penalty 1.5 and
                  frequency_penalty 0.5 (Qwen's no-thinking sampling, with both penalties on)
--requests N sends N at once, as N clients of a server serving several requests (b70-serve --max-num-seqs): one plain
and the rest banned, greedy and sampled in turn, so a request without the fields runs beside ones with them and has
to keep its tool call. With N = 1 the three go one after the other.
Prints one line a request and a last line PASS or FAIL; exits 1 on a FAIL.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLED = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.05, "presence_penalty": 1.5,
           "frequency_penalty": 0.5}


def load_case(root, name):
    """(name, the conversation's messages and tools): `name`, or the manifest's first"""
    d = os.path.join(root, "tests", "golden", "toolcall")
    if name is None:
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            name = json.load(f)[0]["name"]
    with open(os.path.join(d, name + ".json"), encoding="utf-8") as f:
        sc = json.load(f)
    return name, {"messages": sc["messages"], "tools": sc["tools"]}


def request_body(model, case, kind, ban_id, max_tokens, seed):
    """kind: plain, banned or sampled (banned and sampled)"""
    b = {"model": model, "max_tokens": max_tokens, "temperature": 0.0, **case}
    if kind == "plain":
        b["chat_template_kwargs"] = {"enable_thinking": False}
        return b
    b["logit_bias"] = {str(ban_id): -100}
    b["reasoning_effort"] = "none"
    if kind == "sampled":
        b.update(SAMPLED)
        b["seed"] = seed
    return b


def verdict(kind, status, body, opener):
    """'' when the response is what its kind must give, else what is wrong with it"""
    if status != 200:
        return f"HTTP {status}: {json.dumps(body)[:200]}"
    choice = body["choices"][0]
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    finish = choice.get("finish_reason")
    content = message.get("content") or ""
    if kind == "plain":
        return "" if calls else f"no tool call (finish {finish}): pick another --case for this model"
    if calls or finish == "tool_calls":
        return "opened a tool call through the ban"
    if opener in content:
        return "the opener is in the content"
    if not content.strip():
        return "empty answer"
    if finish not in ("stop", "length"):
        return f"finish {finish}"
    return ""


def post(url, body, timeout):
    """(status, JSON body)"""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


def kinds(n):
    """the requests' kinds: plain, banned, sampled with N = 1; one plain and the rest banned and sampled in turn"""
    if n == 1:
        return ["plain", "banned", "sampled"]
    return ["plain"] + ["banned" if i % 2 == 0 else "sampled" for i in range(n - 1)]


def opener_id(base, opener, timeout):
    status, body = post(base + "/tokenize", {"prompt": opener}, timeout)
    ids = body.get("tokens", []) if status == 200 else []
    if len(ids) != 1:
        sys.exit(f"/tokenize gave {ids or body} for {opener!r}, not one id: name the opener's id with --ban-id")
    return ids[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--requests", type=int, default=1)
    p.add_argument("--case", help="a conversation of tests/golden/toolcall (default: the manifest's first)")
    p.add_argument("--opener", default="<tool_call>", help="the text that opens a tool call in the model's format")
    p.add_argument("--ban-id", type=int, help="the opener's id, when /tokenize does not give it as one id")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--root", default=ROOT)
    a = p.parse_args()

    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=a.timeout) as r:
        model = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
    ban_id = a.ban_id if a.ban_id is not None else opener_id(base, a.opener, a.timeout)
    name, case = load_case(a.root, a.case)
    print(f"{model}: case {name}, banning id {ban_id} ({a.opener}), {a.requests} at once")

    url = base + "/v1/chat/completions"
    ks = kinds(max(1, a.requests))
    results = {}

    def one(i):
        t0 = time.monotonic()
        status, body = post(url, request_body(model, case, ks[i], ban_id, a.max_tokens, seed=i), a.timeout)
        results[i] = (status, body, time.monotonic() - t0)

    if a.requests <= 1:
        for i in range(len(ks)):
            one(i)
    else:
        threads = [threading.Thread(target=one, args=(i,)) for i in range(len(ks))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    failed = 0
    for i, (status, body, secs) in sorted(results.items()):
        why = verdict(ks[i], status, body, a.opener)
        failed += bool(why)
        choice = body["choices"][0] if status == 200 else {}
        ids = body.get("usage", {}).get("completion_tokens", 0) if status == 200 else 0
        calls = len((choice.get("message") or {}).get("tool_calls") or [])
        print(f"  {i:2d} {ks[i]:8s} HTTP {status} finish {choice.get('finish_reason')} tool calls {calls} "
              f"{ids} ids {secs:.1f} s  {'FAIL: ' + why if why else 'ok'}")
    print(f"{'FAIL' if failed else 'PASS'}: {len(ks) - failed} of {len(ks)} requests as expected")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
