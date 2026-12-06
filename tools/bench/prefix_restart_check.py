#!/usr/bin/env python3
"""The prefix cache's disk tier across a restart, against a running b70-serve (stdlib only).

    python3 tools/bench/prefix_restart_check.py --life 1|2 --state FILE [--url http://localhost:8000]
        [--requests N] [--count 8] [--max-tokens 32] [--timeout 600]

Life 1 runs on a server started with --prefix-cache-disk DIR and a cold cache; life 2 on the same server started again
over the same DIR (tools/bench/mode_matrix.py --lives 2 does both). Each sends the first --count conversations of
tests/golden/toolcall (with their tools), greedy, thinking off, --requests at a time (b70-serve --max-num-seqs), and
records each answer and usage.prompt_tokens_details.cached_tokens:
  life 1  writes them to --state
  life 2  reads them back and checks each request: the same answer (a restore gives what a cold run gives) and more
          cached tokens than in life 1. The conversations share their system prompt and tools, so in life 1 every one
          after the first reuses that much from RAM; in life 2 the RAM tier starts empty, and a request that reuses
          more than life 1's did read the rest of its prompt back from the disk tier.
Prints one line a request and a last line PASS or FAIL; exits 1 on a FAIL.
"""
import argparse
import json
import os
import sys
import threading
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_cases(root, count):
    """[(name, messages and tools)] of the first `count` conversations of tests/golden/toolcall"""
    d = os.path.join(root, "tests", "golden", "toolcall")
    with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
        names = [e["name"] for e in json.load(f)][:count]
    out = []
    for n in names:
        with open(os.path.join(d, n + ".json"), encoding="utf-8") as f:
            sc = json.load(f)
        out.append((n, {"messages": sc["messages"], "tools": sc["tools"]}))
    return out


def post(url, body, timeout):
    """(status, JSON body)"""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


def answer(body):
    """what a request's answer is, for comparing two runs: the message as written and how it ended"""
    choice = body["choices"][0]
    m = choice.get("message") or {}
    return {"content": m.get("content"), "reasoning": m.get("reasoning_content"),
            "tool_calls": [c.get("function") for c in m.get("tool_calls") or []], "finish": choice.get("finish_reason")}


def judge(cold, now):
    """'' when life 2's request is what it must be against life 1's, else what is wrong"""
    if cold is None or "error" in cold:
        return "no answer from life 1 to compare with"
    if now["answer"] != cold["answer"]:
        return "a different answer than life 1's (cold)"
    if now["cached"] <= cold["cached"]:
        return f"cached {now['cached']} tokens, life 1 {cold['cached']}: nothing read back from the disk tier"
    return ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--life", type=int, choices=(1, 2), required=True)
    p.add_argument("--state", required=True, help="life 1 writes it, life 2 reads it")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--requests", type=int, default=1)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--root", default=ROOT)
    a = p.parse_args()

    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=a.timeout) as r:
        model = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
    cases = load_cases(a.root, max(a.count, a.requests))
    url = base + "/v1/chat/completions"
    got = {}

    def one(name, case):
        body = {"model": model, "max_tokens": a.max_tokens, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False}, **case}
        status, out = post(url, body, a.timeout)
        if status != 200:
            got[name] = {"error": f"HTTP {status}: {json.dumps(out)[:200]}"}
            return
        details = out.get("usage", {}).get("prompt_tokens_details") or {}
        got[name] = {"answer": answer(out), "cached": details.get("cached_tokens", 0),
                     "prompt": out.get("usage", {}).get("prompt_tokens", 0)}

    for i in range(0, len(cases), max(1, a.requests)):
        threads = [threading.Thread(target=one, args=c) for c in cases[i:i + max(1, a.requests)]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    cold = {}
    if a.life == 2:
        with open(a.state, encoding="utf-8") as f:
            cold = json.load(f)
    failed = 0
    for name, _ in cases:
        r = got[name]
        why = r.get("error") or (judge(cold.get(name), r) if a.life == 2 else "")
        failed += bool(why)
        print(f"  {name:32s} prompt {r.get('prompt', 0)} cached {r.get('cached', 0)}"
              + (f" (life 1: {cold[name].get('cached', 0)})" if a.life == 2 and name in cold else "")
              + f"  {'FAIL: ' + why if why else 'ok'}")
    if a.life == 1:
        os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
        with open(a.state, "w", encoding="utf-8") as f:
            json.dump(got, f)
    what = "answered and recorded" if a.life == 1 else "restored from disk with life 1's answers"
    print(f"{'FAIL' if failed else 'PASS'}: life {a.life}, {len(cases) - failed} of {len(cases)} requests {what}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
