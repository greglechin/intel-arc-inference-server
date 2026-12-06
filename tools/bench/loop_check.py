#!/usr/bin/env python3
"""How often a request's answer loops, replayed against a running b70-serve, and whether speculative decoding, the
prefix cache or the sampling settings change that (stdlib only).

    python3 tools/bench/loop_check.py --url http://localhost:8000 (--body FILE | --llama-swap URL [--capture ID])
        [--runs 6] [--first-seed 1] [--max-tokens 4000] [--arms as-sent,spec-off,cache-off,presence-1]
        [--timeout 1200] [--save DIR]

The request is a JSON body (--body), or one llama-swap captured (--llama-swap http://<host>:<port>; --capture ID,
else the captured chat request whose answer repeats itself most). It prints what the request asked for (the sampling
fields, the reasoning effort, tools, how many messages) and how its captured answer ended, then sends it --runs times
an arm, seeds --first-seed onwards (default 1..N), not streamed, at most --max-tokens ids:
  as-sent     the body as it came
  spec-off    the same with the server switched to --spec off in place, which takes the speculative path out of it
  cache-off   the same with the prefix cache switched off in place (--prefix-cache-gb 0), so every run prefills the
              whole prompt instead of restoring it
  presence-1  the body with presence_penalty 1.0 (the Qwen4 model card: 0 to 2 reduces endless repetition)
The switches go through POST /v1/control/reconfigure, which answers clients on the same machine only, and are put back
to what they were after the arm (the prefix cache then starts empty and reads its disk tier again).
An answer loops when more than REPEAT_LIMIT of its reasoning's or its text's 16-token windows already appeared earlier
in it (served_bench.py's rule). Prints each run (ids, finish, the larger repeated share) and per arm how many looped.
Every run's answer is kept as <arm>-seed<N>.json (its reasoning, text, finish, ids and repeated share) under --save,
by default ~/loop-check/<date>-<time>, so a run that looped or ran to --max-tokens can be read afterwards.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_bench import REPEAT_LIMIT, repeated_share  # noqa: E402

ARMS = ("as-sent", "spec-off", "cache-off", "presence-1")
# the in-place switch an arm runs under: (reconfigure key, value)
SWITCH = {"spec-off": ("spec", "off"), "cache-off": ("prefix-cache-gb", "0")}
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
            "logit_bias", "seed", "max_tokens", "reasoning_effort", "chat_template_kwargs")


def get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post(url, body, timeout):
    """(status, JSON body)"""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


def answer_of_stream(text):
    """(reasoning, content, finish) of a captured SSE response"""
    reasoning, content, finish = [], [], None
    for line in text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        for c in json.loads(line[6:]).get("choices", []):
            d = c.get("delta") or {}
            reasoning.append(d.get("reasoning_content") or d.get("reasoning") or "")
            content.append(d.get("content") or "")
            finish = c.get("finish_reason") or finish
    return "".join(reasoning), "".join(content), finish


def answer_of(body):
    """(reasoning, content, finish) of a JSON response"""
    c = body["choices"][0]
    m = c.get("message") or {}
    return m.get("reasoning_content") or m.get("reasoning") or "", m.get("content") or "", c.get("finish_reason")


def captured(base, cid, timeout):
    """(request body, captured answer) of llama-swap capture `cid`, or of the captured chat request that loops most"""
    def load(i):
        c = get(f"{base}/api/captures/{i}", timeout)
        req = json.loads(base64.b64decode(c["req_body"]))
        resp = base64.b64decode(c.get("resp_body") or b"").decode("utf-8", "replace")
        return req, (answer_of_stream(resp) if resp.lstrip().startswith("data:") else answer_of(json.loads(resp)))

    if cid is not None:
        return load(cid)
    rows = get(f"{base}/api/metrics/activity?limit=100", timeout)
    rows = rows.get("data", []) if isinstance(rows, dict) else rows
    best = None
    for r in rows:
        if not r.get("has_capture"):
            continue
        try:
            req, ans = load(r["capture_id"])
        except (OSError, ValueError, KeyError):
            continue
        if "messages" not in req:
            continue
        share = max(repeated_share(ans[0]), repeated_share(ans[1]))
        if best is None or share > best[0]:
            best = (share, r["capture_id"], req, ans)
    if best is None:
        sys.exit("no captured chat request in llama-swap's Activity: name one with --capture, or give --body")
    print(f"capture {best[1]}: the most repeated captured answer ({best[0]:.2f})")
    return best[2], best[3]


def describe(req, ans):
    fields = {k: req[k] for k in SAMPLING if k in req}
    print(f"request: {len(req.get('messages', []))} messages, tools {len(req.get('tools') or [])}, "
          f"{len(json.dumps(req)) // 1000} kB, {json.dumps(fields)}")
    # the earlier turns' thinking the client sent back (Qwen4's template keeps it in the prompt by default)
    turns = [m for m in req.get("messages", []) if m.get("role") == "assistant"]
    back = [m.get("reasoning_content") or m.get("reasoning") or "" for m in turns]
    print(f"assistant turns: {len(turns)}, {sum(map(bool, back))} with their reasoning sent back "
          f"({sum(map(len, back))} chars)")
    if ans is not None:
        reasoning, content, finish = ans
        print(f"captured answer: finish {finish}, reasoning {len(reasoning)} chars (repeated "
              f"{repeated_share(reasoning):.2f}), text {len(content)} chars (repeated {repeated_share(content):.2f})")


def reconfigure(base, key, value, timeout):
    """switch the server's `key` to `value` in place; returns the value it had"""
    status, body = post(base + "/v1/control/reconfigure", {key: value}, timeout)
    if status != 200 or body.get("refused"):
        sys.exit(f"reconfigure {key} {value} refused: HTTP {status} {json.dumps(body)[:300]}")
    return next((s["from"] for s in body.get("applied", []) if s.get("setting") == key), value)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000", help="b70-serve itself, not a proxy in front of it")
    p.add_argument("--body", help="a request body (JSON file)")
    p.add_argument("--llama-swap", help="llama-swap's address, to take the request from its Activity captures")
    p.add_argument("--capture", help="the capture id (default: the captured chat request that loops most)")
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--first-seed", type=int, default=1,
                   help="the first run's seed, so a second replay beside a running one draws other seeds")
    p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--timeout", type=float, default=1200)
    p.add_argument("--save", help="the directory each run's answer is written to",
                   default=os.path.join(os.path.expanduser("~"), "loop-check", time.strftime("%Y%m%d-%H%M%S")))
    a = p.parse_args()
    if bool(a.body) == bool(a.llama_swap):
        p.error("give --body or --llama-swap")
    arms = a.arms.split(",")
    if any(x not in ARMS for x in arms):
        p.error(f"--arms takes {', '.join(ARMS)}")

    if a.body:
        with open(a.body, encoding="utf-8") as f:
            req, ans = json.load(f), None
    else:
        req, ans = captured(a.llama_swap.rstrip("/"), a.capture, a.timeout)
    describe(req, ans)
    os.makedirs(a.save, exist_ok=True)
    print(f"answers saved under {a.save}")
    base = a.url.rstrip("/")
    req = {k: v for k, v in req.items() if k not in ("stream", "stream_options", "max_completion_tokens")}
    req["max_tokens"] = a.max_tokens

    looped = {}
    for arm in arms:
        key, value = SWITCH.get(arm, (None, None))
        was = reconfigure(base, key, value, a.timeout) if key else None
        looped[arm] = 0
        try:
            for seed in range(a.first_seed, a.first_seed + a.runs):
                body = dict(req, seed=seed)
                if arm == "presence-1":
                    body["presence_penalty"] = 1.0
                t0 = time.monotonic()
                status, out = post(base + "/v1/chat/completions", body, a.timeout)
                if status != 200:
                    print(f"  {arm:10s} seed {seed}: HTTP {status} {json.dumps(out)[:200]}")
                    continue
                reasoning, content, finish = answer_of(out)
                share = max(repeated_share(reasoning), repeated_share(content))
                loops = share > REPEAT_LIMIT
                looped[arm] += loops
                ids = out.get("usage", {}).get("completion_tokens", 0)
                with open(os.path.join(a.save, f"{arm}-seed{seed}.json"), "w", encoding="utf-8") as f:
                    json.dump({"arm": arm, "seed": seed, "finish": finish, "ids": ids, "repeated": round(share, 4),
                               "reasoning": reasoning, "content": content}, f, ensure_ascii=False, indent=1)
                print(f"  {arm:10s} seed {seed}: {ids:5d} ids, finish {finish}, repeated {share:.2f}"
                      f"{'  LOOP' if loops else ''}  ({time.monotonic() - t0:.0f} s)", flush=True)
        finally:
            if key and was != value:
                reconfigure(base, key, was, a.timeout)
    print("looped: " + ", ".join(f"{arm} {looped[arm]} of {a.runs}" for arm in arms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
