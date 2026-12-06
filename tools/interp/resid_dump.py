#!/usr/bin/env python3
"""Teacher-force saved loop_check answers through b70-serve --resid-dump and keep each one's residual stream (stdlib).

    python3 tools/interp/resid_dump.py --url http://127.0.0.1:8010 --body ~/loop-capture.json \\
        --runs ~/loop-check/20261206-202006 [--runs DIR ...] --out /mnt/kvcache/resid-dumps \\
        [--clean 12] [--recovered 0.15] [--stride 4] [--layers 0,4,...,40] [--dry-run]

--runs names loop_check save directories (<arm>-seed<N>.json: arm, seed, finish, ids, repeated, reasoning, content).
A run is stuck when it ended `finish length` (at loop_check's --max-tokens cap), recovered when it finished otherwise
with a repeated share of at least --recovered (a spiral that broke out), else clean. The selection is every stuck and
every recovered run plus the first --clean clean runs by seed. Each selected run's prompt is the capture's chat prompt
exactly as /v1/chat/completions renders it - the ids /tokenize gives for its messages, tools, chat_template_kwargs and
reasoning_effort, held to usage.prompt_tokens of one real chat call (max_tokens 1) - which ends with the template's
assistant opening "<|im_start|>assistant\\n<think>", then "\\n" (the newline after <think> the reasoning parser drops)
and the run's saved reasoning. It goes to /v1/completions as text with max_tokens 1 and a "resid_dump" object naming
the reasoning's positions (every --stride-th, aligned so the last reasoning position is kept), so the server's prompt
pass - the same weights and kernels that wrote the answer - computes the residual stream the decode saw for those
tokens, and writes it to its --resid-dump directory. --out is that directory as this machine sees it: the tool checks
the files landed there and keeps index.json beside them (the capture, the runs, their labels and the token ids the
probe needs: "</think>", "\\n", "\\n\\n"). A run whose sidecar is already in --out is skipped, so a stopped run resumes.
Prints per run: positions dumped, bytes, seconds. tools/interp/resid_probe.py reads the result.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

RENDER_KEYS = ("messages", "tools", "chat_template_kwargs", "reasoning_effort")


def post(url, body, timeout):
    """(status, JSON body)"""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


def need(status, body, what):
    if status != 200:
        sys.exit(f"STOP: {what}: HTTP {status} {json.dumps(body)[:400]}")
    return body


def load_runs(dirs):
    """every saved run of the loop_check directories, with its directory, stuck flag and a name unique across them"""
    runs = []
    for d in dirs:
        files = sorted(glob.glob(os.path.join(d, "*-seed*.json")))
        if not files:
            sys.exit(f"STOP: {d} holds no loop_check saves (<arm>-seed<N>.json)")
        for f in files:
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
            r["dir"] = os.path.abspath(d)
            r["stuck"] = r.get("finish") == "length"
            r["name"] = f"{os.path.basename(os.path.normpath(d))}__{r['arm']}-seed{r['seed']}"
            runs.append(r)
    return runs


def select(runs, clean, recovered):
    """every stuck run, every recovered one (not stuck, repeated share >= `recovered`), then the first `clean` clean
    runs by seed"""
    for r in runs:
        r["recovered"] = not r["stuck"] and (r.get("repeated") or 0) >= recovered
    stuck = [r for r in runs if r["stuck"]]
    rec = sorted((r for r in runs if r["recovered"]), key=lambda r: (r["seed"], r["dir"]))
    ok = sorted((r for r in runs if not r["stuck"] and not r["recovered"]), key=lambda r: (r["seed"], r["dir"]))
    return stuck + rec + ok[:clean]


def kind(r):
    return "stuck" if r["stuck"] else "recovered" if r["recovered"] else "clean"


def first_dumped(start, end, stride):
    """the first position of start .. end - 1 taken when every stride-th is kept and end - 1 is"""
    return start + (end - 1 - start) % stride


def git_head():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8010", help="b70-serve --resid-dump itself, on this machine")
    p.add_argument("--body", required=True, help="the captured chat request loop_check replayed (JSON file)")
    p.add_argument("--runs", action="append", required=True, help="a loop_check --save directory (repeatable)")
    p.add_argument("--out", required=True, help="the server's --resid-dump directory as this machine sees it")
    p.add_argument("--clean", type=int, default=12, help="clean runs beside every stuck one, by seed")
    p.add_argument("--recovered", type=float, default=0.15,
                   help="a run that finished with at least this repeated share is kept as recovered")
    p.add_argument("--stride", type=int, default=4, help="dump every k-th reasoning position")
    p.add_argument("--layers", help="comma-separated layer indices (default: the server's - every 4th, the last, "
                                    "and the last layer's output)")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--dry-run", action="store_true", help="tokenize and print the selection, dump nothing")
    a = p.parse_args()
    base = a.url.rstrip("/")
    with open(a.body, "rb") as f:
        raw = f.read()
    body = json.loads(raw)
    runs = select(load_runs(a.runs), a.clean, a.recovered)
    print(f"{len(runs)} runs: {sum(r['stuck'] for r in runs)} stuck, {sum(r['recovered'] for r in runs)} recovered, "
          f"{sum(kind(r) == 'clean' for r in runs)} clean")

    # the chat prompt exactly as the chat route renders it, held to a real chat call's prompt_tokens
    render = {k: body[k] for k in RENDER_KEYS if k in body}
    chat_ids = need(*post(base + "/tokenize", render, a.timeout), "/tokenize of the capture's messages")["tokens"]
    if not a.dry_run:
        call = {k: v for k, v in body.items() if k not in ("stream", "stream_options", "max_completion_tokens")}
        call.update(max_tokens=1, temperature=0)
        got = need(*post(base + "/v1/chat/completions", call, a.timeout), "the chat call")["usage"]["prompt_tokens"]
        if got != len(chat_ids):
            sys.exit(f"STOP: /tokenize renders {len(chat_ids)} ids but the chat route fed {got}: the dumps would sit "
                     "at the wrong positions")
        print(f"chat prompt: {len(chat_ids)} ids (/tokenize = usage.prompt_tokens of a chat call)")
    prompt = need(*post(base + "/detokenize", {"tokens": chat_ids}, a.timeout), "/detokenize")["prompt"]
    if not prompt.endswith("<think>"):
        sys.exit("STOP: the chat prompt does not end in the template's assistant opening \"<think>\": "
                 f"...{prompt[-80:]!r}")

    def ids_of(text):
        return need(*post(base + "/tokenize", {"prompt": text}, a.timeout), "/tokenize")["tokens"]

    special = {"think_end": ids_of("</think>"), "newline": ids_of("\n"), "para": ids_of("\n\n")}
    os.makedirs(a.out, exist_ok=True)
    index_path = os.path.join(a.out, "index.json")
    index: dict = {"runs": []}
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
    index.update(capture=os.path.abspath(a.body), capture_sha256=hashlib.sha256(raw).hexdigest(),
                 chat_prompt_tokens=len(chat_ids), stride=a.stride, git=git_head(), special=special)
    done = {r["name"] for r in index["runs"]}
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    per_position = None
    for r in runs:
        if r["name"] in done and os.path.exists(os.path.join(a.out, r["name"] + ".json")):
            print(f"  {r['name']}: already in {a.out}")
            continue
        text = prompt + "\n" + r["reasoning"]
        ids = ids_of(text)
        if ids[:len(chat_ids)] != chat_ids:
            at = next(i for i, (x, y) in enumerate(zip(ids, chat_ids)) if x != y) if len(ids) >= len(chat_ids) else -1
            sys.exit(f"STOP: {r['name']}: the prompt text does not encode back to the chat render's ids (first "
                     f"difference at {at}); the completion route cannot replay it")
        start, end = len(chat_ids), len(ids)
        frm = first_dumped(start, end, a.stride)
        n = (end - 1 - frm) // a.stride + 1
        label = {k: r.get(k) for k in ("arm", "seed", "finish", "ids", "repeated")}
        label.update(run_dir=r["dir"], stuck=r["stuck"], recovered=r["recovered"], reasoning_start=start,
                     reasoning_tokens=end - start)
        if a.dry_run:
            print(f"  {r['name']}: {kind(r)}, reasoning {end - start} ids, {n} positions")
            continue
        if per_position:   # the space it needs, from the first run's size a position
            free = shutil.disk_usage(a.out).free
            if n * per_position > free - 5e9:
                sys.exit(f"STOP: {r['name']} needs {n * per_position / 1e9:.1f} GB, {a.out} has {free / 1e9:.1f} GB "
                         "free (5 GB kept)")
        field = {"name": r["name"], "from": frm, "stride": a.stride, "labels": label}
        if layers:
            field["layers"] = layers
        t0 = time.monotonic()
        out = need(*post(base + "/v1/completions", {"prompt": text, "max_tokens": 1, "temperature": 0,
                                                    "resid_dump": field}, a.timeout), f"{r['name']}'s dump")
        dumped = out["resid_dump"]
        missing = [f for f in dumped["files"] if not os.path.exists(os.path.join(a.out, f))]
        if missing:
            sys.exit(f"STOP: the server wrote {missing} but {a.out} does not hold them: --out must be the server's "
                     "--resid-dump directory as this machine sees it")
        if out["usage"]["prompt_tokens"] != end:
            sys.exit(f"STOP: {r['name']}: the server prefilled {out['usage']['prompt_tokens']} ids, /tokenize gave "
                     f"{end}")
        per_position = dumped["bytes"] / dumped["positions"]
        print(f"  {r['name']}: {kind(r)}, {dumped['positions']} positions, "
              f"{dumped['bytes'] / 1e9:.2f} GB, {time.monotonic() - t0:.0f} s", flush=True)
        index["runs"] = [x for x in index["runs"] if x["name"] != r["name"]]
        index["runs"].append(dict(label, name=r["name"], prompt_tokens=end, positions=dumped["positions"]))
        with open(index_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(index, f, indent=1)
        os.replace(index_path + ".tmp", index_path)
    print(f"index: {index_path} ({len(index['runs'])} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
