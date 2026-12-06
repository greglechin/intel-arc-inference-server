#!/usr/bin/env python3
"""Start b70-serve in each serving mode in turn and run one check against each (docker; stdlib only).

    python3 tools/bench/mode_matrix.py --image IMAGE --model PATH [--like CONTAINER] [--draft-model PATH]
        [--docker-arg ARG ...] [--serve-arg ARG ...] [--lives N] [--only MODE,...] [--port 8099] [--out DIR]
        [--start-timeout 1200] [--stop-timeout 300] [--list]
        -- CHECK COMMAND ...

The modes are the ones a change to a decode or prompt path has to hold in: the MTP head and the DFlash 2 drafter,
each on one card, `pp`, `tp` and `replica`, with one request and with the most at once the mode takes
(docs/17-running-models.md: 4 a card, `tp` 8 or 4 beside the drafter, `replica` 4 on each card). For each:
  docker run -d --device /dev/dri IMAGE MODEL --parallel P --max-num-seqs N --spec S --prefix-split-last
             [--draft-model D, with dflash]
then wait for /health, run CHECK with {url}, {requests} and {mode} (the mode's name, for a per-mode output path)
replaced, stop the server (docker stop: SIGTERM, so it finishes its prefix cache's disk writes), keep its log and
remove the container. --serve-arg adds a b70-serve argument ({mode} replaced: `--serve-arg=--prefix-cache-disk
--serve-arg /kv/{mode}`; one that starts with - takes the = form, as for --docker-arg=-v). --lives 2 starts the same
server again after the stop and runs CHECK again with {life} 2: a restart check (the second life's prefix cache
restored from the first's disk tier).
A mode the server refuses to start is a row that says so, with its log's last line.
--like CONTAINER copies a running container's mounts, the environment it sets beyond its image's, its group-adds,
ulimits, shm size, IPC mode and added capabilities - the model's drives and caches - but not its device choice
(ZE_AFFINITY_MASK, ONEAPI_DEVICE_SELECTOR): every run gets every card. Its --draft-model, if it names one, is the
default of --draft-model.
Writes OUT/<mode>.log (the server's), OUT/<mode>.check.txt (the check's output; with --lives, <mode>.life<N>.*)
and OUT/results.md (a row a mode), and prints the table. Stop whatever else holds the cards first.

    python3 tools/bench/mode_matrix.py --image b70:pr --model /models/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ \\
        --like qwen4 -- python3 tools/bench/sampling_check.py --url {url} --requests {requests}
"""
import argparse
import grp
import json
import os
import subprocess
import sys
import time
import urllib.request

# (spec, --parallel, --max-num-seqs): one request and the most at once each mode takes
MODES = [(spec, par, n) for spec in ("mtp", "dflash") for par, n in
         (("1", 1), ("1", 4), ("pp", 1), ("pp", 4), ("tp", 1), ("tp", 8 if spec == "mtp" else 4), ("replica", 8))]
DEVICE_ENV = ("ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR")


def mode_name(spec, par, n):
    return f"{spec}-{'1card' if par == '1' else par}-{n}"


def inspect(kind, name):
    return json.loads(subprocess.run(["docker", kind, "inspect", name], check=True, capture_output=True,
                                     text=True).stdout)[0]


def like_args(c, image_env):
    """(docker run arguments, its --draft-model or None) from a container's and its image's `docker inspect`"""
    args = []
    for m in c.get("Mounts", []):
        src = m["Source"] if m["Type"] == "bind" else m["Name"]
        args += ["-v", f"{src}:{m['Destination']}" + ("" if m.get("RW", True) else ":ro")]
    for e in c["Config"].get("Env") or []:
        if e not in image_env and e.split("=", 1)[0] not in DEVICE_ENV:
            args += ["-e", e]
    h = c["HostConfig"]
    for g in h.get("GroupAdd") or []:
        args += ["--group-add", g]
    for u in h.get("Ulimits") or []:
        args += ["--ulimit", f"{u['Name']}={u['Soft']}:{u['Hard']}"]
    if h.get("ShmSize") and h["ShmSize"] != 64 * 1024 * 1024:
        args += ["--shm-size", str(h["ShmSize"])]
    if h.get("IpcMode") == "host":
        args += ["--ipc", "host"]
    for cap in h.get("CapAdd") or []:
        args += ["--cap-add", cap]
    cmd = c["Config"].get("Cmd") or []
    draft = cmd[cmd.index("--draft-model") + 1] if "--draft-model" in cmd[:-1] else None
    return args, draft


def render_gid():
    try:
        return str(grp.getgrnam("render").gr_gid)
    except KeyError:
        return None


def healthy(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def run_mode(a, base_args, draft, spec, par, n):
    """(seconds to ready of each life, the row's text)"""
    name = mode_name(spec, par, n)
    box = "b70-matrix-" + name
    argv = (["docker", "run", "-d", "--name", box, "--device", "/dev/dri", *base_args, "-p", f"{a.port}:8000",
             a.image, a.model, "--parallel", par, "--max-num-seqs", str(n), "--spec", spec, "--prefix-split-last",
             *[s.replace("{mode}", name) for s in a.serve_arg]]
            + (["--draft-model", draft] if spec == "dflash" and draft else []))
    url = f"http://localhost:{a.port}"
    readies, texts = [], []
    try:
        for life in range(1, a.lives + 1):
            tag = name if a.lives == 1 else f"{name}.life{life}"
            subprocess.run(["docker", "rm", "-f", box], capture_output=True)
            started = subprocess.run(argv, capture_output=True, text=True)
            if started.returncode != 0:
                texts.append("docker run failed: " + started.stderr.strip().splitlines()[-1])
                break
            t0 = time.monotonic()
            ready = None
            while time.monotonic() - t0 < a.start_timeout:
                if inspect("container", box)["State"]["Running"] is False:
                    break
                if healthy(url):
                    ready = time.monotonic() - t0
                    break
                time.sleep(5)
            if ready is None:
                log = subprocess.run(["docker", "logs", box], capture_output=True, text=True)
                with open(os.path.join(a.out, tag + ".log"), "w", encoding="utf-8") as f:
                    f.write(log.stdout + log.stderr)
                last = [l for l in (log.stdout + log.stderr).splitlines() if l.strip()][-1:] or ["no output"]
                texts.append("did not start: " + last[0][:300])
                break
            readies.append(ready)
            check = [s.replace("{url}", url).replace("{requests}", str(n)).replace("{mode}", name)
                     .replace("{life}", str(life)) for s in a.check]
            out = subprocess.run(check, capture_output=True, text=True)
            with open(os.path.join(a.out, tag + ".check.txt"), "w", encoding="utf-8") as f:
                f.write(out.stdout + out.stderr)
            # SIGTERM, as a user's stop: the server finishes what it holds (the prefix cache's disk writes) first
            subprocess.run(["docker", "stop", "-t", str(a.stop_timeout), box], capture_output=True)
            log = subprocess.run(["docker", "logs", box], capture_output=True, text=True)
            with open(os.path.join(a.out, tag + ".log"), "w", encoding="utf-8") as f:
                f.write(log.stdout + log.stderr)
            lines = [l for l in (out.stdout + out.stderr).splitlines() if l.strip()]
            texts.append((lines[-1] if lines else "no output")
                         + ("" if out.returncode == 0 else f" (exit {out.returncode})"))
    finally:
        subprocess.run(["docker", "rm", "-f", box], capture_output=True)
    if a.lives > 1:
        texts = [f"{i + 1}: {t}" for i, t in enumerate(texts)]
    return readies, "; ".join(texts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image")
    p.add_argument("--model", help="the model directory as the container sees it")
    p.add_argument("--like", help="a running container whose mounts and settings to copy")
    p.add_argument("--draft-model", help="the DFlash drafter as the container sees it (default: --like's)")
    p.add_argument("--docker-arg", action="append", default=[], help="one more docker run argument (repeatable)")
    p.add_argument("--only", help="the modes to run, by name (default: all; --list prints them)")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--out", default="mode-matrix")
    p.add_argument("--start-timeout", type=float, default=1200)
    p.add_argument("--stop-timeout", type=int, default=300, help="seconds docker stop gives the server to finish")
    p.add_argument("--lives", type=int, default=1, help="start the server this many times a mode, the check each time")
    p.add_argument("--serve-arg", action="append", default=[],
                   help="one more b70-serve argument, {mode} replaced (repeatable)")
    p.add_argument("--list", action="store_true")
    p.add_argument("check", nargs=argparse.REMAINDER,
                   help="-- the check command; {url}, {requests}, {mode} and {life} replaced")
    a = p.parse_args()
    modes = MODES
    if a.only:
        keep = set(a.only.split(","))
        modes = [m for m in MODES if mode_name(*m) in keep]
    if a.list:
        print("\n".join(mode_name(*m) for m in modes))
        return 0
    a.check = a.check[1:] if a.check[:1] == ["--"] else a.check
    if not (a.image and a.model and a.check):
        p.error("--image, --model and a check command after -- are needed")

    base_args, draft = [], None
    if a.like:
        c = inspect("container", a.like)
        base_args, draft = like_args(c, set(inspect("image", c["Image"])["Config"].get("Env") or []))
    gid = render_gid()
    if gid and gid not in base_args:
        base_args += ["--group-add", gid]
    base_args += a.docker_arg
    draft = a.draft_model or draft
    os.makedirs(a.out, exist_ok=True)

    rows = ["| mode | ready after | check |", "| --- | --- | --- |"]
    for spec, par, n in modes:
        readies, text = run_mode(a, base_args, draft, spec, par, n)
        row = f"| {mode_name(spec, par, n)} | {' / '.join(f'{r:.0f} s' for r in readies) or '-'} | {text} |"
        print(row, flush=True)
        rows.append(row)
    with open(os.path.join(a.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
