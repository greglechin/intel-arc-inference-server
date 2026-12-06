#!/usr/bin/env python3
"""Look for a signal in the residual stream that separates stuck runs' thinking spiral from clean runs (numpy).

    python3 tools/interp/resid_probe.py --dir /mnt/kvcache/resid-dumps [--model <checkpoint dir>] [--tail 3000]
        [--every 8] [--pcs 64] [--out DIR]

Reads what tools/interp/resid_dump.py and b70-serve --resid-dump wrote (index.json, <run>.json, <run>.resid.npy
[layers][n][hc][hidden] and <run>.final.npy [n][hidden], bfloat16 bits as uint16). A row is one dumped reasoning
position; its features at a layer are all hc hyper-connection streams side by side (hc x hidden values). Labels: a stuck
run's spiral region is its last --tail reasoning tokens (label 1), a clean run's whole reasoning is label 0, a stuck
run's earlier positions and every recovered run (a spiral that broke out: resid_dump.py --recovered) are unlabelled
(only scored).

  (a) per layer, the difference-of-means direction u = mean(stuck spiral) - mean(clean) with its midpoint threshold
  (b) per layer, leave-one-run-out accuracy: the direction and threshold fit on the other runs, scored on the held-out
      run's labelled rows; and a ridge probe the same way on the top --pcs principal components (those are fit once on
      every run's rows, labels unseen). Accuracies are per held-out run, then averaged over stuck runs and over clean
      runs; "balanced" is the mean of the two, so 0.5 is chance. A direction that only tells runs apart fails here.
  (c) at the best layer (difference of means, leave-one-run-out), every row's score along its reasoning (projection.csv)
      with the direction fit without its own run, and per run the earliest position from which the score's mean over
      the next 16 dumped rows stays above the threshold to the end: how many tokens before the end (and before the
      spiral region) it shows, to within 16 rows (16 x the dump's stride tokens)
  (d) with --model, from the final mixer's output (the row lm_head reads; lm_head's bf16 rows read from the
      checkpoint's safetensors, the logsumexp over the full vocabulary on the CPU - the card's lm_head is int8, so these
      are near its numbers, not equal): at every --every-th dumped row of each run (and its last) the log-probability
      and margin of "</think>" and of "\\n\\n" as the next token (logits.csv); summarised over the spiral, the stuck
      runs' earlier rows and the clean runs, at all rows and at rows whose token ends a sentence or a line (the
      "Writing now." boundaries; read from the checkpoint's tokenizer.json)
Writes layers.csv, projection.csv, logits.csv and summary.txt into --out (default <dir>/probe) and prints the summary.
The numbers say what they measure on these runs; they do not establish a cause.
"""
import argparse
import csv
import json
import math
import os
import struct
import sys

import numpy as np

SPARK = " .:-=+*#%@"


def bf16(u):
    """float32 of bfloat16 bit patterns (uint16)"""
    return (np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def load(dir_):
    with open(os.path.join(dir_, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    runs = []
    for r in index["runs"]:
        with open(os.path.join(dir_, r["name"] + ".json"), encoding="utf-8") as f:
            side = json.load(f)
        pos = side["from"] + side["stride"] * np.arange(side["n"])
        start = r["reasoning_start"]
        end = start + r["reasoning_tokens"]
        runs.append(dict(name=r["name"], stuck=bool(r["stuck"]), recovered=bool(r.get("recovered")), side=side,
                         pos=pos, start=start, end=end,
                         ids=np.asarray(side["ids"]),
                         resid=np.load(os.path.join(dir_, side["files"]["resid"]["file"]), mmap_mode="r"),
                         final=np.load(os.path.join(dir_, side["files"]["final"]["file"]), mmap_mode="r")))
    layers = [tuple(r["side"]["layers"]) for r in runs]
    if len(set(layers)) != 1:
        sys.exit("STOP: the runs were dumped at different layers; dump them again with one --layers")
    return index, runs, list(layers[0])


def labels(r, tail):
    """1 for a stuck run's spiral region, 0 for a clean run, -1 unlabelled (a recovered run, a stuck run's start)"""
    if r["recovered"]:
        return np.full(len(r["pos"]), -1, dtype=np.int8)
    if not r["stuck"]:
        return np.zeros(len(r["pos"]), dtype=np.int8)
    return np.where(r["end"] - r["pos"] <= tail, 1, -1).astype(np.int8)


def run_acc(score, lab):
    """the share of a run's labelled rows on their side of 0"""
    m = lab >= 0
    if not m.any():
        return None
    return float(np.mean((score[m] > 0) == (lab[m] == 1)))


def balanced(accs, runs):
    s = [a for a, r in zip(accs, runs) if a is not None and r["stuck"]]
    c = [a for a, r in zip(accs, runs) if a is not None and not r["stuck"]]
    ms, mc = (float(np.mean(s)) if s else float("nan")), (float(np.mean(c)) if c else float("nan"))
    return (ms + mc) / 2, ms, mc


def top_pcs(X, k, seed=0):
    """the top k principal axes of X's rows (randomized SVD, two power iterations), and the mean"""
    mu = X.mean(0)
    Xc = X - mu
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(Xc @ rng.standard_normal((X.shape[1], k + 10)).astype(np.float32))[0]
    for _ in range(2):
        Q = np.linalg.qr(Xc @ (Xc.T @ Q))[0]
    _, _, vt = np.linalg.svd(Q.T @ Xc, full_matrices=False)
    return mu, vt[:k].astype(np.float32)


def ridge(Z, y, lam=1.0):
    """class-balanced ridge fit of y in {0, 1} (as -1 / +1) on Z with an intercept: (w, b)"""
    t = np.where(y == 1, 1.0, -1.0)
    w8 = np.where(y == 1, 0.5 / max(1, (y == 1).sum()), 0.5 / max(1, (y == 0).sum()))
    A = np.hstack([Z, np.ones((len(Z), 1), dtype=Z.dtype)]).astype(np.float64)
    G = (A * w8[:, None]).T @ A + lam * 1e-3 * np.eye(A.shape[1])
    coef = np.linalg.solve(G, (A * w8[:, None]).T @ t)
    return coef[:-1], coef[-1]


def layer_rows(runs, i, probe_every):
    """each run's rows at layer index i as float32 [n][hc x hidden]; every probe_every-th row"""
    out = []
    for r in runs:
        a = np.asarray(r["resid"][i][::probe_every])
        out.append(bf16(a).reshape(a.shape[0], -1))
    return out


def dom_scores(X, lab, held, runs):
    """per run: the difference-of-means score of its rows with the direction fit without run `held` (None: all)"""
    S = [X[j][lab[j] == 1].sum(0) for j in range(len(runs)) if j != held and runs[j]["stuck"]]
    C = [X[j][lab[j] == 0].sum(0) for j in range(len(runs)) if j != held and not runs[j]["stuck"]]
    ns = sum(int((lab[j] == 1).sum()) for j in range(len(runs)) if j != held and runs[j]["stuck"])
    nc = sum(int((lab[j] == 0).sum()) for j in range(len(runs)) if j != held and not runs[j]["stuck"])
    ms, mc = np.sum(S, 0) / ns, np.sum(C, 0) / nc
    u = ms - mc
    return u, (ms + mc) / 2


def earliest(score, pos, w=16):
    """the first position from which the mean score of the next w rows (fewer at the end) stays above 0 to the end,
    at least w rows before the end (None: none)"""
    c = np.r_[0.0, np.cumsum(score)]
    k = np.arange(len(score))
    e = np.minimum(k + w, len(score))
    bad = np.nonzero((c[e] - c[k]) / (e - k) <= 0)[0]
    j = int(bad[-1]) + 1 if len(bad) else 0
    return int(pos[j]) if j <= len(score) - w else None


def spark(score, lo, hi, width=48):
    bins = np.array_split(score, min(width, len(score)))
    return "".join(SPARK[int(np.clip((b.mean() - lo) / (hi - lo + 1e-12), 0, 0.999) * len(SPARK))] for b in bins)


def lm_head(model):
    """(memmap-free reader of lm_head's bf16 rows, rows, hidden) from the checkpoint's safetensors"""
    with open(os.path.join(model, "model.safetensors.index.json"), encoding="utf-8") as f:
        shard = os.path.join(model, json.load(f)["weight_map"]["lm_head.weight"])
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        t = json.loads(f.read(n))["lm_head.weight"]
    if t["dtype"] != "BF16":
        sys.exit(f"STOP: lm_head.weight is {t['dtype']}, this reads BF16")
    rows, hidden = t["shape"]
    off = 8 + n + t["data_offsets"][0]

    def read(a, b):
        with open(shard, "rb") as f:
            f.seek(off + a * hidden * 2)
            return bf16(np.frombuffer(f.read((b - a) * hidden * 2), dtype="<u2")).reshape(b - a, hidden)
    return read, rows, hidden


def vocab(model):
    """(ids the tokenizer defines, id -> piece) from tokenizer.json, or (None, {}) without one"""
    path = os.path.join(model, "tokenizer.json")
    if not os.path.exists(path):
        return None, {}
    with open(path, encoding="utf-8") as f:
        t = json.load(f)
    pieces = {i: p for p, i in t["model"]["vocab"].items()}
    for a in t.get("added_tokens", []):
        pieces[a["id"]] = a["content"]
    return max(pieces) + 1, pieces


def logits_stats(X, read, rows, used, want, chunk=8192):
    """per row of X: logsumexp over ids < used, the logit of each id in `want`, the top id and the top two logits"""
    P = len(X)
    m = np.full(P, -np.inf)
    s = np.zeros(P)
    top = np.full((P, 2), -np.inf)
    arg = np.zeros(P, dtype=np.int64)
    got = {w: np.zeros(P) for w in want}
    for a in range(0, used, chunk):
        b = min(used, a + chunk)
        L = (X @ read(a, b).T).astype(np.float64)
        cm = L.max(1)
        nm = np.maximum(m, cm)
        s = s * np.exp(m - nm) + np.exp(L - nm[:, None]).sum(1)
        m = nm
        for w in want:
            if a <= w < b:
                got[w] = L[:, w - a]
        k = np.argpartition(L, -2, axis=1)[:, -2:]
        v = np.take_along_axis(L, k, 1)
        both = np.hstack([top, v])
        ids = np.hstack([np.stack([arg, arg], 1), k + a])
        o = np.argsort(-both, 1)[:, :2]
        top = np.take_along_axis(both, o, 1)
        arg = np.take_along_axis(ids, o[:, :1], 1)[:, 0]
    return m + np.log(s), got, arg, top


def tensor(model, name):
    """a whole BF16 or F32 tensor from the checkpoint's safetensors, as float32"""
    with open(os.path.join(model, "model.safetensors.index.json"), encoding="utf-8") as f:
        shard = os.path.join(model, json.load(f)["weight_map"][name])
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        t = json.loads(f.read(n))[name]
        f.seek(8 + n + t["data_offsets"][0])
        raw = f.read(t["data_offsets"][1] - t["data_offsets"][0])
    if t["dtype"] == "BF16":
        return bf16(np.frombuffer(raw, dtype="<u2"))
    if t["dtype"] == "F32":
        return np.frombuffer(raw, dtype="<f4").copy()
    sys.exit(f"STOP: {name} is {t['dtype']}, this reads BF16 or F32")


def final_norm_name(model):
    """the final mixer's norm weight's name (not the MTP head's), or a plain final norm's, or None"""
    with open(os.path.join(model, "model.safetensors.index.json"), encoding="utf-8") as f:
        names = json.load(f)["weight_map"]
    for want in ("hyper_connection_mixer.hc_norm.weight", ".norm.weight"):
        hits = [n for n in names if n.endswith(want) and ".layers." not in n and not n.startswith("mtp.")]
        if hits:
            return min(hits, key=len)
    return None


def readable(piece):
    """a byte-level BPE piece as the text it stands for, escaped (\\n for a newline)"""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs + [256 + k for k in range(256 - len(bs))]
    back = dict(zip(map(chr, cs), bs + [b for b in range(256) if b not in bs]))
    if not all(c in back for c in piece):
        return repr(piece)[1:-1]
    return repr(bytes(back[c] for c in piece).decode("utf-8", "replace"))[1:-1]


def matched_window(runs, bins, nbins):
    """the widest range of bins up to the clean runs' longest reasoning in which every bin has rows from at least 2
    stuck and 2 clean runs: (first bin, end bin) or None"""
    ok = []
    for b in range(nbins):
        ns = sum(1 for r, k in zip(runs, bins) if r["stuck"] and (k == b).any())
        nc = sum(1 for r, k in zip(runs, bins) if not r["stuck"] and not r["recovered"] and (k == b).any())
        ok.append(ns >= 2 and nc >= 2)
    best, at = None, 0
    while at < nbins:
        if not ok[at]:
            at += 1
            continue
        e = at
        while e < nbins and ok[e]:
            e += 1
        if best is None or e - at > best[1] - best[0]:
            best = (at, e)
        at = e
    return best


def matched_acc(X, runs, bins, win):
    """leave-one-run-out balanced accuracy of the position-matched direction on the rows in bins win[0]..win[1]-1"""
    lo, hi = win
    nb = hi - lo
    fit = [h for h, r in enumerate(runs) if not r["recovered"]]
    sums = {h: np.zeros((nb, X[h].shape[1])) for h in fit}
    cnts = {h: np.zeros(nb) for h in fit}
    for h in fit:
        for b in range(nb):
            m = bins[h] == lo + b
            sums[h][b] = X[h][m].sum(0)
            cnts[h][b] = m.sum()
    accs = []
    for h, r in enumerate(runs):
        if r["recovered"]:
            accs.append(None)
            continue
        S = sum(sums[j] for j in fit if j != h and runs[j]["stuck"])
        nS = sum(cnts[j] for j in fit if j != h and runs[j]["stuck"])
        C = sum(sums[j] for j in fit if j != h and not runs[j]["stuck"])
        nC = sum(cnts[j] for j in fit if j != h and not runs[j]["stuck"])
        both = (nS > 0) & (nC > 0)
        ms, mc = S[both] / nS[both, None], C[both] / nC[both, None]
        u = (ms - mc).mean(0)
        mids = np.zeros((nb, X[h].shape[1]))
        mids[both] = (ms + mc) / 2
        m = (bins[h] >= lo) & (bins[h] < hi)
        m[m] = both[bins[h][m] - lo]
        if not m.any():
            accs.append(None)
            continue
        sc = ((X[h][m] - mids[bins[h][m] - lo]) @ u)
        accs.append(float(np.mean((sc > 0) == bool(r["stuck"]))))
    return balanced(accs, runs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="resid_dump.py's --out (index.json and the runs' files)")
    p.add_argument("--model", help="the checkpoint directory, for (d): lm_head.weight and tokenizer.json")
    p.add_argument("--tail", type=int, default=3000, help="a stuck run's spiral region: its last N reasoning tokens")
    p.add_argument("--every", type=int, default=8, help="(d): every k-th dumped row")
    p.add_argument("--pcs", type=int, default=64, help="(b): the ridge probe's principal components")
    p.add_argument("--probe-every", type=int, default=1, help="(a)-(c), (e): every k-th dumped row (memory)")
    p.add_argument("--bin", type=int, default=1000, help="(e): reasoning-offset bin width in tokens")
    p.add_argument("--out", help="default <dir>/probe")
    a = p.parse_args()
    out = a.out or os.path.join(a.dir, "probe")
    os.makedirs(out, exist_ok=True)
    index, runs, layers = load(a.dir)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    nst, nrc = sum(r["stuck"] for r in runs), sum(r["recovered"] for r in runs)
    ncl = len(runs) - nst - nrc
    say(f"{len(runs)} runs ({nst} stuck, {nrc} recovered, {ncl} clean), layers {layers}, "
        f"stride {runs[0]['side']['stride']}, "
        f"spiral region: a stuck run's last {a.tail} reasoning tokens")
    if nst < 2 or ncl < 2:
        sys.exit("STOP: leave-one-run-out needs at least 2 stuck and 2 clean runs")
    for r in runs:
        r["pos_p"] = r["pos"][::a.probe_every]
    lab = [labels(dict(r, pos=r["pos_p"]), a.tail) for r in runs]
    bins = [((r["pos_p"] - r["start"]) // a.bin).astype(np.int64) for r in runs]
    nbins = int(max(k.max() for k in bins)) + 1
    clean_end = max(r["end"] - r["start"] for r in runs if not r["stuck"] and not r["recovered"])
    win = matched_window(runs, bins, min(nbins, -(-clean_end // a.bin)))
    matched = []

    # (a), (b): per layer
    say("\nlayer  dom loro: balanced  stuck  clean | ridge on pcs loro: balanced  stuck  clean")
    table = []
    for i, l in enumerate(layers):
        X = layer_rows(runs, i, a.probe_every)
        dom = []
        for h in range(len(runs)):
            u, mid = dom_scores(X, lab, h, runs)
            dom.append(run_acc((X[h] - mid) @ u, lab[h]))
        mu, V = top_pcs(np.vstack([x[lb >= 0] for x, lb in zip(X, lab)]), a.pcs)
        Z = [(x - mu) @ V.T for x in X]
        sd = np.vstack(Z).std(0) + 1e-12   # each component at unit spread, so one ridge weight fits all
        Z = [z / sd for z in Z]
        rid = []
        for h in range(len(runs)):
            Zt = np.vstack([Z[j][lab[j] >= 0] for j in range(len(runs)) if j != h])
            yt = np.concatenate([lab[j][lab[j] >= 0] for j in range(len(runs)) if j != h])
            w, b = ridge(Zt, yt)
            rid.append(run_acc(Z[h] @ w + b, lab[h]))
        d, r_ = balanced(dom, runs), balanced(rid, runs)
        if win:
            matched.append((l, *matched_acc(X, runs, bins, win)))
        table.append((l, *d, *r_))
        say(f"{l:5d}  {d[0]:17.3f} {d[1]:6.3f} {d[2]:6.3f} | {r_[0]:26.3f} {r_[1]:6.3f} {r_[2]:6.3f}")
        del X, Z
    with open(os.path.join(out, "layers.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "dom_balanced", "dom_stuck", "dom_clean", "ridge_balanced", "ridge_stuck", "ridge_clean"])
        w.writerows(table)
    best = max(range(len(layers)), key=lambda i: (table[i][1], table[i][4]))
    say(f"\nbest layer by difference of means (leave-one-run-out): {layers[best]} (balanced {table[best][1]:.3f})")

    # (c): the best layer's scores along each run's reasoning, each run scored by the direction fit without it
    X = layer_rows(runs, best, a.probe_every)
    scores = []
    for h in range(len(runs)):
        u, mid = dom_scores(X, lab, h, runs)
        sc = (X[h] - mid) @ u
        # in units of the other runs' spread along u, so runs compare
        ref = np.concatenate([(X[j][lab[j] >= 0] - mid) @ u for j in range(len(runs)) if j != h])
        scores.append(sc / (ref.std() + 1e-12))
    allsc = np.concatenate(scores)
    lo, hi = np.percentile(allsc, 2), np.percentile(allsc, 98)
    with open(os.path.join(out, "projection.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "stuck", "layer", "position", "reasoning_offset", "tokens_to_end", "label", "score"])
        for r, sc, lb in zip(runs, scores, lab):
            for pp, s_, l_ in zip(r["pos_p"], sc, lb):
                w.writerow([r["name"], int(r["stuck"]), layers[best], int(pp), int(pp - r["start"]),
                            int(r["end"] - 1 - pp), int(l_), f"{s_:.4f}"])
    say(f"\nscores at layer {layers[best]} along each run's reasoning (start -> end; ' ' low .. '@' high; > 0 is the "
        "stuck side); 'from': the earliest position from which the mean of the next 16 rows stays above 0, in tokens "
        "before the end (and before the spiral region)")
    early_s, early_r, early_c = [], [], []
    for r, sc in zip(runs, scores):
        e = earliest(sc, r["pos_p"])
        if e is None:
            where = "from: none"
        else:
            before = r["end"] - e
            where = f"from: {before} before the end" + (f", {before - a.tail} before the region" if r["stuck"] else "")
            (early_s if r["stuck"] else early_r if r["recovered"] else early_c).append(before)
        tag = "STUCK" if r["stuck"] else "RECOV" if r["recovered"] else "clean"
        say(f"  {tag} {r['name'][-28:]:28s} {r['end'] - r['start']:6d} ids "
            f"|{spark(sc, lo, hi)}| {where}")
    say(f"stuck runs with a sustained crossing: {len(early_s)} of {nst}"
        + (f", median {int(np.median(early_s))} tokens before the end" if early_s else "")
        + f"; recovered runs with one: {len(early_r)} of {nrc}; clean runs with one (false alarms): {len(early_c)} "
        f"of {ncl}")
    u_all = dom_scores(X, lab, None, runs)[0]
    del X

    # (e): is the best layer's direction only how far into the reasoning a row is?
    say(f"\nposition check at layer {layers[best]}: (c)'s held-out scores by reasoning offset; per cell the mean "
        "score, the share above 0, rows / runs")
    say("offset         |      stuck                   |      recovered               |      clean")
    groups = (("stuck", lambda r: r["stuck"]), ("recovered", lambda r: r["recovered"]),
              ("clean", lambda r: not r["stuck"] and not r["recovered"]))
    ptab = []
    for b in range(nbins):
        cells, row = [], [b * a.bin, (b + 1) * a.bin]
        for _, g in groups:
            sel = [(sc[k == b]) for r, sc, k in zip(runs, scores, bins) if g(r) and (k == b).any()]
            if sel:
                x = np.concatenate(sel)
                cells.append(f"{x.mean():6.2f} {np.mean(x > 0):5.2f} {len(x):6d} / {len(sel):2d}   ")
                row += [f"{x.mean():.4f}", f"{np.mean(x > 0):.4f}", len(x), len(sel)]
            else:
                cells.append(f"{'-':>6s} {'-':>5s} {'-':>6s} / {'-':>2s}   ")
                row += ["", "", 0, 0]
        ptab.append(row)
        say(f"{b * a.bin:6d}-{(b + 1) * a.bin:<7d} | " + " | ".join(cells))
    with open(os.path.join(out, "position.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["offset_from", "offset_to"] + [f"{g}_{c}" for g, _ in groups
                                                    for c in ("mean", "share_above_0", "rows", "runs")])
        w.writerows(ptab)

    def pearson(g, keep):
        off = np.concatenate([r["pos_p"][keep(r)] - r["start"] for r in runs if g(r)])
        sc = np.concatenate([s_[keep(r)] for r, s_ in zip(runs, scores) if g(r)])
        return (float(np.corrcoef(off, sc)[0, 1]) if len(off) > 2 else float("nan")), len(off)
    pc = pearson(groups[2][1], lambda r: np.ones(len(r["pos_p"]), dtype=bool))
    ps = pearson(groups[0][1], lambda r: r["pos_p"] - r["start"] < a.tail)
    say(f"Pearson r of score with reasoning offset: within the clean runs {pc[0]:.3f} ({pc[1]} rows); within the stuck "
        f"runs' first {a.tail} reasoning tokens {ps[0]:.3f} ({ps[1]} rows)")
    if win:
        say(f"\nposition-matched re-fit in offsets {win[0] * a.bin}-{win[1] * a.bin} (every {a.bin}-token bin there "
            "has rows from at least 2 stuck and 2 clean runs): all of a stuck run's rows there against the clean "
            "runs', each bin weighted alike and scored against its own midpoint; leave-one-run-out")
        say("layer  matched: balanced  stuck  clean")
        for l, bb, ms_, mc_ in matched:
            say(f"{l:5d}  {bb:17.3f} {ms_:6.3f} {mc_:6.3f}")
    else:
        say("\nposition-matched re-fit: no offset bin has rows from 2 stuck and 2 clean runs; not run")
    with open(os.path.join(out, "matched.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "offset_from", "offset_to", "matched_balanced", "matched_stuck", "matched_clean"])
        w.writerows((l, win[0] * a.bin, win[1] * a.bin, *v) for l, *v in matched)

    # (d): the next token from the final mixer's output
    if a.model:
        read, rows, hidden = lm_head(a.model)
        used, pieces = vocab(a.model)
        used = min(used or rows, rows)
        sp = index["special"]
        te, para = sp["think_end"][0], sp["para"][0]
        if len(sp["think_end"]) != 1:
            sys.exit(f"STOP: \"</think>\" is {sp['think_end']}, not one id")
        say(f"\nnext-token check from the final mixer's output, lm_head bf16 from {a.model} ({used} ids): "
            f"</think> = {te}, \"\\n\\n\" = {para}, every {a.every}th dumped row")
        rowsets = []
        for r in runs:
            k = np.unique(np.r_[np.arange(0, len(r["pos"]), a.every), len(r["pos"]) - 1])
            rowsets.append(k)
        X = np.vstack([bf16(np.asarray(r["final"][k])) for r, k in zip(runs, rowsets)])
        lse, got, arg, top = logits_stats(X, read, rows, used, [te, para])
        cls, recs, at = [], [], 0
        with open(os.path.join(out, "logits.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "stuck", "position", "reasoning_offset", "tokens_to_end", "in_spiral", "boundary",
                        "logp_think_end", "margin_think_end", "logp_para", "margin_para", "top_id"])
            for r, k in zip(runs, rowsets):
                for j in k:
                    q = at
                    at += 1
                    pp = int(r["pos"][j])
                    piece = pieces.get(int(r["ids"][j]), "")
                    boundary = piece.rstrip("Ġ ").endswith((".", "!", "?")) or "Ċ" in piece
                    spiral = r["stuck"] and r["end"] - pp <= a.tail
                    out_ = {}
                    for name, wid in (("te", te), ("para", para)):
                        lp = got[wid][q] - lse[q]
                        other = top[q, 1] if arg[q] == wid else top[q, 0]
                        out_[name] = (lp, got[wid][q] - other)
                    w.writerow([r["name"], int(r["stuck"]), pp, pp - r["start"], r["end"] - 1 - pp, int(spiral),
                                int(boundary), f"{out_['te'][0]:.4f}", f"{out_['te'][1]:.4f}",
                                f"{out_['para'][0]:.4f}", f"{out_['para'][1]:.4f}", int(arg[q])])
                    group = ("stuck spiral" if spiral else "stuck before" if r["stuck"] else
                             "recovered" if r["recovered"] else "clean")
                    recs.append((group, boundary, out_["te"][0], out_["para"][0], arg[q] == te, j == k[-1],
                                 group != "clean"))
        say("group          rows  log p(</think>) median  p90   share argmax | at boundaries: rows  median  p90 | "
            "log p(\\n\\n) median")
        for g in ("stuck spiral", "stuck before", "recovered", "clean"):
            x = [t for t in recs if t[0] == g]
            if not x:
                continue
            lp = np.array([t[2] for t in x])
            bd = np.array([t[2] for t in x if t[1]])
            pa = np.array([t[3] for t in x])
            say(f"{g:13s} {len(x):5d} {np.median(lp):23.2f} {np.percentile(lp, 90):5.2f} "
                f"{np.mean([t[4] for t in x]):12.3f} | {len(bd):19d} "
                + (f"{np.median(bd):7.2f} {np.percentile(bd, 90):5.2f}" if len(bd) else "      -     -")
                + f" | {np.median(pa):19.2f}")
        last = [t for t in recs if t[5] and not t[6]]
        if last:
            say(f"clean runs' last reasoning row (what follows it closed their thinking): log p(</think>) median "
                f"{np.median([t[2] for t in last]):.2f}, log p(\\n\\n) median {np.median([t[3] for t in last]):.2f}, "
                f"argmax </think> in {sum(t[4] for t in last)} of {len(last)}")

        # (f): the logit lens of the best layer's direction
        hc, hidden_ = runs[0]["side"]["hc"], runs[0]["side"]["hidden"]
        v = u_all.reshape(hc, hidden_).astype(np.float64)
        nname = final_norm_name(a.model)
        how = "no final norm weight found: unscaled"
        if nname:
            g = 1.0 + tensor(a.model, nname).astype(np.float64)
            how = f"{nname} has {g.size} values: unscaled"
            if g.size in (hc * hidden_, hidden_):
                v = v * g.reshape(-1, hidden_)
                how = f"scaled by 1 + {nname}"
        v = v.mean(0).astype(np.float32)
        z = np.concatenate([read(b0, min(used, b0 + 8192)) @ v for b0 in range(0, used, 8192)])
        say(f"\nlogit lens of layer {layers[best]}'s direction (fit on every run; + is the stuck side), {how}, "
            "averaged over the hc streams, through lm_head bf16. An approximation: the final mixer gates and "
            "normalises each position's streams, which this fixed scale and average does not do.")
        order = np.argsort(z)
        lens = []
        for side, ids in (("raises (lowers for -u)", order[::-1][:25]), ("lowers (raises for -u)", order[:25])):
            say(f"u {side}: " + " ".join(f"'{readable(pieces.get(int(t), f'<{int(t)}>'))}'" for t in ids))
            lens += [(side.split()[0], k + 1, int(t), readable(pieces.get(int(t), "")), f"{z[t]:.4f}")
                     for k, t in enumerate(ids)]
        with open(os.path.join(out, "lens.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["side", "rank", "id", "piece", "logit"])
            w.writerows(lens)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwritten: {out}/layers.csv, projection.csv{', logits.csv' if a.model else ''}, position.csv, matched.csv"
          f"{', lens.csv' if a.model else ''}, summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
