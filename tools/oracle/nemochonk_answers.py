#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Answers another implementation sampled, against the reference's own distribution (nemochonk_ref.py `texts`).

    nemochonk_answers.py pick --calib DIR [--heldout] [--count 64] --out FILE.jsonl     the texts to read
    nemochonk_answers.py judge SCORES.jsonl [SCORES.jsonl ..]                              the verdict of each reading

The answers were drawn at temperature 1, top-p 1 and min-p 0.005: from q, the model's distribution without the ids below 0.005
of the likeliest one's probability, renormalised. If the reference computes the model that drew them, then over all rows

  surprise   the mean of -log q(id) equals the mean entropy of q; its standard error is that of the sum of the rows'
             variances, which q gives too. What is left over is KL(theirs || ours) and the difference of the entropies
  top 1      the likeliest id is drawn as often as q says
  cut        an id min-p would have cut never comes from the same model; a rounding near the cut lets a few through

z is the difference over its standard error: |z| < 3 is what the same model gives. The rows' errors are independent given the
text, whatever the text is. It says nothing of rows this set does not hold, longer contexts first of all.
"""
import argparse
import json
import math
import random
from collections import defaultdict


def pick(a) -> None:
    prompts, answers = ([json.loads(line) for line in open(f"{a.calib}/{n}.jsonl")] for n in ("prompts", "answers"))
    held = {json.loads(line)["id"] for line in open(f"{a.calib}/heldout_64.jsonl")} if a.heldout else None
    by_id = {p["id"]: p for p in prompts}
    kinds = defaultdict(list)
    for t in answers:
        if held is None or t["id"] in held:
            kinds[by_id[t["id"]]["share"]].append(t)
    rng, took = random.Random(0), []
    for v in kinds.values():
        rng.shuffle(v)
    while len(took) < a.count and any(kinds.values()):
        took += [v.pop() for v in kinds.values() if v]   # every kind in turn
    with open(a.out, "w") as f:
        for t in took[:a.count]:
            p = by_id[t["id"]]
            f.write(json.dumps({"id": t["id"], "kind": p["share"], "prompt_ids": p["prompt_ids"], "token_ids": t["token_ids"]}) + "\n")
    rows = [(len(by_id[t["id"]]["prompt_ids"]), len(t["token_ids"])) for t in took[:a.count]]
    print(f"{len(rows)} texts of {sorted(kinds)}: {sum(p for p, _ in rows)} prompt ids, {sum(n for _, n in rows)} answer ids, "
          f"the longest {max(p + n for p, n in rows)}")


def verdict(rows: list[dict]) -> str:
    kept = [r for r in rows if not r["cut"]]
    n, excess = len(kept), sum(-r["logq"] - r["entropy"] for r in kept)
    error = math.sqrt(sum(r["var"] for r in kept))
    hits, said = sum(r["id"] == r["top"] for r in kept), sum(r["top_q"] for r in kept)
    spread = math.sqrt(sum(r["top_q"] * (1 - r["top_q"]) for r in kept))
    return (f"{len(rows)} rows: entropy {sum(r['entropy'] for r in kept) / n:.4f}, surprise {excess / n:+.4f} over it, "
            f"error {error / n:.4f}, z {excess / error:+.2f}; top 1 {100 * hits / n:.2f} % of {100 * said / n:.2f} %, "
            f"z {(hits - said) / spread:+.2f}; {len(rows) - n} cut ids ({1e4 * (len(rows) - n) / len(rows):.1f} in 10,000)")


def judge(a) -> None:
    for path in a.scores:
        texts = [json.loads(line) for line in open(path)]
        print(f"{path}: {len(texts)} texts, activations {'rounded' if texts[0]['act_fp8'] else 'as they are'}")
        groups = defaultdict(list)
        for t in texts:
            groups[t["kind"]] += t["rows"]
            for i, r in enumerate(t["rows"]):
                at = t["n_prompt"] + i
                groups["position " + ("< 512" if at < 512 else "512 .. 2047" if at < 2048 else ">= 2048")].append(r)
        for name, rows in (*sorted(groups.items()), ("all", [r for t in texts for r in t["rows"]])):
            print(f"  {name}: {verdict(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--calib", required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--heldout", action="store_true", help="of the texts no quantisation saw")
    p.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("scores", nargs="+")
    a = ap.parse_args()
    pick(a) if a.mode == "pick" else judge(a)


if __name__ == "__main__":
    main()
