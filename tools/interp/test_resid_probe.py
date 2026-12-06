"""Tests for resid_probe.py on synthetic dumps: a direction planted at one layer in the stuck runs' spiral region is the
best layer and separates held-out runs, the other layers sit near chance, and the next-token check reads the planted
"</think>" logit from a synthetic lm_head. The position check keeps a direction planted along whole stuck runs at the
position-matched re-fit and drops one that is only the reasoning offset to chance there; the logit lens finds the token
whose lm_head row the planted direction is. Needs numpy (exit 77 without it).

    python3 tools/interp/test_resid_probe.py
"""
import csv
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    print("numpy is not installed: skipped")
    sys.exit(77)

HERE = os.path.dirname(os.path.abspath(__file__))
HC, HIDDEN, VOCAB, THINK_END, PARA = 2, 16, 32, 5, 7
NORM = "model.language_model.hyper_connection_mixer.hc_norm.weight"


def bits(x):
    """bfloat16 bit patterns of float32 values (truncated)"""
    return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def npy(path, a):
    np.save(path, a)


def write_run(d, name, stuck, n_reasoning, rng, direction, plant_layer, tail, w_te, plant="spiral"):
    """plant: "spiral" (a stuck run's last `tail` tokens), "stuck" (a stuck run's every row) or "offset" (every run,
    growing with the reasoning offset and nothing else)"""
    start, stride = 100, 2
    end = start + n_reasoning
    frm = start + (end - 1 - start) % stride
    pos = np.arange(frm, end, stride)
    n = len(pos)
    layers = [0, 1, 2]
    resid = rng.standard_normal((len(layers), n, HC * HIDDEN)).astype(np.float32)
    spiral = stuck & (end - pos <= tail)
    if plant == "spiral":
        resid[plant_layer, spiral] += 6.0 * direction
    elif plant == "stuck" and stuck:
        resid[plant_layer] += 6.0 * direction
    elif plant == "offset":
        resid[plant_layer] += (6.0 * (pos - start) / tail)[:, None] * direction
    final = rng.standard_normal((n, HIDDEN)).astype(np.float32) * 0.1
    if not stuck:
        final[-1] += 4.0 * w_te   # the clean runs' last row: </think> next
    npy(os.path.join(d, name + ".resid.npy"), bits(resid).reshape(len(layers), n, HC, HIDDEN))
    npy(os.path.join(d, name + ".final.npy"), bits(final))
    ids = [THINK_END + 3 if i % 5 == 0 else 9 for i in range(n)]
    side = {"model": "synthetic", "layers": layers, "model_layers": 2, "from": int(frm), "stride": stride, "n": n,
            "prompt_tokens": end, "hc": HC, "hidden": HIDDEN, "ids": ids, "labels": {"stuck": stuck},
            "files": {"resid": {"file": name + ".resid.npy"}, "final": {"file": name + ".final.npy"}}}
    with open(os.path.join(d, name + ".json"), "w") as f:
        json.dump(side, f)
    return {"name": name, "stuck": stuck, "reasoning_start": start, "reasoning_tokens": n_reasoning}


def write_model(d, w, norm=None):
    """lm_head rows `w`; with `norm`, the final mixer's hc_norm weight (F32; the probe applies 1 + w)"""
    os.makedirs(d)
    data = bits(w).tobytes()
    header = {"lm_head.weight": {"dtype": "BF16", "shape": [VOCAB, HIDDEN], "data_offsets": [0, len(data)]}}
    names = {"lm_head.weight": "model-00001.safetensors"}
    if norm is not None:
        nd = np.asarray(norm, dtype="<f4").tobytes()
        header[NORM] = {"dtype": "F32", "shape": [len(norm)], "data_offsets": [len(data), len(data) + len(nd)]}
        names[NORM] = "model-00001.safetensors"
        data += nd
    header = json.dumps(header).encode()
    with open(os.path.join(d, "model-00001.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header + data)
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": names}, f)
    vocab = {f"t{i}": i for i in range(VOCAB) if i != THINK_END}
    vocab["Ġnow."] = THINK_END + 3
    del vocab[f"t{THINK_END + 3}"]
    with open(os.path.join(d, "tokenizer.json"), "w") as f:
        json.dump({"model": {"vocab": vocab}, "added_tokens": [{"id": THINK_END, "content": "</think>"}]}, f)


def run_probe(d, rng, direction, w, plant, norm=None):
    """3 stuck runs (1200 reasoning tokens), 4 clean (500-650) and a recovered one (600); the probe's stdout, its
    layers.csv and matched.csv rows by layer"""
    runs = [write_run(d, f"stuck{i}", True, 1200, rng, direction, 1, 400, w[THINK_END], plant) for i in range(3)]
    runs += [write_run(d, f"clean{i}", False, 500 + 50 * i, rng, direction, 1, 400, w[THINK_END], plant)
             for i in range(4)]
    runs.append(dict(write_run(d, "recov0", False, 600, rng, direction, 1, 400, w[THINK_END], plant), recovered=True))
    with open(os.path.join(d, "index.json"), "w") as f:
        json.dump({"runs": runs, "special": {"think_end": [THINK_END], "para": [PARA], "newline": [8]}}, f)
    write_model(os.path.join(d, "model"), w, norm)
    out = subprocess.run([sys.executable, os.path.join(HERE, "resid_probe.py"), "--dir", d, "--model",
                          os.path.join(d, "model"), "--tail", "400", "--every", "4", "--pcs", "8", "--bin", "100"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    tabs = []
    for name in ("layers.csv", "matched.csv"):
        with open(os.path.join(d, "probe", name)) as f:
            tabs.append({int(r["layer"]): r for r in csv.DictReader(f)})
    return out.stdout, tabs[0], tabs[1]


class Probe(unittest.TestCase):
    def test_position_matched_keeps_a_stuck_direction(self):
        rng = np.random.default_rng(5)
        w = rng.standard_normal((VOCAB, HIDDEN)).astype(np.float32)
        w[11] *= 2.0
        # the direction is token 11's lm_head row in every stream: averaged over the streams it is that row
        direction = np.tile(w[11], HC)
        direction /= np.linalg.norm(direction)
        with tempfile.TemporaryDirectory() as d:
            stdout, layers, matched = run_probe(d, rng, direction, w, "stuck", norm=np.zeros(HC * HIDDEN))
            # every bin below 600 has rows from >= 2 clean runs (the clean runs are 500-650 long), 600-700 from one
            self.assertIn("position-matched re-fit in offsets 0-600", stdout)
            self.assertGreater(float(matched[1]["matched_balanced"]), 0.9)
            self.assertLess(abs(float(matched[0]["matched_balanced"]) - 0.5), 0.15)
            self.assertIn(f"scaled by 1 + {NORM}", stdout)
            with open(os.path.join(d, "probe", "lens.csv")) as f:
                lens = list(csv.DictReader(f))
            self.assertEqual([(r["rank"], r["id"]) for r in lens if r["side"] == "raises"][0], ("1", "11"))
            self.assertIn("u raises (lowers for -u): 't11'", stdout)
            with open(os.path.join(d, "probe", "position.csv")) as f:
                pos = list(csv.DictReader(f))
            self.assertEqual(len(pos), 12)   # 1200 tokens in 100-token bins
            self.assertEqual(pos[0]["clean_runs"], "4")
            self.assertEqual(pos[6]["clean_runs"], "1")
            self.assertEqual(pos[11]["clean_runs"], "0")
            self.assertGreater(float(pos[0]["stuck_share_above_0"]), 0.9)

    def test_position_only_direction_drops_to_chance(self):
        rng = np.random.default_rng(7)
        direction = rng.standard_normal(HC * HIDDEN).astype(np.float32)
        direction /= np.linalg.norm(direction)
        w = rng.standard_normal((VOCAB, HIDDEN)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            stdout, layers, matched = run_probe(d, rng, direction, w, "offset")
            # the spiral region is late and the clean runs short: offset alone separates them unmatched...
            self.assertGreater(float(layers[1]["dom_balanced"]), 0.9)
            # ...and not at matched offsets
            self.assertLess(abs(float(matched[1]["matched_balanced"]) - 0.5), 0.15)
            r = float(re.search(r"within the clean runs (-?[\d.]+)", stdout).group(1))
            self.assertGreater(r, 0.5)

    def test_planted(self):
        rng = np.random.default_rng(3)
        direction = rng.standard_normal(HC * HIDDEN).astype(np.float32)
        direction /= np.linalg.norm(direction)
        w = rng.standard_normal((VOCAB, HIDDEN)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            runs = [write_run(d, f"stuck{i}", True, 1200, rng, direction, 1, 400, w[THINK_END]) for i in range(3)]
            runs += [write_run(d, f"clean{i}", False, 500 + 50 * i, rng, direction, 1, 400, w[THINK_END])
                     for i in range(4)]
            # a recovered run (a spiral that broke out): scored, never a label, so the accuracies stay as they are
            runs.append(dict(write_run(d, "recov0", False, 600, rng, direction, 1, 400, w[THINK_END]), recovered=True))
            with open(os.path.join(d, "index.json"), "w") as f:
                json.dump({"runs": runs, "special": {"think_end": [THINK_END], "para": [PARA], "newline": [8]}}, f)
            write_model(os.path.join(d, "model"), w)
            out = subprocess.run([sys.executable, os.path.join(HERE, "resid_probe.py"), "--dir", d, "--model",
                                  os.path.join(d, "model"), "--tail", "400", "--every", "4", "--pcs", "8"],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            with open(os.path.join(d, "probe", "layers.csv")) as f:
                rows = {int(r["layer"]): r for r in csv.DictReader(f)}
            self.assertGreater(float(rows[1]["dom_balanced"]), 0.95)
            self.assertGreater(float(rows[1]["ridge_balanced"]), 0.9)
            self.assertLess(abs(float(rows[0]["dom_balanced"]) - 0.5), 0.15)
            self.assertIn("best layer by difference of means (leave-one-run-out): 1", out.stdout)
            # every stuck run crosses before its end, no clean run does
            self.assertIn("stuck runs with a sustained crossing: 3 of 3", out.stdout)
            self.assertIn("recovered runs with one: 0 of 1; clean runs with one (false alarms): 0 of 4", out.stdout)
            self.assertIn("8 runs (3 stuck, 1 recovered, 4 clean)", out.stdout)
            # the planted region starts 400 tokens before the end: found within the 16-row window (16 x stride 2)
            early = [int(x) for x in re.findall(r"(-?\d+) before the region", out.stdout)]
            self.assertEqual(len(early), 3)
            self.assertTrue(all(0 <= e <= 32 for e in early), early)
            self.assertIn("argmax </think> in 4 of 4", out.stdout)
            with open(os.path.join(d, "probe", "logits.csv")) as f:
                lg = list(csv.DictReader(f))
            # the full-vocabulary logsumexp: probabilities of every id sum to 1 (</think> + the rest), so log p <= 0
            self.assertTrue(all(float(r["logp_think_end"]) <= 1e-6 for r in lg))
            last = [r for r in lg if r["run"] == "clean0"][-1]
            x = (np.load(os.path.join(d, "clean0.final.npy"))[-1].astype(np.uint32) << 16).view(np.float32)
            wb = (bits(w).astype(np.uint32) << 16).view(np.float32)
            z = wb @ x
            want = z[THINK_END] - (z.max() + np.log(np.exp(z - z.max()).sum()))
            self.assertAlmostEqual(float(last["logp_think_end"]), float(want), places=3)
            self.assertTrue(any(r["boundary"] == "1" for r in lg))
            self.assertIn("no final norm weight found: unscaled", out.stdout)
            for name in ("position.csv", "matched.csv", "lens.csv"):
                self.assertTrue(os.path.exists(os.path.join(d, "probe", name)), name)


if __name__ == "__main__":
    unittest.main()
