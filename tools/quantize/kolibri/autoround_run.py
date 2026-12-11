#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Stages `rtn` and `tune` of tools/quantize_kolibri1.sh: AutoRound with settings.

    autoround_run.py --shim <dir> --calib <calib_final.safetensors> --out <dir> --iters 0|200
                     --attn int4|bf16 [--nsamples N] [--print-only]

The model is loaded by AutoRound from the shim (the bf16 snapshot + third_party/kolibri1 through
`auto_map`, trust_remote_code), so AutoRound sees one nn.Linear per routed expert projection
(`mlp.experts.{e}.{gate,up,down}_proj`, no fused 3-D expert tensors for its MoE unfusing to rewrite)
and never sees the router as a linear at all (`mlp.gate` is a plain parameter holder).

Settings: scheme W4A16, group 64, symmetric (`sym=True`, AutoRound's default; the engine's
`w = (q - 8) * scale`, qzeros 0x77777777), format `auto_round:auto_gptq` (what
loader::QuantConfig::parse accepts), model dtype bf16 (every tensor left unquantised is written bf16).
Kept in bf16: all of `self_attn` when --attn bf16, the router and
`expert_bias` (not nn.Linear), the norms, `embed_tokens`, `lm_head` (no quant_lm_head), and
Bienenelfe 1.1's dense MLPs (mlp_only_layers, named one linear at a time: AutoRound matches
ignore_layers as substrings, so `model.layers.1.mlp` would also take layer 10's experts).
`--iters 0` is plain RTN (disable_opt_rtn: no data-driven scale search - the baseline); `--iters 200`
is AutoRound's sign-SGD tuning on the calibration rows (nsamples x seqlen), low_gpu_mem_usage.

Low CPU memory and resume: AR_DISK_STREAM_MODEL=1 (set here) makes AutoRound build a meta skeleton and read each
decoder layer from the checkpoint when its turn comes, so host RAM holds one layer, not the 155 GB model (a 200 GiB
machine cannot hold it beside the calibration activations). With AR_RESUME_DIR set (the script sets it per arm),
every finished layer is written to the export and its chained activations to AR_RESUME_DIR; a new process with
the same settings continues after the last finished layer. Bienenelfe 1.1's cross-layer store (the K/V and key
pools later sparse layers read) is written beside them as each layer is recorded done (KOLIBRI1_1_STORE_DIR,
modeling_kolibri1_1.store_dump), so a resume past layer 4 finds layer 4's K/V.
The calibration rows go in pre-tokenised (one [1, seqlen] tensor each), so AutoRound neither
re-tokenises nor re-packs them.

Bienenelfe 1.1: AutoRound runs one decoder layer at a time over all rows, so a sparse layer that
reads another layer's K/V (kv_source_layers) and the index layers' key pools find them in the
port's store, keyed by the rows' token ids (modeling_kolibri1_1.py: the model passes the ids to every
sparse layer, AutoRound keeps that per-row argument with each row). Its sparse layers have no
weights of their own beyond attention: there is no indexer projection to keep. After the export,
config.json gets back every key of the source config AutoRound's save dropped or changed (the
sparse attention's index_*, kv_source_layers, mlp_only_*), and the port's files with an auto_map.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def autoround_commit() -> dict:
    import auto_round
    info = {"version": getattr(auto_round, "__version__", "?"), "path": os.path.dirname(auto_round.__file__)}
    src = os.environ.get("KOLIBRI_AR_SRC_DIR")
    if src and os.path.isdir(os.path.join(src, ".git")):
        try:
            info["commit"] = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True,
                                            text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    if "commit" not in info and os.environ.get("KOLIBRI_AR_COMMIT"):
        info["commit"] = os.environ["KOLIBRI_AR_COMMIT"] + " (as installed by tools/quantize_kolibri1.sh)"
    return info


def settings(a, nsamples: int, dense_layers=()) -> dict:
    # The shared experts are quantised as the routed ones: our export.
    ignore = ["self_attn"] if a.attn == "bf16" else []
    ignore += [f"model.layers.{i}.mlp.{n}_proj" for i in dense_layers for n in ("gate", "up", "down")]
    kw = {
        "scheme": "W4A16", "group_size": 64, "sym": True,
        "iters": a.iters, "nsamples": nsamples, "seqlen": a.seqlen, "batch_size": a.batch_size,
        "low_gpu_mem_usage": True, "low_cpu_mem_usage": True, "device_map": a.device, "ignore_layers": ",".join(ignore),
        "model_dtype": "bf16", "seed": a.seed, "disable_model_free": True,
        "trust_remote_code": True,     # the port through the shim's auto_map (AutoRound 0.18's default is False)
    }
    if a.iters == 0:
        kw["disable_opt_rtn"] = True
    if a.torch_compile != "auto":
        kw["enable_torch_compile"] = a.torch_compile == "on"
    return kw


def keep_store_on_resume() -> None:
    """With AR_RESUME_DIR set: each layer's cross-layer store entries are written before AutoRound records the
    layer done (so the record never claims a layer whose store is missing), and read back on a resume."""
    resume = os.environ.get("AR_RESUME_DIR")
    if not resume:
        return
    store = os.path.join(resume, "kolibri1_1_store")
    os.environ["KOLIBRI1_1_STORE_DIR"] = store
    from auto_round.utils import resume as R
    done = R.ResumeState.mark_block_done

    def mark_block_done(self, block_name, q_input, input_ids):
        ports = [m for n, m in list(sys.modules.items()) if n.endswith("modeling_kolibri1_1") and hasattr(m, "store_dump")]
        for m in ports:
            m.store_dump(int(block_name.rsplit(".", 1)[1]), store)
        done(self, block_name, q_input, input_ids)

    R.ResumeState.mark_block_done = mark_block_done


def restore_config(export: str, source: str) -> list:
    """Puts back into the export's config.json every source key its save dropped or changed (not the
    quantisation, dtype and code-location keys); copies the port's files in with their auto_map.
    Returns the keys put back."""
    src = C.read_json(os.path.join(source, "config.json"))
    path = os.path.join(export, "config.json")
    cfg = C.read_json(path)
    fixed = sorted(k for k, v in src.items() if k not in C.CONFIG_KEEP_OUT and cfg.get(k) != v)
    cfg.update({k: src[k] for k in fixed})
    cfg["architectures"] = src["architectures"]     # the shim's renamed one (common.make_shim) never ships
    v = C.variant(source)
    cfg["auto_map"] = v["auto_map"]
    C.write_json(path, cfg)
    C.copy_port(v, export)
    return fixed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="the bf16 model (HF id or snapshot); (re)makes --shim from it")
    ap.add_argument("--shim", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--attn", choices=("int4", "bf16"), required=True)
    ap.add_argument("--device", default="xpu", help="AutoRound's device_map: xpu | cuda | cpu")
    ap.add_argument("--nsamples", type=int, default=0, help="0 = every row of --calib")
    ap.add_argument("--seqlen", type=int, default=C.SEQLEN)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--source", help="the bf16 snapshot whose bytes the unquantised tensors must equal "
                                     "(default: the shim, which links to it)")
    ap.add_argument("--torch-compile", choices=("auto", "on", "off"), default="auto",
                    help="AutoRound's torch.compile of each block (auto = its own default)")
    ap.add_argument("--print-only", action="store_true", help="print the AutoRound call and exit")
    a = ap.parse_args()

    import torch
    if a.print_only and not os.path.exists(a.calib):
        ids, cats, meta, n = None, None, None, f"<rows of {a.calib}>"
    else:
        ids, cats, meta = C.load_rows(a.calib)
        if ids.shape[1] != a.seqlen:
            raise SystemExit(f"{a.calib}: rows are {ids.shape[1]} tokens, --seqlen {a.seqlen}")
        n = ids.shape[0] if a.nsamples <= 0 else min(a.nsamples, ids.shape[0])
    if a.model and not a.print_only:
        source = C.resolve_model(a.model)
        C.make_shim(source, a.shim)
        a.source = a.source or source
    cfg_dir = a.shim if os.path.exists(os.path.join(a.shim, "config.json")) else \
        a.model if a.model and os.path.isdir(a.model) else None
    cfg = C.read_json(os.path.join(cfg_dir, "config.json")) if cfg_dir else {}
    kw = settings(a, n, cfg.get("mlp_only_layers") or ())
    call = (f"AutoRound({a.shim!r}, dataset=<{n} rows of {a.calib}>, "
            + ", ".join(f"{k}={v!r}" for k, v in kw.items())
            + f").quantize_and_save({a.out!r}, format='auto_round:auto_gptq')")
    print(call, flush=True)
    if a.print_only:
        return
    os.environ["AR_DISK_STREAM_MODEL"] = "1"
    keep_store_on_resume()
    from auto_round import AutoRound
    data = [ids[i:i + 1].clone() for i in range(n)]
    ar = AutoRound(a.shim, dataset=data, **kw)
    ar.quantize_and_save(a.out, format="auto_round:auto_gptq")
    export = C.find_export(a.out)
    restored = C.restore_bf16(export, a.source or a.shim)
    C.log(f"bf16 tensors: {restored}")
    config_keys = restore_config(export, a.source or a.shim)
    C.log(f"config.json: source keys put back {config_keys}")
    recipe = {"autoround": autoround_commit(), "call": call, "settings": kw, "calib": os.path.abspath(a.calib),
              "calib_sha256": C.sha256_file(a.calib), "calib_rows": n, "calib_meta": meta,
              "attn": a.attn, "iters": a.iters, "torch": torch.__version__, "bf16_restore": restored,
              "config_keys_restored": config_keys,
              "env": {"AR_DISK_STREAM_MODEL": "1", "AR_RESUME_DIR": os.environ.get("AR_RESUME_DIR")}}
    C.write_json(os.path.join(export, "kolibri_recipe.json"), recipe)
    C.log(f"exported to {export}")


if __name__ == "__main__":
    main()
