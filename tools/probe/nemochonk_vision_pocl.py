#!/usr/bin/env python3
"""Mistral 5's vision tower kernels (src/kernels/media/*.cl, its builds) on the CPU through PoCL. The sibling of
vision_pocl.py, whose helpers and container (its docstring) it uses.

  nemochonk_vision_pocl.py kernels [--repo DIR]
      each kernel on random rows against numpy: the RMS norm, the rotation, the attention, the gated epilogue
  nemochonk_vision_pocl.py tower --weights <snapshot dir> --oracle <oracle dir> [--cases small,tall,wide] [--repo DIR]
      the whole tower as src/model/mistral5/tower.cc lays it out - the products' weights turned and padded, the merger's columns
      in the patches' order, the sums in rows of whole 256s - with numpy in the place of linear_prompt_bf16, against
      tools/oracle/nemochonk_vision_ref.py's runs at the bars of tests/model/mistral5/mistral5_vision_test.cc

The attention's matrix instructions are emulated (intel_matrix_emu.h): this proves the layout, the masking and the logic, not the
card's bits.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_pocl as vp  # noqa: E402

bf, fp, u = vp.f32_to_bf16, vp.bf16_to_f32, np.uint32
H, HEADS, HD, F, D = 2048, 16, 128, 6144, 3072
NAN = 0x7FC0


class Card:
    def __init__(self, repo):
        import pyopencl as cl
        self.cl, self.repo, self.made = cl, repo, {}
        self.ctx = cl.create_some_context(interactive=False)
        self.q = cl.CommandQueue(self.ctx)
        self.defs = vp.cmake_defines(repo)

    def kernel(self, name, entry):
        if name not in self.made:
            src, defines = self.defs[name]
            options = ["-cl-std=CL3.0", "-cl-fp32-correctly-rounded-divide-sqrt", "-DBF16_SHIFT", "-I" + self.repo + "/src/kernels"]
            self.made[name] = self.cl.Kernel(self.cl.Program(self.ctx, vp.kernel_source(self.repo, src)).build(options + defines), entry)
        return self.made[name]

    def buf(self, a):
        f = self.cl.mem_flags
        return self.cl.Buffer(self.ctx, f.READ_WRITE | f.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def fetch(self, b, shape):
        a = np.empty(shape, np.uint16)
        self.cl.enqueue_copy(self.q, a, b).wait()
        return a

    # the launches of mqb/media_tower/image/walk.cc
    def norm(self, x, weight):
        y = self.buf(np.full(x.shape, NAN, np.uint16))
        self.kernel("media_rms_norm_2048", "media_layer_norm")(self.q, (len(x) * 128,), (128,), self.buf(x), self.buf(weight),
                                                               self.buf(np.full(H, NAN, np.uint16)), y)
        return self.fetch(y, x.shape)

    def finish(self, name, sums, n, to):
        y = self.buf(to)
        self.kernel(name, "media_epilogue")(self.q, (len(sums) * 256,), (256,), self.buf(sums), u(sums.shape[1]),
                                            self.buf(np.zeros(max(3 * H, D), np.uint16)), y, u(n), u(n))
        return self.fetch(y, (len(sums), n))

    def rotate(self, sums, h, w, chunk=2048):
        n = len(sums)
        cap = vp.pad(n, 256)
        axis = HD // 4
        frequencies = np.array([1 / np.float32(1e4) ** np.float32(2 * (2 * (j % axis) + j // axis) / HD) for j in range(2 * axis)], np.float32)
        qkv = self.buf(np.full((3, HEADS, cap, HD), NAN, np.uint16))
        k = self.kernel("media_qkv_rows_first", "media_qkv")
        for r in range(0, n, chunk):
            part = sums[r:r + chunk]
            k(self.q, (len(part) * 256,), (256,), self.buf(part), u(part.shape[1]), self.buf(np.zeros(3 * H, np.uint16)),
              self.buf(frequencies), qkv, u(r), u(cap), u(h), u(w))
        return qkv, cap

    def attend(self, qkv, n, cap):
        out = self.buf(np.full((cap, H), vp.SENTINEL, np.uint16))
        self.kernel("media_flash_attn_hd128", "media_flash_attn")(
            self.q, ((n + 31) // 32 * 64, HEADS), (64, 1), qkv, out, u(0), u(n), u(cap), np.float32(1 / np.sqrt(HD) * 1.4426950408889634))
        a = self.fetch(out, (cap, H))
        assert (a[n:] == vp.SENTINEL).all(), "a row behind the picture was written"
        return a[:n]


def places(h, w):
    """The row and column of each patch: tiles of 2 x 2 in raster order, the patches of each too."""
    order = np.arange(h * w).reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).ravel()
    return order // w, order % w


def judge(name, got, ref, most, mean):
    keep = np.abs(fp(ref)) > np.abs(fp(ref)).max() * 0.01
    d = np.abs(vp.bf16_key(got).astype(np.int64) - vp.bf16_key(ref).astype(np.int64))[keep]
    ok = np.isfinite(fp(got)).all() and d.max() <= most and d.mean() <= mean
    print(f"{name}: {d.max()} bf16 ulp at most, {d.mean():.5f} in the mean {'ok' if ok else '**OVER THE BAR**'}")
    return ok


def kernels(card):
    rng = np.random.default_rng(7)
    h, w = 6, 26   # over two tiles of 64 keys, the last one broken
    n, ok = h * w, True
    x, weight = bf(rng.normal(size=(n, H)).astype(np.float32)), bf(rng.uniform(0.4, 1.5, H).astype(np.float32))
    ref = fp(x) / np.sqrt((fp(x) ** 2).mean(1, keepdims=True) + np.float32(1e-5)) * fp(weight)
    ok &= judge("RMS norm", card.norm(x, weight), bf(ref), 1, 0.001)

    sums = rng.normal(size=(n, 2 * F)).astype(np.float32) * 3
    gate, up = fp(bf(sums[:, :F])), fp(bf(sums[:, F:]))
    got = card.finish("media_epilogue_gated_silu", sums, F, np.full((n, F), NAN, np.uint16))
    ok &= judge("gated SiLU", got, bf(fp(bf(gate / (1 + np.exp(-gate)))) * up), 1, 0.001)

    sums = rng.normal(size=(n, 3 * H)).astype(np.float32)
    row, col = places(h, w)
    base = 1e4 ** (-np.arange(0, HD, 2) / HD)
    angle = np.hstack((np.outer(row, base[::2]), np.outer(col, base[1::2])))
    want = fp(bf(sums)).reshape(n, 3, HEADS, HD).transpose(1, 2, 0, 3).copy()
    pairs = want[:2].reshape(2, HEADS, n, HD // 2, 2)
    turned = (pairs[..., 0] + 1j * pairs[..., 1]) * np.exp(1j * angle)
    want[:2] = np.stack((turned.real, turned.imag), -1).reshape(2, HEADS, n, HD)
    qkv, cap = card.rotate(sums, h, w, chunk=100)
    got = card.fetch(qkv, (3, HEADS, cap, HD))
    assert (got[:, :, n:] == NAN).all(), "a row behind the picture was written"
    ok &= judge("rotation", got[:, :, :n], bf(want.astype(np.float32)), 1, 0.001)

    # The softmax's weights are rounded to bf16, a tile of 64 keys at a time over the largest score so far: with the same rounding
    # the kernel is exact but for its sums; how far that lies from the exact softmax is printed beside it.
    q, k, v = fp(got[:, :, :n]).astype(np.float64)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(HD)
    top, total, sums = s[..., :1] * 0 - np.inf, 0, 0
    for tile in range(0, n, 64):
        part = s[..., tile:tile + 64]
        now = np.maximum(top, part.max(-1, keepdims=True))
        p, keep = np.exp(part - now), np.exp(top - now)
        total, sums, top = total * keep + p.sum(-1, keepdims=True), sums * keep + fp(bf(p.astype(np.float32))) @ v[:, tile:tile + 64], now
    p = np.exp(s - s.max(-1, keepdims=True))
    rows = lambda a: a.transpose(1, 0, 2).reshape(n, H).astype(np.float32)   # noqa: E731
    exact, got = rows(p / p.sum(-1, keepdims=True) @ v), card.attend(qkv, n, cap)
    print(f"attention: {np.linalg.norm(fp(got) - exact) / np.linalg.norm(exact):.5f} of the exact softmax's length from it")
    return ok & judge("attention", got, bf(rows(sums / total)), 2, 0.003)


def tensors(directory):
    """name -> bf16 array of a folder's consolidated*.safetensors."""
    out = {}
    for name in sorted(os.listdir(directory)):
        if name.startswith("consolidated") and name.endswith(".safetensors"):
            path = os.path.join(directory, name)
            with open(path, "rb") as f:
                size = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(size))
            for tensor, e in header.items():
                if tensor != "__metadata__" and e["dtype"] == "BF16":
                    out[tensor] = np.memmap(path, np.uint16, "r", 8 + size + e["data_offsets"][0], tuple(e["shape"]))
    return out


def held(stage, mine, theirs):
    """The bars of mistral5_vision_test.cc on (mean, median, worst row): whether `mine` is inside, and their text."""
    mean, median, worst = {"last": (2e-2, 3e-4, 3e-2), "out": (2e-2, 1e-3, 1e-2)}.get(stage, (1e-4, 1e-4, 1e-3))
    mean, median = max(mean, 3 * theirs[0]), max(median, 3 * theirs[1])
    row = 3 * theirs[2] <= worst
    return (mine[0] <= mean and mine[1] <= median and (not row or mine[2] <= worst),
            f"{mean:.2e} / {median:.2e} / " + (f"{worst:.2e}" if row else "not held"))


def tower(card, args):
    w = tensors(args.weights)
    layers = json.load(open(os.path.join(args.weights, "params.json")))["vision_encoder"]["num_hidden_layers"]

    def turned(*names):   # loader::Form::Bf16Turned: [inputs in whole 32s][outputs in whole 256s]
        a = np.concatenate([fp(np.asarray(w[n + ".weight"])).reshape(w[n + ".weight"].shape[0], -1) for n in names]).T
        return np.pad(a, ((0, -a.shape[0] % 32), (0, -a.shape[1] % 256)))

    merge = fp(np.asarray(w["patch_merger.merging_layer.weight"]))   # tower.cc: column h * 4 + p is input p * H + h
    merge = merge.reshape(H, H, 4).transpose(2, 1, 0).reshape(4 * H, H)
    vector = lambda n: np.asarray(w[n + ".weight"])   # noqa: E731
    ok = True
    for case in args.cases.split(","):
        at = os.path.join(args.oracle, case)
        _, h, wide = json.load(open(os.path.join(at, "case.json")))["grid"]
        n = h * wide

        def check(stage, got):
            ref = np.fromfile(os.path.join(at, stage + ".f32"), np.float32).reshape(got.shape)
            twin = fp(np.fromfile(os.path.join(at, stage + ".bf16"), np.uint16)).reshape(got.shape)

            def gap(a):
                a, b = a.astype(np.float64), ref.astype(np.float64)
                c = np.sort(1 - (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1)))
                return c.mean(), c[(len(c) - 1) // 2], c[-1]
            mine, theirs = gap(fp(got)), gap(twin)
            good, bars = held(stage, mine, theirs)
            print(f"{case} {stage}: 1 - cosine to fp32, mean / median / worst row: {'%.2e / %.2e / %.2e' % mine}, the "
                  f"bf16 reference's {'%.2e / %.2e / %.2e' % theirs}, the bars {bars} "
                  + ("ok" if good else "**OUTSIDE THE BARS**"), flush=True)
            return good

        patches = np.fromfile(os.path.join(at, "patches.bf16"), np.uint16).reshape(n, 588)
        empty = lambda rows, cols: np.full((rows, cols), NAN, np.uint16)   # noqa: E731
        x = card.finish("media_epilogue_bias", fp(np.pad(patches, ((0, 0), (0, 20)))) @ turned("vision_encoder.patch_conv"), H, empty(n, H))
        x = card.norm(x, vector("vision_encoder.ln_pre"))
        ok &= check("embed", x)
        for l in range(layers):
            t = f"vision_encoder.transformer.layers.{l}."
            y = card.norm(x, vector(t + "attention_norm"))
            y = card.attend(*(lambda qkv, cap: (qkv, n, cap))(*card.rotate(fp(y) @ turned(*(t + "attention.w" + c for c in "qkv")), h, wide)))
            x = card.finish("media_epilogue_resid", fp(y) @ turned(t + "attention.wo"), H, x)
            y = card.norm(x, vector(t + "ffn_norm"))
            y = card.finish("media_epilogue_gated_silu", fp(y) @ turned(t + "feed_forward.w1", t + "feed_forward.w3"), F, empty(n, F))
            x = card.finish("media_epilogue_resid", fp(y) @ turned(t + "feed_forward.w2"), H, x)
            if l == 0:
                ok &= check("block0", x)
        ok &= check("last", x)
        y = card.norm(x, vector("pre_mm_projector_norm")).reshape(n // 4, 4 * H)
        y = card.finish("media_epilogue_bias", fp(y) @ merge, H, empty(n // 4, H))
        y = card.finish("media_epilogue_gelu_tanh", fp(y) @ turned("vision_language_adapter.w_in"), D, empty(n // 4, D))
        ok &= check("out", card.finish("media_epilogue_bias", fp(y) @ turned("vision_language_adapter.w_out"), D, empty(n // 4, D)))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("kernels", "tower"))
    parser.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
    parser.add_argument("--weights")
    parser.add_argument("--oracle")
    parser.add_argument("--cases", default="small,tall,wide")
    args = parser.parse_args()
    card = Card(args.repo)
    ok = kernels(card) if args.command == "kernels" else tower(card, args)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
