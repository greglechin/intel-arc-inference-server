#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Mistral 5 Nano's image path on the CPU: the reference the engine's image preprocessing (src/model/mistral5/picture.cc) and
the card's vision tower (src/model/mistral5/tower.cc, tests/model/mistral5/mistral5_vision_test.cc) are held to.

    nemochonk_vision_ref.py --weights <snapshot dir> [--out DIR] [--cases rgb_77x45,small,wide,tall,screen,largest]
                            [--image FILE ...]

Needs torch, numpy, safetensors, pillow, opencv-python-headless and mistral-common at the commit
nemochonk_image_fixtures.py names; no card. `--weights` is a folder with the release's params.json and the
consolidated*.safetensors that hold vision_encoder.*, pre_mm_projector_norm, patch_merger.* and
vision_language_adapter.*, all bf16; only those tensors are read.

The pixels and the prompt's ids are mistral-common's own (ImageEncoder). The encoder follows the makers' vLLM fork
(github.com/mistral/Mistral5-NemoChonk-Preview at 16916ca8d880553d3fa46e40715654c1b6d2f2c3, vllm/model_executor/models/pixtral.py):
a convolution of 14 x 14 pixels, an RMS norm, layers of attention over the whole picture with an axial rotation whose rows take
the even frequencies and whose columns the odd ones, a SiLU-gated feed-forward, an RMS norm, the 2 x 2 merge in F.unfold's order
and two linears. Between those stands the tanh GELU params.json asks for (projector_gelu_tanh_approximate); the fork computes the
exact one, which differs by less than a bf16 step of the largest value.

Two runs: fp32 (the bf16 weights widened), the reference; and bf16 as the served model runs it (every linear an fp32 sum rounded
once), whose distance to fp32 is what a correct bf16 tower may differ by.

The cases are a file of the tree (rgb_77x45, 6 image tokens: rounding stays small to the last stage) and synthetic
pages, up to the most image tokens a picture has (largest, 3,025: the card's projector takes 2,048 at a time). --image
adds files.

Per case, under <OUT>/<case>/ ($B70_DATA/oracle-out/mistral5-vision by default), raw little-endian, bf16 as uint16:

    case.json      name, image [width, height], grid [1, rows, columns] (patches), the versions
    rgb.u8         the picture, [height][width][3]
    ids.u32        the prompt's ids of the picture: [IMG], [IMG_BREAK] and [IMG_END]
    patches.bf16   [patches][588], tiles of 2 x 2 patches in raster order and the patches of each too: what the tower takes
    embed block0 last   .f32 and .bf16: behind ln_pre, the first and the last layer, [patches][2048], in the patches' order
    out            .f32 and .bf16: the image tokens the language model takes, [tokens][3072]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]   # tools/oracle/tokenize.py

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import mistral_common  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from mistral_common.protocol.instruct.chunk import ImageChunk  # noqa: E402
from mistral_common.tokens.tokenizers import image as reference  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402
from safetensors import safe_open  # noqa: E402

CASES = {   # a file, or the width and height of a synthetic picture
    "rgb_77x45": os.path.join(_HERE, "../../tests/mqb/media_tower/image/fixtures/rgb_77x45.png"),
    "small": (300, 200),
    "wide": (1500, 90),
    "tall": (120, 900),
    "screen": (1920, 1080),
    "largest": (1540, 1540),
}
IDS = {"img": 10, "img_break": 12, "img_end": 13}


class Weights:
    def __init__(self, directory):
        self.at = {}
        for path in sorted(Path(directory).glob("consolidated*.safetensors")):
            f = safe_open(path, framework="pt")
            self.at.update({name: f for name in f.keys()})

    def __call__(self, name):
        w = self.at[name + ".weight"].get_tensor(name + ".weight")
        assert w.dtype == torch.bfloat16, (name, w.dtype)
        return w.float()


@torch.inference_mode()
def tower(patches, h, w, weights, config, dtype, keep):
    """`patches`: [h * w][588] in raster order. The image tokens; keep(name, rows) for the stages. A step is computed in
    fp32 (in fp64 for a `dtype` of fp64) and its result kept in `dtype`."""
    width, heads = config["hidden_size"], config["num_attention_heads"]
    head = width // heads
    full = torch.promote_types(dtype, torch.float32)

    def linear(x, *names):
        return (x.to(full) @ torch.cat([weights(n).flatten(1) for n in names]).T.to(full)).to(dtype)

    def norm(x, name):
        x = x.to(full)
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weights(name)).to(dtype)

    x = norm(linear(patches.to(dtype), "vision_encoder.patch_conv"), "vision_encoder.ln_pre")
    keep("embed", x)
    inverse = 1.0 / config["rope_theta"] ** (torch.arange(0, head, 2).to(full) / head)
    rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    angle = torch.cat((torch.outer(rows.flatten(), inverse[::2]), torch.outer(cols.flatten(), inverse[1::2])), -1)
    turn = torch.polar(torch.ones_like(angle), angle)

    def rotated(q):
        return torch.view_as_real(torch.view_as_complex(q.to(full).unflatten(-1, (-1, 2))) * turn).flatten(-2).to(dtype)

    for layer in range(config["num_hidden_layers"]):
        at = f"vision_encoder.transformer.layers.{layer}."
        y = norm(x, at + "attention_norm")
        q, k, v = (linear(y, at + f"attention.w{n}").view(-1, heads, head).transpose(0, 1) for n in "qkv")
        y = F.scaled_dot_product_attention(rotated(q)[None], rotated(k)[None], v[None])[0]
        x = x + linear(y.transpose(0, 1).flatten(1), at + "attention.wo")
        y = norm(x, at + "ffn_norm")
        x = x + linear(F.silu(linear(y, at + "feed_forward.w1")) * linear(y, at + "feed_forward.w3"), at + "feed_forward.w2")
        if layer == 0:
            keep("block0", x)
    keep("last", x)
    x = norm(x, "pre_mm_projector_norm")
    m = config["spatial_merge_size"]
    x = F.unfold(x.T.reshape(1, width, h, w).to(full), kernel_size=m, stride=m)[0].T.to(dtype)
    x = linear(x, "patch_merger.merging_layer")
    x = F.gelu(linear(x, "vision_language_adapter.w_in"), approximate="tanh")
    return linear(x, "vision_language_adapter.w_out")


def synthetic(width, height):
    """A page: ramps, boxes and lines of text."""
    y, x = np.mgrid[0:height, 0:width]
    im = Image.fromarray(np.stack([255 - x * 90 // width, 240 - y * 70 // height, 220 + (x + y) % 30], -1).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for i in range(0, height, 24):
        draw.text((8 + (i * 7) % 40, i), f"row {i}: the quick brown fox {i * 37 % 1000} jumps", fill=(20, 30, 40 + i % 200))
    for i in range(0, width, 160):
        draw.rectangle((i + 20, height // 3, i + 70, height // 3 + 30), outline=(200, 30, 30), fill=(i % 255, 120, 60))
    return im


def load(path):
    return reference._convert_to_rgb(ImageOps.exif_transpose(Image.open(path)))


def prepare(picture, config):
    """What mistral-common's encoder makes of a picture: the prompt's ids, the pixels in bf16 [3][height][width], the
    same as patches [h * w][588] in raster order, h and w."""
    p = config["patch_size"]
    encoder = reference.ImageEncoder(reference.ImageConfig(p, config["max_image_size"], config["spatial_merge_size"]),
                                     reference.SpecialImageIDs(**IDS))
    encoded = encoder(ImageChunk(image=picture))
    pixels = torch.from_numpy(encoded.image).to(torch.bfloat16)
    h, w = pixels.shape[1] // p, pixels.shape[2] // p
    patches = pixels.unfold(1, p, p).unfold(2, p, p).permute(1, 2, 0, 3, 4).reshape(h * w, -1)
    return encoded.tokens, pixels, patches, h, w


def distance(a, ref):
    """1 - cosine of a row: the mean, the median and the worst row."""
    d = 1 - F.cosine_similarity(a.double(), ref.double(), dim=-1)
    return f"{d.mean():.2e} / {d.median():.2e} / {d.max():.2e}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", default=os.path.join(os.environ.get("B70_DATA", "."), "oracle-out/mistral5-vision"))
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--image", action="append", default=[])
    args = parser.parse_args()
    config = json.loads((Path(args.weights) / "params.json").read_text())["vision_encoder"]
    weights = Weights(args.weights)
    m = config["spatial_merge_size"]
    pictures = {name: load(CASES[name]) if isinstance(CASES[name], str) else synthetic(*CASES[name])
                for name in args.cases.split(",") if name}
    pictures.update({Path(path).stem: load(path) for path in args.image})
    for name, picture in pictures.items():
        ids, _, patches, h, w = prepare(picture, config)
        # the engine's patches among the raster's
        order = torch.arange(h * w).view(h // m, m, w // m, m).transpose(1, 2).flatten()
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)

        def save(stage, x):
            x = x.contiguous()
            if x.dtype == torch.bfloat16:
                x.view(torch.int16).numpy().tofile(out / f"{stage}.bf16")
            else:
                x.numpy().tofile(out / f"{stage}.f32")

        np.asarray(picture).tofile(out / "rgb.u8")
        np.array(ids, "<u4").tofile(out / "ids.u32")
        save("patches", patches[order])
        runs = []
        for dtype in (torch.float32, torch.bfloat16):
            stages = {}
            stages["out"] = tower(patches, h, w, weights, config, dtype, lambda n, x: stages.__setitem__(n, x[order]))
            for stage, x in stages.items():
                save(stage, x)
            runs.append(stages)
        (out / "case.json").write_text(json.dumps({"name": name, "image": list(picture.size), "grid": [1, h, w],
                                                   "mistral_common": mistral_common.__version__, "torch": torch.__version__}) + "\n")
        print(f"{name}: {picture.width} x {picture.height}, {h} x {w} patches; bf16 to fp32, 1 - cosine of a row, "
              "mean / median / worst: " +
              ", ".join(f"{s} {distance(runs[1][s], runs[0][s])}" for s in runs[0]), flush=True)


if __name__ == "__main__":
    main()
