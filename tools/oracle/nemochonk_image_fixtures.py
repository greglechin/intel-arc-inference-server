#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""the image preprocessing fixtures for tests/model/mistral5/mistral5_image_test.cc, from mistral-common's ImageEncoder.

    nemochonk_image_fixtures.py [tests/model/mistral5/mistral5_fixtures] [tests/mqb/media_tower/image/fixtures]

Run once with a venv that has the reference, mistral-common at one commit, beside opencv, numpy and pillow:

    pip install git+https://github.com/mistralai/mistral-common@d4343493d620df7d4e873652bc089232b44e2bee \
        opencv-python-headless numpy pillow

The output is committed. The version string does not name the reference: PyPI's wheel is a 2.0.0rc1 too, and leaves an
RGB picture's colour key unpainted and an EXIF orientation unapplied, so the script tries both and writes nothing where
one is missing. The encoder is the release's: params.json's patch_size 14, max_image_size 1540 and spatial_merge_size 2,
and the ids 10, 12 and 13 of [IMG], [IMG_BREAK] and [IMG_END].

The encoded inputs are tests/mqb/media_tower/image/fixtures' (tools/oracle/qwen4_image_fixtures.py wrote them: every PNG
colour type and bit depth, tRNS keys, EXIF orientations, JPEG, WebP, GIF, BMP). The sizes that matter to this processor
are pictures computed from a formula, which the test computes too, so no file holds them. `pattern`, smooth ramps: one
pixel, under a tile, whole tiles, a picture that grows a side and shrinks the other, a screenshot, sides over the limit
by whole and by broken factors, long thin ones, and some under a smaller limit. `noise`: the ways INTER_AREA takes a
side, each of which has to show in the bf16 patches.

The library takes a request's image part to the patches by itself, its loader included. `held_from` says what it was
given, and so what the engine is held to:

  bytes        the file: the engine's own decode and preprocess of the same bytes give the same patches
  pil_pixels   the file, a JPEG: the engine's decoder is within 3 levels of PIL's (mqb/media_tower/image/decode.h), so
               its preprocess starts from PIL's pixels
  high_bytes   a 16-bit gray PNG's samples cut to their high byte, the engine's rule, where PIL's conversion clips them
               at 255 (a white page); the engine starts from the file
  formula      a computed picture

  cases.json   the reference's version and commit, then an entry an image: the input (a file, or a formula and its
               size), the limit of a side, the picture's size and the sha256 of its RGB bytes, the prompt's ids as
               [rows, columns], the sha256 of the bf16 patches ([patches][588]: 3 channels x 14 x 14; tiles in raster
               order, the 2 x 2 patches of each too) and the digest the engine keys its prefix cache with
  <name>.png   the transparent forms the other fixtures lack: a key of 1-, 2- and 4-bit gray, and of a 16-bit colour
  <name>.bmp   and an alpha mask: of 32 bits, with alphas of every kind and with zeros alone, and of 16 bits
  grid.u16     the rows and columns of image tokens for SIZES at each limit of SIDES, in that order, little-endian
               uint16
"""
import base64
import collections
import hashlib
import io
import json
import os
import struct
import sys
import zlib

_HERE = os.path.dirname(os.path.abspath(__file__))
# this directory's tokenize.py would shadow the standard library's
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import cv2  # noqa: E402
import mistral_common  # noqa: E402
import numpy as np  # noqa: E402
import PIL  # noqa: E402
import PIL.Image as Image  # noqa: E402
from mistral_common.protocol.instruct.chunk import ImageChunk, ImageURLChunk  # noqa: E402
from mistral_common.tokens.tokenizers import image as reference  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "../../tests/model/mistral5/mistral5_fixtures")
FILES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "../../tests/mqb/media_tower/image/fixtures")
COMMIT = "d4343493d620df7d4e873652bc089232b44e2bee"   # of github.com/mistralai/mistral-common
PATCH, MERGE, SIDE = 14, 2, 1540
TILE = PATCH * MERGE
IMG, BREAK, END = 10, 12, 13


def encoder(side):
    return reference.ImageEncoder(reference.ImageConfig(PATCH, side, MERGE), reference.SpecialImageIDs(IMG, BREAK, END))


def part(data, kind):
    """A file as a request's image part."""
    return ImageURLChunk(image_url=f"data:image/{kind};base64,{base64.b64encode(data).decode()}")


def picture_of(sent):
    """The RGB picture the encoder resizes."""
    return reference._convert_to_rgb(reference.image_from_chunk(sent))


def probe(**saved):
    """The library's picture of a PNG of 2 x 1 pixels of one colour."""
    b = io.BytesIO()
    Image.new("RGB", (2, 1), (5, 6, 7)).save(b, "PNG", **saved)
    return picture_of(part(b.getvalue(), "png"))


turned = Image.Exif()
turned[0x0112] = 6
for right, what in ((np.asarray(probe(transparency=(5, 6, 7))).min() == 255, "paint an RGB picture's colour key white"),
                    (probe(exif=turned).size == (1, 2), "apply an EXIF orientation")):
    if not right:
        sys.exit(f"this mistral-common {mistral_common.__version__} does not {what}: install "
                 f"git+https://github.com/mistralai/mistral-common@{COMMIT}")
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------------------------------------------- the grid
SIZES = [(a, a) for a in range(1, 2101)]
SIZES += [(h, w) for h in range(20, 4200, 137) for w in range(20, 4200, 141)]
SIZES += [(1, 5000), (5000, 1), (3, 600), (600, 3), (1540, 1541), (1541, 1540), (1, 200000), (200000, 1), (8000, 6000)]
SIDES = (SIDE, 280)


class Sized:
    def __init__(self, h, w):
        self.size = (w, h)


with open(os.path.join(OUT, "grid.u16"), "wb") as f:
    for side in SIDES:
        e = encoder(side)
        for h, w in SIZES:
            cols, rows = e._image_to_num_tokens(Sized(h, w))
            f.write(struct.pack("<2H", rows, cols))


# ------------------------------------------------------------------------------------------------------- inputs
def pattern(w, h):
    """The test's picture of a size: every channel a different ramp of the pixel's column and row."""
    y, x = np.ogrid[0:h, 0:w]
    ramps = (x * 3 + y, y * 5 + 17, x * 7 + y * 2)
    return Image.fromarray(np.stack([np.broadcast_to(r.astype(np.uint8), (h, w)) for r in ramps], -1))


def noise(w, h):
    """The test's noise of a size: 255 x the channel's mean in the normalisation, taken up or down to a whole level by a
    hash of the value's place. An area's mean lies near the normalisation's zero then, where bf16 shows the last bits of
    the resize's fp32."""
    v = np.arange(1, h * w * 3 + 1, dtype=np.uint32) * np.uint32(0x9E3779B9)
    v = (v ^ v >> 16) * np.uint32(0x9E3779B9) >> 24
    return Image.fromarray(((v.reshape(h, w, 3) + np.array([31429, 29887, 26648], np.uint32)) >> 8).astype(np.uint8))


PATTERNS = [   # (width, height, the longest side)
    (1, 1, SIDE), (10, 10, SIDE), (27, 29, SIDE), (28, 28, SIDE), (56, 28, SIDE), (130, 70, SIDE), (500, 500, SIDE),
    (2000, 20, SIDE), (20, 2000, SIDE), (600, 3, SIDE), (1920, 1080, SIDE), (1540, 1540, SIDE), (1541, 1540, SIDE),
    (3080, 1568, SIDE), (4620, 4620, SIDE), (4000, 3000, SIDE), (640, 480, 280), (560, 560, 280), (1000, 90, 280),
]
NOISE = [   # the same; how its width and its height shrink: whole factors are summed and scaled once, others weighted
    (840, 840, 280),     # by 3 and 3
    (1400, 140, 280),    # by 5 and 5
    (28, 3080, 280),     # kept, by 11
    (130, 1400, 280),    # by a broken factor, by 5
    (28, 20, SIDE),      # kept, grows
    (840, 10, 280),      # by 3, grows
    (2744, 56, 56),      # by 49 and 2, but 1 / (56 / 2744) is not 49 in fp64: weighted
    (56240, 30, 56),     # both broken; the last column's area ends an fp64 rounding past the picture and is cut there
]
FORMULAS = {"pattern": (pattern, PATTERNS), "noise": (noise, NOISE)}
files = json.load(open(os.path.join(FILES, "cases.json")))["cases"]
inputs = [(e["name"], e["format"], e["file"], None, SIDE, e) for e in files]
inputs += [(f"{formula}_{w}x{h}" + ("" if side == SIDE else f"_side{side}"), formula, None, (w, h), side, None)
           for formula, (_, sizes) in FORMULAS.items() for w, h, side in sizes]


def png(depth, colour, rows, key):
    """A PNG of 8 x 1 pixels a row, which PIL cannot write: `rows` packed, `key` its tRNS."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 8, len(rows), depth, colour, 0, 0, 0)) + chunk(b"tRNS", key) +
            chunk(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows))) + chunk(b"IEND", b""))


def bmp(word, pixels, *masks):
    """A BMP of 8 x 2 pixels, bottom row first, with a BITMAPV4HEADER, which PIL cannot write: `masks` are those of red,
    green, blue and alpha in a pixel's `word`."""
    data = struct.pack(f"<16{word}", *pixels)
    head = struct.pack("<I2i2H6I4I52x", 108, 8, 2, 1, 8 * struct.calcsize(word), 3, len(data), 0, 0, 0, 0, *masks)
    return b"BM" + struct.pack("<I4xI", 14 + len(head) + len(data), 14 + len(head)) + head + data


dark, far = struct.pack(">3H", 5, 6, 7), struct.pack(">3H", 0x1205, 0x1206, 0x1207)   # a key that fits a byte, one that does not
high = struct.pack(">3H", 0x0505, 0x0606, 0x0707)
hues = [0xC81E5A, 0x1EC85A, 0x5A1EC8, 0x000000]
veiled = [a << 24 | hues[i % 4] for i, a in enumerate((255, 0, 128, 0, 1, 254, 64, 200, 0, 255, 0, 77, 129, 3, 252, 0))]
OWN = {
    "gray1_trns.png": png(1, 0, [b"\x35", b"\xf0"], struct.pack(">H", 1)),
    "gray1_trns_black.png": png(1, 0, [b"\x35", b"\xf0"], struct.pack(">H", 0)),
    "gray2_trns.png": png(2, 0, [b"\x1b\xe4"], struct.pack(">H", 3)),
    "gray4_trns.png": png(4, 0, [b"\x01\x23\x4f\x0f"], struct.pack(">H", 0)),
    "rgb16_trns_byte.png": png(16, 2, [(dark + high) * 4], dark),
    "rgb16_trns_wide.png": png(16, 2, [(far + dark) * 4], far),
    "bmp32_alpha.bmp": bmp("I", veiled, 0xFF0000, 0xFF00, 0xFF, 0xFF000000),
    # colours under an alpha of zeros alone, which lies in the low byte
    "bmp32_clear.bmp": bmp("I", [hue << 8 for hue in hues * 4], 0xFF000000, 0xFF0000, 0xFF00, 0xFF),
    # red, green, blue and white, their alpha bit clear and set: PIL reads 16 bits without it
    "bmp16_alpha.bmp": bmp("H", [a | c for a in (0, 0x8000) for c in (0x7C00, 0x3E0, 0x1F, 0x7FFF)] * 2,
                           0x7C00, 0x3E0, 0x1F, 0x8000),
}
for fname, data in OWN.items():
    with open(os.path.join(OUT, fname), "wb") as f:
        f.write(data)
inputs += [(fname[:-4], fname[-3:], fname, None, SIDE, None) for fname in OWN]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def bf16(x):
    """fp32 rounded to bf16, half to even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def digest(grid, data):
    """The grid, then the sha256 of each 1 MiB chunk of the bf16 patches."""
    chunks = [hashlib.sha256(data[i:i + (1 << 20)]).digest() for i in range(0, len(data), 1 << 20)]
    return sha(struct.pack("<3I", *grid) + b"".join(chunks))


def patches(pixels):
    """[3][rows][columns] as the engine's patches: tiles in raster order, a tile's patches too."""
    c, h, w = pixels.shape
    x = pixels.reshape(c, h // TILE, MERGE, PATCH, w // TILE, MERGE, PATCH)
    return x.transpose(1, 4, 2, 5, 0, 3, 6)


out = []
for name, fmt, fname, size, side, entry_of in inputs:
    own = fname in OWN
    if size:
        held, sent = "formula", ImageChunk(image=FORMULAS[fmt][0](*size))
    else:
        held, sent = "bytes", part(open(os.path.join(OUT if own else FILES, fname), "rb").read(), fmt)
        opened = reference.image_from_chunk(sent)
        if opened.mode.startswith("I;16"):
            high = (np.asarray(opened).astype(np.uint16) >> 8).astype(np.uint8)
            held, sent = "high_bytes", ImageChunk(image=Image.fromarray(high, "L"))
    rgb = np.asarray(picture_of(sent))
    entry = {"name": name, "format": fmt, "side": side, "width": rgb.shape[1], "height": rgb.shape[0],
             "rgb_sha256": sha(rgb.tobytes())}
    if fname:
        entry["file"] = fname
    if own:   # it lies beside this file
        entry["own"] = True
    if entry_of is not None and "rgb_file" in entry_of:   # JPEG: the pixels PIL decoded
        held, entry["rgb_file"] = "pil_pixels", entry_of["rgb_file"]
        assert sha(open(os.path.join(FILES, entry_of["rgb_file"]), "rb").read()) == entry["rgb_sha256"], name
    entry["held_from"] = held
    made = []
    for fast in (True, False):   # OpenCV's processor-specific code computes the same values
        cv2.setUseOptimized(fast)
        made.append(encoder(side)(sent))
    pixels, ids = made[0].image, made[0].tokens
    assert pixels.dtype == np.float32 and np.array_equal(pixels, made[1].image), name
    rows, cols = pixels.shape[1] // TILE, pixels.shape[2] // TILE
    assert ids == (([IMG] * cols + [BREAK]) * rows)[:-1] + [END], name
    data = bf16(patches(pixels)).tobytes()
    grid = [1, rows * MERGE, cols * MERGE]
    entry.update(tokens=[rows, cols], bf16_sha256=sha(data), digest=digest(grid, data))
    out.append(entry)

with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"mistral_common": mistral_common.__version__, "mistral_common_commit": COMMIT, "opencv": cv2.__version__,
               "numpy": np.__version__, "pillow": PIL.__version__, "cases": out}, f, indent=1)
    f.write("\n")
groups = collections.Counter(entry["held_from"] for entry in out)
print(f"{len(out)} images, {dict(groups)}, {len(SIDES)} x {len(SIZES)} grids")
