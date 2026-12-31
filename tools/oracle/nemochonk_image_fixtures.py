#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""the image preprocessing fixtures for tests/model/mistral5/mistral5_image_test.cc, from mistral-common's ImageEncoder.

    nemochonk_image_fixtures.py [tests/model/mistral5/mistral5_fixtures] [tests/mqb/media_tower/image/fixtures]

Run once with a venv that has mistral-common 2.0 (INTER_AREA; 1.x resizes with INTER_CUBIC), opencv-python-headless,
numpy and pillow; the output is committed. The encoder is the release's: params.json's patch_size 14, max_image_size 1540
and spatial_merge_size 2, and the ids 10, 12 and 13 of [IMG], [IMG_BREAK] and [IMG_END].

The encoded inputs are tests/mqb/media_tower/image/fixtures' (tools/oracle/qwen4_image_fixtures.py wrote them: every PNG
colour type and bit depth, tRNS keys, EXIF orientations, JPEG, WebP, GIF, BMP). The sizes that matter to this processor are
pictures computed from a formula (`pattern`, which the test computes too, so no file holds them): one pixel, under a tile,
whole tiles, a picture that grows a side and shrinks the other, a screenshot, sides over the limit by whole and by broken
factors, long thin ones, and some under a smaller limit. A 16-bit gray PNG is the engine's picture: each sample's high
byte, where PIL's conversion clips at 255.

  cases.json   an entry an image: the input (a file, or `pattern` and its size), the limit of a side, the picture's size and
               the sha256 of its RGB bytes, the prompt's ids as [rows, columns], the sha256 of the bf16 patches
               ([patches][588]: 3 channels x 14 x 14; tiles in raster order, the 2 x 2 patches of each too) and the
               digest the engine keys its prefix cache with
  <name>.png   the transparent forms the other fixtures lack: a key of 1-, 2- and 4-bit gray, and of a 16-bit colour
  grid.u16     the rows and columns of image tokens for SIZES at each limit of SIDES, in that order, little-endian uint16
"""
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
import PIL.ImageOps as ImageOps  # noqa: E402
from mistral_common.tokens.tokenizers import image as reference  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "../../tests/model/mistral5/mistral5_fixtures")
FILES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "../../tests/mqb/media_tower/image/fixtures")
if not mistral_common.__version__.startswith("2."):
    sys.exit(f"mistral-common {mistral_common.__version__}: the release needs 2.0's resize")
os.makedirs(OUT, exist_ok=True)
PATCH, MERGE, SIDE = 14, 2, 1540
TILE = PATCH * MERGE
IMG, BREAK, END = 10, 12, 13


def encoder(side):
    return reference.ImageEncoder(reference.ImageConfig(PATCH, side, MERGE), reference.SpecialImageIDs(IMG, BREAK, END))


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
    y, x = np.mgrid[0:h, 0:w]
    return Image.fromarray(np.stack([(x * 3 + y) & 255, (y * 5 + 17) & 255, (x * 7 + y * 2) & 255], -1).astype(np.uint8))


PATTERNS = [   # (width, height, the longest side)
    (1, 1, SIDE), (10, 10, SIDE), (27, 29, SIDE), (28, 28, SIDE), (56, 28, SIDE), (130, 70, SIDE), (500, 500, SIDE),
    (2000, 20, SIDE), (20, 2000, SIDE), (600, 3, SIDE), (1920, 1080, SIDE), (1540, 1540, SIDE), (1541, 1540, SIDE),
    (3080, 1568, SIDE), (4620, 4620, SIDE), (4000, 3000, SIDE), (640, 480, 280), (560, 560, 280), (1000, 90, 280),
]
files = json.load(open(os.path.join(FILES, "cases.json")))["cases"]
inputs = [(e["name"], e["format"], e["file"], None, SIDE, e) for e in files]
inputs += [(f"pattern_{w}x{h}" + ("" if side == SIDE else f"_side{side}"), "pattern", None, (w, h), side, None)
           for w, h, side in PATTERNS]


def png(depth, colour, rows, key):
    """A PNG of 8 x 1 pixels a row, which PIL cannot write: `rows` packed, `key` its tRNS."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 8, len(rows), depth, colour, 0, 0, 0)) + chunk(b"tRNS", key) +
            chunk(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows))) + chunk(b"IEND", b""))


dark, far = struct.pack(">3H", 5, 6, 7), struct.pack(">3H", 0x1205, 0x1206, 0x1207)   # a key that fits a byte, one that does not
high = struct.pack(">3H", 0x0505, 0x0606, 0x0707)
OWN = {
    "gray1_trns": png(1, 0, [b"\x35", b"\xf0"], struct.pack(">H", 1)),
    "gray1_trns_black": png(1, 0, [b"\x35", b"\xf0"], struct.pack(">H", 0)),
    "gray2_trns": png(2, 0, [b"\x1b\xe4"], struct.pack(">H", 3)),
    "gray4_trns": png(4, 0, [b"\x01\x23\x4f\x0f"], struct.pack(">H", 0)),
    "rgb16_trns_byte": png(16, 2, [(dark + high) * 4], dark),
    "rgb16_trns_wide": png(16, 2, [(far + dark) * 4], far),
}
for name, data in OWN.items():
    with open(os.path.join(OUT, name + ".png"), "wb") as f:
        f.write(data)
inputs += [(name, "png", name + ".png", None, SIDE, None) for name in OWN]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(data):
    with Image.open(io.BytesIO(data)) as raw:
        picture = ImageOps.exif_transpose(raw)
        if raw.mode.startswith("I;16"):
            return Image.fromarray((np.asarray(picture).astype(np.uint16) >> 8).astype(np.uint8), "L").convert("RGB")
        return reference._convert_to_rgb(picture)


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
    own = name in OWN
    picture = pattern(*size) if size else load(open(os.path.join(OUT if own else FILES, fname), "rb").read())
    rgb = np.asarray(picture)
    entry = {"name": name, "format": fmt, "side": side, "width": picture.width, "height": picture.height,
             "rgb_sha256": sha(rgb.tobytes())}
    if fname:
        entry["file"] = fname
    if own:   # it lies beside this file
        entry["own"] = True
    if entry_of is not None and "rgb_file" in entry_of:   # JPEG: the pixels PIL decoded
        entry["rgb_file"] = entry_of["rgb_file"]
        assert sha(open(os.path.join(FILES, entry_of["rgb_file"]), "rb").read()) == entry["rgb_sha256"], name
    e = encoder(side)
    cols, rows = e._image_to_num_tokens(picture)
    made = []
    for fast in (True, False):   # OpenCV's processor-specific code computes the same values
        cv2.setUseOptimized(fast)
        made.append(reference.transform_image(picture, (cols * TILE, rows * TILE)))
    assert made[0].dtype == np.float32 and np.array_equal(*made), name
    data = bf16(patches(made[0])).tobytes()
    grid = [1, rows * MERGE, cols * MERGE]
    entry.update(tokens=[rows, cols], bf16_sha256=sha(data), digest=digest(grid, data))
    out.append(entry)

with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"mistral_common": mistral_common.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
               "pillow": PIL.__version__, "cases": out}, f, indent=1)
    f.write("\n")
print(f"{len(out)} images, {len(SIDES) * len(SIZES)} grids")
