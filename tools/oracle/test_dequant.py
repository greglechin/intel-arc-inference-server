"""The decoders of dequant.py that Mistral 5's weights read: every code by hand, the rounding against its definition."""
import pytest
import torch

from tools.oracle.dequant import fp8_decode, fp8_round, mxfp4_unpack


def test_mxfp4_every_code_and_scale():
    values = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]
    exponents = list(range(1, 253))   # above it a 6 leaves fp32
    # row e: byte i holds code i in the even column and code 15 - i in the odd one
    codes = torch.tensor([i | (15 - i) << 4 for i in range(16)], dtype=torch.uint8).expand(len(exponents), -1)
    got = mxfp4_unpack(codes, torch.tensor(exponents, dtype=torch.uint8)[:, None])
    for row, e in zip(got, exponents):
        want = torch.tensor([v for i in range(16) for v in (values[i], values[15 - i])], dtype=torch.float64) * 2.0 ** (e - 127)
        assert torch.equal(row.double(), want), e
        assert torch.equal(torch.signbit(row), torch.signbit(want)), e
    with pytest.raises(ValueError):
        mxfp4_unpack(codes[:1], torch.tensor([[255]], dtype=torch.uint8))


def nearest_e4m3(x: float) -> float:
    """Round to E4M3 from the format's own list of values: the nearest, a tie to the even mantissa."""
    grid = [(m / 8 * 2.0 ** -6, m) for m in range(8)] + [((1 + m / 8) * 2.0 ** e, m) for e in range(-6, 9) for m in range(8)]
    grid = [g for g in grid if g[0] <= 448]
    best = min(abs(abs(x) - v) for v, _ in grid)
    near = [(v, m) for v, m in grid if abs(abs(x) - v) == best]
    v = min(near, key=lambda g: g[1] & 1)[0]
    return -v if x < 0 else v


def test_fp8_round():
    g = torch.Generator().manual_seed(0)
    scale = torch.exp2(torch.randint(-12, 3, (6, 4), generator=g).float())
    unit = torch.randn(6, 4, 32, generator=g) * 100
    unit[0, 0, :8] = torch.tensor([448., -448., 432., 416., 1.0625, 1.1875, -1.0625, 0.])   # the ends, halfway cases
    unit[1, 0, :6] = torch.tensor([2.0 ** -10, 3 * 2.0 ** -10, 2.0 ** -9, 2.0 ** -6, 2.0 ** -11, -5 * 2.0 ** -10])   # subnormals
    unit[2, 0, :2] = torch.tensor([460., -500.])   # clamped
    weight = (unit * scale[..., None]).flatten(-2).to(torch.bfloat16)
    values, exponents = fp8_round(weight, scale)
    want = torch.tensor([nearest_e4m3(max(-448., min(448., float(v)))) for v in
                         (weight.float().view(6, 4, 32) / scale[..., None]).flatten()]).view(6, 4, 32)
    assert torch.equal(values.float().view(6, 4, 32), want)
    back = fp8_decode(values, exponents)
    assert torch.equal(back, (want * scale[..., None]).flatten(-2))
    assert torch.equal(back.to(torch.bfloat16).float(), back)
    with pytest.raises(ValueError):
        fp8_round(weight, scale * 3)
