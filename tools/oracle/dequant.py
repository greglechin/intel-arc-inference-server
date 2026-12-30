#!/usr/bin/env python3
"""CPU decoders for GPTQ int4, Inkling's expert formats and Mistral 5's MXFP4 experts and FP8 linears.

dequant_gptq computes w = (q - 8) * scale with the product in fp32 and ONE
cast to bf16 - the same single-rounding path as common::f32_to_bf16 on the
C++ side, which is what makes the fixture bit-exact comparable.

Conventions (docs/02-formats.md, docs/03-models.md): qweight int32 [K/8, N], nibble i of word
(r, n) is k = r*8 + i (low nibble first); scales f16 [K/64, N]; symmetric,
zero point 8 (the checkpoint's v1 qzeros store 7 == zero-1; dropped).

Usage: dequant.py --write-fixture tests/golden/dequant_fixture.safetensors
"""
import argparse

import torch
from safetensors.torch import save_file


def dequant_gptq(qweight: torch.Tensor, scales: torch.Tensor, group_size: int = 64,
                 n_chunk: int = 0) -> torch.Tensor:
    """[K/8, N] int32 + [K/64, N] f16 -> [K, N] bf16, w = (q - 8) * scale.

    `n_chunk`, when > 0, splits the work into column blocks of that width. Output
    columns are INDEPENDENT here -- every element of column n reads only column n
    of qweight and scales -- so chunking is bit-identical, and `main()` asserts
    exactly that. It exists for one tensor: an int4 `lm_head` is [5120, 248320]
    and the unchunked path materialises five intermediates of that shape at
    fp32/int32, ~25 GB, on top of a state dict that is already ~47 GB.
    """
    assert qweight.dtype == torch.int32 and scales.dtype == torch.float16
    rows, n = qweight.shape
    k = rows * 8
    if n_chunk and n_chunk < n:
        out = torch.empty((k, n), dtype=torch.bfloat16)
        for a in range(0, n, n_chunk):
            b = min(a + n_chunk, n)
            out[:, a:b] = dequant_gptq(qweight[:, a:b].contiguous(),
                                       scales[:, a:b].contiguous(), group_size)
        return out
    shifts = torch.arange(8, dtype=torch.int32) * 4                     # [8]
    nibbles = (qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF      # [K/8, 8, N]
    q = nibbles.reshape(k, n)                                           # k = r*8 + i
    w32 = (q.to(torch.float32) - 8.0) * scales.to(torch.float32).repeat_interleave(group_size, dim=0)
    return w32.to(torch.bfloat16)


def nvfp4_to_f32(codes, scales, amax, denominator):
    """Release byte order, E4M3FN per 16 K values and one FP32 factor per expert."""
    raw_scales = scales.view(torch.uint8)
    if (raw_scales >= 127).any():
        raise ValueError("NVFP4 has a negative or NaN E4M3 scale")
    magnitudes = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                               -0., -.5, -1., -1.5, -2., -3., -4., -6.], device=codes.device)
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2).long()
    outer = amax.float() / denominator.float()
    if not (torch.isfinite(outer) & (outer > 0) & (denominator > 0)).all():
        raise ValueError("NVFP4 has an invalid amax or outer scale denominator")
    return (magnitudes[nibbles] * scales.float().repeat_interleave(16, dim=-1)
            * outer.reshape(outer.shape + (1,) * (nibbles.ndim - outer.ndim)))


def mxfp8_to_f32(values, scales):
    """E4M3FN weights and stored per-row E8M0 scale bytes."""
    if ((values.view(torch.uint8) & 127) == 127).any():
        raise ValueError("MXFP8 has an E4M3 NaN weight")
    if (scales == 255).any():
        raise ValueError("MXFP8 has an E8M0 NaN scale")
    return torch.ldexp(values.float(), (scales.int() - 127).repeat_interleave(32, dim=-1))


E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)
_E2M1_PAIRS = torch.tensor([[E2M1[b & 15], E2M1[b >> 4]] for b in range(256)])   # a byte's two values


def mxfp4_unpack(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """MXFP4: E2M1 codes, two a byte with the even column in the low nibble (bit 3 the sign), and one E8M0 exponent
    byte e for 32 columns of a row, 2^(e - 127): uint8 [.., K/2] and uint8 [.., K/32] -> fp32 [.., K], exact."""
    if (scales == 255).any():
        raise ValueError("MXFP4 has an E8M0 NaN scale")
    pairs = _E2M1_PAIRS.to(codes.device).index_select(0, codes.reshape(-1).int()).view(*scales.shape, 32)
    return torch.ldexp(pairs, scales.int()[..., None] - 127).flatten(-2)


def fp8_round(weight: torch.Tensor, qscale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An FP8 linear as it is served, from the bf16 weight [N, K] and the fp32 power-of-two scales [N, K/32] the file
    holds: weight / scale clamped to +-448 and rounded to E4M3 (nearest, ties to even) -> (E4M3 [N, K], the scales'
    E8M0 exponent bytes [N, K/32])."""
    exponent = (qscale.view(torch.int32) >> 23) & 0xFF
    if not torch.equal(torch.ldexp(torch.ones_like(qscale), exponent - 127), qscale):
        raise ValueError("an FP8 block scale is no positive power of two")
    q = weight.float().unflatten(-1, (qscale.shape[-1], -1)) / qscale[..., None]
    return q.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).flatten(-2), exponent.to(torch.uint8)


def fp8_decode(values: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    """fp8_round's pair -> fp32, exact (in bf16 too)."""
    return mxfp8_to_f32(values, exponents)


def dequant_fractional_q4(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor,
                          group_size: int = 256) -> torch.Tensor:
    """Muse Glimmer 1.5 fractional_q4: uint8 [N, K/2] + f16 [N, K/gs] scale/offset -> bf16 [N, K].

    Low nibble is the even column, high nibble is the odd column; w = bf16((q + offset) * scale)
    computed in fp32 with one round-to-nearest-even cast to bf16 (src/common/fq4.h).
    """
    assert packed.dtype == torch.uint8 and scale.dtype == torch.float16 and offset.dtype == torch.float16
    q = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
    N, K = q.shape
    w = (q.float().view(N, K // group_size, group_size) + offset.float()[..., None]) * scale.float()[..., None]
    return w.view(N, K).to(torch.bfloat16)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-fixture", required=True)
    args = ap.parse_args()
    torch.manual_seed(1234)
    K, N = 128, 32
    qweight = torch.randint(-(2**31), 2**31 - 1, (K // 8, N), dtype=torch.int64).to(torch.int32)
    scales = (torch.rand(K // 64, N, dtype=torch.float32) * 0.06 + 0.02).to(torch.float16)
    fx = {"qweight": qweight, "scales": scales, "dequant": dequant_gptq(qweight, scales)}
    # The chunked path is the same function, so prove it on the fixture's own
    # bits rather than trusting the argument that columns are independent. Two
    # widths, one of which does not divide N, so the ragged tail is covered.
    for w in (16, 12):
        chunked = dequant_gptq(qweight, scales, n_chunk=w)
        assert torch.equal(chunked, fx["dequant"]), f"n_chunk={w} is not bit-identical"
    print(f"chunked dequant bit-identical at n_chunk 16 and 12 over N={N}")
    save_file(fx, args.write_fixture)
    print(f"wrote {args.write_fixture}: qweight {tuple(qweight.shape)}, "
          f"scales {tuple(scales.shape)}, dequant {tuple(fx['dequant'].shape)}")


if __name__ == "__main__":
    main()
