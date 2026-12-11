"""The golden of loader::rtn_int4_g64 (src/loader/rtn.h): a small random bf16 linear and its round-to-nearest int4 g64
symmetric quantisation by the rule rtn.h states, computed here in torch, written as
tests/loader/rtn_int4_g64_golden.safetensors (w BF16 [N][K], qweight I32 [K/8][N], scales F16 [K/64][N]).
tests/loader/qwen4exp_repack_test.cc holds the C++ quantiser to it bit for bit.

Per output column n and group of 64 k:  s16 = f16(2 amax / 15) (fp32 math, round to nearest even),
q = clamp(round(w / f32(s16)) + 8, 0, 15) (ties to even), q = 8 where s16 = 0; packed k = 8r..8r+7 into word r, k = 8r
in the low nibble. The fixture holds an all-zero group, a group whose amax / s lands past 7.5 (q 16 clamped to 15,
-amax to 0), and one with f16-subnormal scales.

Run: python tools/oracle/rtn_int4_golden.py [out]   (torch and safetensors; the b70-oracle image has both)
"""
import sys

import torch
from safetensors.torch import save_file

K, N = 128, 16


def rtn_int4_g64(w: torch.Tensor):
    n, k = w.shape
    wf = w.float().reshape(n, k // 64, 64)
    amax = wf.abs().amax(-1)
    s16 = (2.0 * amax / 15.0).to(torch.float16)
    s = s16.float().unsqueeze(-1)
    q = torch.where(s > 0, torch.round(wf / torch.where(s > 0, s, torch.ones_like(s))) + 8, torch.full_like(wf, 8.0))
    q = q.clamp(0, 15).to(torch.int64).reshape(n, k).t()   # [K][N]
    r = q.reshape(k // 8, 8, n)
    packed = torch.zeros(k // 8, n, dtype=torch.int64)
    for i in range(8):
        packed |= r[:, i, :] << (4 * i)
    qweight = (packed - ((packed >> 31) << 32)).to(torch.int32)
    return qweight, s16.t().contiguous()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "tests/loader/rtn_int4_g64_golden.safetensors"
    g = torch.Generator().manual_seed(20261211)
    w = (torch.randn(N, K, generator=g) * 0.05).to(torch.bfloat16)
    w[3, 64:128] = 0                                     # an all-zero group: s16 = 0, q = 8
    w[5, 0:64] = torch.linspace(-1.5, 1.5, 64).to(torch.bfloat16)   # amax / s16 = 7.502: +amax -> 15, -amax -> 0
    w[9, 64:128] = (torch.randn(64, generator=g) * 1e-6).to(torch.bfloat16)   # f16-subnormal scale
    qweight, scales = rtn_int4_g64(w)
    save_file({"w": w.contiguous(), "qweight": qweight.contiguous(), "scales": scales}, out)
    print(f"{out}: w [{N}][{K}] bf16, qweight [{K // 8}][{N}], scales [{K // 64}][{N}]")


if __name__ == "__main__":
    main()
