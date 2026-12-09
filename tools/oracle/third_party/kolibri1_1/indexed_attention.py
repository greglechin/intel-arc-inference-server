# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the b70-inference-server authors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing permissions and limitations under the
# License.
#
# Source of the semantics: Aleph Alpha's vLLM plugin `aleph-alpha-inference` 3.0.0
# (https://github.com/Aleph-Alpha/aleph-alpha-inference, Apache-2.0, Copyright 2026 Aleph Alpha GmbH):
# the CUDA serving path of the sparse layers (`kernels/serving_compressed.py`, `summary_cache.py`,
# `decode_pack.py`, `decode_selection.py`, `nvfp4_attention.py`) as its own torch references state it
# (`tests/kernels/test_fp4_cache.py` rounded_nvfp4, `test_summary_policies.py` reference_pack,
# `test_mma_routing_scan.py` _scores / _pool_reference / _summary_reference and the selection asserts
# of test_compressed_layer_routes_from_exact_scores). Plain torch, no transformers: the port
# (modeling_kolibri1_1.py) and the layer-streamed reference (tools/oracle/kolibri_ref.py) both call it.
"""The sparse ("indexed") attention of Bienenelfe 1.1, per query row, in plain torch.

  K/V        every sparse layer's K (after k_norm, no positional encoding) and V are stored as NVFP4:
             per head, blocks of 16 values along head_dim, scale = E4M3(max(amax / 6, 2^-9)), values
             E2M1 rounded to nearest even (clamped to +-6). Attention reads them dequantised (exact in
             bf16) with the bf16 query, scale head_dim^-0.5 (`nvfp4_round`).
  routing    query: the `index_num_heads` query heads of K/V head 0 (after q_norm), NVFP4-rounded the
             same way. Key: K/V head 0's NVFP4 key. Score of a key: sum over those heads of
             relu(q_h . k), times head_dim^-0.5 / heads, in fp32 (`routing_scores`).
  pool       an index layer, per query row whose causal context hi exceeds `index_pool_size`: the
             block summaries (per `index_compression` tokens, the fp32 mean of K/V head 0's bf16 keys,
             NVFP4-rounded) of the COMPLETE blocks ((b + 1) * C <= hi) are scored and the
             pool_size / C best kept (ties to the lower block); the pool is their tokens. Rows with
             hi <= pool_size have the identity pool (every token). Other sparse layers reuse the pool of
             the last index layer before them for the same row (`select`, `source=False`).
  selection  hi <= topk + local + sinks: the row attends its whole causal context. Else it attends the
             `index_topk` best pool tokens among those in [sinks, hi - local) (ties to the lower token),
             plus the last `local` tokens [hi - local, hi) and the first `sinks` tokens [0, sinks).

`hi` is the number of keys the row may see (its causal length): keys 0..hi-1 of the key tensor.
"""

import torch

E2M1_MAX = 6.0
SCALE_MIN = 2.0 ** -9          # decode_pack.py: max(peak / 6, 0.001953125)
BLOCK = 16                     # NVFP4 values per E4M3 scale
ROW_CHUNK = 512                # query rows scored at a time (bounds the [rows, keys] score scratch)


def nvfp4_round(x: torch.Tensor) -> torch.Tensor:
    """NVFP4 round trip along the last dimension (a multiple of 16), in x's dtype. The plugin's
    rounded_nvfp4: E4M3 block scales of amax / 6 (floored at 2^-9), the fp32 quotient rounded to the
    E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} nearest-even. Every result is exact in bf16."""
    shape = x.shape
    b = x.float().reshape(*shape[:-1], shape[-1] // BLOCK, BLOCK)
    s = (b.abs().amax(-1, keepdim=True) / E2M1_MAX).clamp_min(SCALE_MIN).to(torch.float8_e4m3fn).float()
    n = (b / s).clamp(-E2M1_MAX, E2M1_MAX)
    m = n.abs()
    step = torch.where(m < 2, 0.5, torch.where(m < 4, 1.0, 2.0))
    r = torch.copysign(torch.round(m / step) * step, n)
    return (r * s).reshape(shape).to(x.dtype)


def routing_scores(q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """q [G, Tq, d] fp32 (NVFP4-rounded routing heads), keys [Tk, d] fp32 -> [Tq, Tk] fp32:
    sum_h relu(q_h . k) * d^-0.5 / G."""
    G, _, d = q.shape
    return torch.relu(q @ keys.t()).sum(0) * (d ** -0.5 / G)


def summaries(k0: torch.Tensor, block: int) -> torch.Tensor:
    """k0 [Tk, d] (K/V head 0's bf16 keys) -> [Tk // block, d] fp32: each complete block's fp32 mean,
    NVFP4-rounded (summary_cache.cu, test_summary_policies.reference_pack)."""
    n = k0.shape[0] // block
    means = k0[: n * block].float().reshape(n, block, -1).sum(1) / block
    return nvfp4_round(means)


def _top(scores: torch.Tensor, k: int) -> torch.Tensor:
    """[rows, n] -> bool [rows, n]: the k largest of each row, ties to the lower index (a stable
    descending sort; -inf entries are never ranked, and every row has at least k others)."""
    idx = torch.sort(scores, dim=-1, descending=True, stable=True).indices[:, :k]
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, idx, True)


def select(q: torch.Tensor, k0q: torch.Tensor, k0: torch.Tensor, hi: torch.Tensor, cfg, pool=None,
           source: bool = True):
    """The keys each query row attends.

    q [G, Tq, d] fp32 NVFP4-rounded routing heads; k0q [Tk, d] fp32 NVFP4-rounded keys of K/V head 0;
    k0 [Tk, d] those keys before rounding (for the block summaries); hi [Tq] int64, the causal length
    of each row (keys 0..hi-1). cfg carries index_topk, index_pool_size, index_compression,
    index_num_local_tokens, index_num_sink_tokens. source: an index layer (selects the pool); else
    `pool` is the index layer's result for the same rows.

    Returns (visible [Tq, Tk] bool, pool): pool is None when every row has the identity pool
    (hi <= index_pool_size), else [Tq, Tk] bool."""
    Tq, Tk = q.shape[1], k0q.shape[0]
    topk, P, C = cfg.index_topk, cfg.index_pool_size, cfg.index_compression
    L, S = cfg.index_num_local_tokens, cfg.index_num_sink_tokens
    dev = k0q.device
    tok = torch.arange(Tk, device=dev)
    hi = hi.to(dev)
    vis = tok[None, :] < hi[:, None]
    if source:
        pool = None
        far = torch.nonzero(hi > P).flatten()
        if far.numel():
            pool = torch.ones(Tq, Tk, dtype=torch.bool, device=dev)
            summ = summaries(k0, C)
            nb = summ.shape[0]
            blk = torch.arange(nb, device=dev)
            for a in range(0, far.numel(), ROW_CHUNK):
                rows = far[a:a + ROW_CHUNK]
                bs = routing_scores(q[:, rows], summ)
                bs = torch.where((blk[None, :] + 1) * C <= hi[rows, None], bs, -torch.inf)
                keep = _top(bs, P // C)
                p = torch.zeros(rows.numel(), Tk, dtype=torch.bool, device=dev)
                p[:, : nb * C] = keep.repeat_interleave(C, dim=1)
                pool[rows] = p
    long_rows = torch.nonzero(hi > topk + L + S).flatten()
    for a in range(0, long_rows.numel(), ROW_CHUNK):
        rows = long_rows[a:a + ROW_CHUNK]
        h = hi[rows, None]
        ranked = (tok[None, :] >= S) & (tok[None, :] < h - L)
        if pool is not None:
            ranked = ranked & pool[rows]
        sc = torch.where(ranked, routing_scores(q[:, rows], k0q), -torch.inf)
        vis[rows] = _top(sc, topk) | ((tok[None, :] >= h - L) & (tok[None, :] < h)) | (tok[None, :] < S)
    return vis, pool
