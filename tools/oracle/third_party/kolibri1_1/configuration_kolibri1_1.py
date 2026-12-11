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
# `aleph_alpha_inference/config.py` (`Kolibri1_1Config`, model_type "kolibri1_1", the old name of
# Bienenelfe 1.1) and `aleph_alpha_inference/kernels/sparse_layout.py` (`SparseCheckpointLayout`, the
# sparse keys and their consistency rules). A standalone transformers (5.x) config written for
# b70-inference-server.
"""Bienenelfe 1.1 (model_type `kolibri1_1`) configuration (transformers 5.x, trust_remote_code)."""

from huggingface_hub.dataclasses import strict

from .configuration_kolibri1 import Kolibri1Config

SPARSE_LAYER_TYPES = ("indexed_attention", "full_attention")


@strict
class Kolibri1_1Config(Kolibri1Config):  # noqa: N801
    r"""Bienenelfe 1.1: Kolibri 1 (`Kolibri1Config`) with a dense prefix, sparse attention in the
    non-sliding layers and K/V shared between them. Field names follow the checkpoint's `config.json`
    (`Aleph-Alpha/Bienenelfe-1.1`). Layer indices start at 0.

    mlp_only_layers (`list[int]`): layers with a dense SwiGLU MLP of `mlp_only_intermediate_size`
        instead of the MoE block (no router, no experts).
    layer_types: "sliding_attention" as in Kolibri 1; "indexed_attention" (and "full_attention", which
        the plugin treats the same) a sparse layer: no window, no positional encoding, each query
        attends the keys it selects plus the local window and the sink tokens.
    index_layers (`list[int]`): the sparse layers that select a token pool from the block summaries of
        the whole context; the other sparse layers select from the pool of the last index layer before
        them.
    kv_source_layers (`list[int]`): per layer, the layer whose K/V it reads (itself for an owner).
    index_topk: keys a query selects; index_pool_size: tokens in an index layer's pool;
    index_compression: tokens per block summary; index_num_local_tokens / index_num_sink_tokens: the
    last / first tokens every query attends; index_num_heads: the query heads that score keys (those of
    K/V head 0); kv_cache_qat: the sparse layers were trained on NVFP4 K/V (and serve on it).
    """

    model_type = "kolibri1_1"

    mlp_only_layers: list[int] | None = None
    mlp_only_intermediate_size: int | None = None
    index_layers: list[int] | None = None
    kv_source_layers: list[int] | None = None
    index_topk: int = 2048
    index_pool_size: int = 16384
    index_compression: int = 16
    index_num_local_tokens: int = 128
    index_num_sink_tokens: int = 8
    index_num_heads: int = 12
    kv_cache_qat: bool = True

    def __post_init__(self, **kwargs):
        if self.mlp_only_layers is None:
            self.mlp_only_layers = []
        if self.layer_types is None:
            self.layer_types = ["indexed_attention" if (i + 1) % 5 == 0 else "sliding_attention"
                                for i in range(self.num_hidden_layers)]
        if self.index_layers is None:
            self.index_layers = [i for i, t in enumerate(self.layer_types) if t in SPARSE_LAYER_TYPES][:1]
        if self.kv_source_layers is None:
            self.kv_source_layers = list(range(self.num_hidden_layers))
        super().__post_init__(**kwargs)

    def is_sparse(self, i: int) -> bool:
        return self.layer_types[i] in SPARSE_LAYER_TYPES

    def validate_layer_type(self):
        """transformers' own check knows no "indexed_attention"; validate_architecture checks the types."""

    def validate_architecture(self):
        n = self.num_hidden_layers
        if len(self.layer_types) != n:
            raise ValueError(f"layer_types has {len(self.layer_types)} entries for {n} layers")
        bad = set(self.layer_types) - {"sliding_attention", *SPARSE_LAYER_TYPES}
        if bad:
            raise ValueError(f"layer_types: unknown {sorted(bad)}")
        if "sliding_attention" in self.layer_types and not (self.sliding_window and self.sliding_window > 0):
            raise ValueError("sliding layers need a positive sliding_window (and use_sliding_window true)")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads % num_key_value_heads != 0")
        if self.hidden_act != "silu" or self.attention_bias or self.norm_topk_prob:
            raise ValueError("Bienenelfe 1.1 has SiLU MLPs, no attention bias and unrenormalised routing weights")
        if self.mlp_only_layers and not self.mlp_only_intermediate_size:
            raise ValueError("mlp_only_layers needs mlp_only_intermediate_size")
        sparse = [i for i in range(n) if self.is_sparse(i)]
        # sparse_layout.py: index_num_heads are the query heads of K/V head 0
        if self.index_num_heads != self.num_attention_heads // self.num_key_value_heads:
            raise ValueError(f"index_num_heads {self.index_num_heads}: the query heads of K/V head 0 are "
                             f"{self.num_attention_heads // self.num_key_value_heads}")
        # vllm_model.py: index layers ascending, sparse, the first one the first sparse layer
        if sparse and (not self.index_layers or sorted(set(self.index_layers)) != list(self.index_layers)
                       or not set(self.index_layers) <= set(sparse) or self.index_layers[0] != sparse[0]):
            raise ValueError(f"index_layers {self.index_layers}: ascending sparse layers starting at the first "
                             f"sparse layer {sparse[:1]}")
        if len(self.kv_source_layers) != n:
            raise ValueError(f"kv_source_layers has {len(self.kv_source_layers)} entries for {n} layers")
        for i, s in enumerate(self.kv_source_layers):
            if s == i:
                continue
            # a consumer is a sparse layer reading an earlier sparse layer that owns its K/V
            if not (self.is_sparse(i) and s < i and self.is_sparse(s) and self.kv_source_layers[s] == s):
                raise ValueError(f"kv_source_layers[{i}] = {s}: only a sparse layer reads the K/V of an earlier "
                                 "sparse layer that owns its own")
        if self.index_compression <= 0 or self.index_pool_size % self.index_compression:
            raise ValueError("index_pool_size must be whole blocks of index_compression tokens")
        if not self.kv_cache_qat:
            raise ValueError("kv_cache_qat false: the sparse layers serve NVFP4 K/V only")


__all__ = ["Kolibri1_1Config"]
