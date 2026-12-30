"""nemochonk_facts.py on headers alone: a three-block pattern of the release's names, and what it refuses."""
import json
import struct

from tools.oracle import nemochonk_facts as F

PARAMS = {
    "dim": 256, "head_dim": 128, "hidden_dim": 512, "n_heads": 2, "n_kv_heads": 1, "vocab_size": 320,
    "hybrid_layer_pattern": "M-*EM", "dsa": {"n_heads": 2, "head_dim": 128},
    "moe": {"num_experts": 4, "expert_latent_dim": 64, "expert_hidden_dim": 128},
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 16, "conv_kernel_size": 4, "num_householder": 3},
    "mtp": {"n_layers": 1, "dsa": {"n_heads": 2, "head_dim": 128}}}


def write(path, tensors):
    head, at = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = F.SIZE[dtype]
        for s in shape:
            n *= s
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + n]}
        at += n
    raw = json.dumps(head).encode()
    path.mkdir()
    (path / "consolidated.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return F.headers(path), at


def test_three_blocks(tmp_path):
    assert F.blocks("M-*EM") == [("M-", 0, 1), ("*E", 2, 3), ("M", 4, None)]
    want = F.expected(PARAMS)
    # a mixture's tensors stand under its mixer's number, a dense feed-forward's under its own
    assert "layers.2.experts.3.w2.weight_scale" in want and "layers.2.ffn_norm.weight" in want
    assert "layers.1.ffn.ffn.w1.qscale_weight" in want and "layers.1.ffn_connection.reader.read_logit" in want
    assert not any(n.startswith("layers.3.") for n in want)
    assert "mtp_layers.0.experts.0.w1.weight" in want and "mtp_layers.0.shortcut_moe_reader.read_logit" not in want
    head, total = write(tmp_path / "a", want)
    assert F.layout_errors(PARAMS, head) == [] and sum(map(F.bytes_of, head.values())) == total
    # an expert: codes at half a byte and a scale byte for 32 columns
    assert sum(F.bytes_of(head[f"layers.2.experts.0.{t}"]) for t in
               ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")) == 2 * (128 * 64 // 2 + 128 * 64 // 32)
    assert F.cache_bytes(PARAMS) == {"kv": 256 + 8, "keys": 132, "mtp": 2 * 256 + 132}
    renamed = {("layers.0.attention.wx.weight" if n == "layers.0.attention.wq.weight" else n): t for n, t in want.items()}
    head, _ = write(tmp_path / "b", renamed)
    assert F.layout_errors(PARAMS, head) == ["missing layers.0.attention.wq.weight", "unknown layers.0.attention.wx.weight"]
    assert F.release_errors(PARAMS, head)
