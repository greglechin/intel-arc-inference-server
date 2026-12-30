import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step_budget  # noqa: E402
from step_budget import draft, draft_bytes, launch_bytes, prompt_work, use_model  # noqa: E402

RING_KV = 2048 * 2 * 128 * 2 * 2   # one request's ring at 2 kv heads: K and V, bf16
PART = "drafter_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS8"
REDUCE = "drafter_attn_M32_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS"
PARTIALS = 16 * (2048 // 64) * 32 * (128 + 2) * 4   # q heads x ring blocks x rows x {m, l, acc}, fp32


class Int3ExpertBytesTest(unittest.TestCase):
    def test_an_x3_layer_reads_int3_routed_experts_and_an_int4_shared_one(self):
        use_model("flash-next")
        h, i = 2560, 640
        rows = 8 * h * 2 + 8 * 11 * i * 2   # x in, the SwiGLU rows of ten routed experts and the shared one out
        g, b4 = launch_bytes("experts_step_table_gate_up", "experts_step_table_gate_up_M8", 8, True, 41)
        _, b3 = launch_bytes("experts_step_table_gate_up", "experts_step_table_gate_up_M8_X3", 8, True, 41)
        self.assertEqual(g, "MoE (routed + shared)")
        int4 = h * 2 * i / 2 + h / 128 * 2 * i * 2
        self.assertEqual(b4, 42 * int4 + rows)
        self.assertEqual(b3, 41 * (h * 2 * i * 3 / 8 + h / 64 * 2 * i * 2) + int4 + rows + 8 * h * 2)   # x rotated too
        self.assertEqual(launch_bytes("experts_rotate_int3_x", "experts_rotate_int3_x_H2560", 8, True, 41)[0], "MoE (routed + shared)")

    def test_the_prompt_pass_reads_int3_experts_at_their_bytes(self):
        e4 = prompt_work("flash-next", 4096, 1024, True, False)["experts"]
        e3 = prompt_work("flash-next", 4096, 1024, True, False, routed_bits=3)["experts"]
        self.assertEqual(sum(e3.flops().values()), sum(e4.flops().values()))
        gate_up = lambda w: w.kinds[0][1]["bytes"]   # int3: the routed weights, and x's rows gathered a routed expert
        self.assertEqual(gate_up(e4) - gate_up(e3), 4 * 48 * 512 * 0.125 * 2 * 2560 * 320 - 4096 * 48 * 10 * 2560 * 2)


class PromptBytesTest(unittest.TestCase):
    ARGS = argparse.Namespace(gbs=600.0, link_gbs=9.6, host_gbs=12.0, cache_gbs=3000.0)
    PEAK = {"bf16": 183.5e12, "int8": 367e12}

    def test_one_card_s_fold_reads_every_expert_row_of_a_token(self):
        h, hc = 2048, 4 * 2048 * 2   # a bf16 row, the four streams'
        mixer, moe = 3 * hc + h * 2, 3 * hc + 9 * h * 2   # H in and out, the normed row, the block's rows
        act = 2 * 40 * 256 * 5
        w = prompt_work("qwen4-35b-a3b", 4096, 4096, False, True)["HC combine + norm"]
        self.assertEqual(w.bytes(), 4096 * (42 * mixer + 38 * moe + act))
        # two cards: half of the rows each, the experts' sum as the cards' two halves
        w = prompt_work("qwen4-35b-a3b", 4096, 4096, True, True)["HC combine + norm"]
        self.assertEqual(w.bytes(), 2048 * (42 * mixer + 38 * (mixer + h * 2) + act) + 2048 * 40 * h * 2)

    def test_an_expert_down_writes_a_row_for_each_of_a_token_s_top_k(self):
        w = prompt_work("qwen4-35b-a3b", 4096, 4096, False, True)["experts"]
        rows = 4096 * 40 * 8 * (512 * 17 / 16 + 2048 * 2)   # the SwiGLU rows int8 with their scales, y bf16
        self.assertEqual(w.kinds[1][1]["bytes"], 40 * 256 * 0.53125 * 2048 * 512 + rows)

    def test_the_embedding_and_the_n_gram_rows_come_over_the_host_link(self):
        fl, _, card = prompt_work("qwen4-35b-a3b", 4096, 4096, False, False)["host tables (embed, n-gram)"].floor(
            self.ARGS, self.PEAK)
        self.assertAlmostEqual(fl.ms(), 4096 * (2048 * 2 + 2048 + 32) / 12e6)
        self.assertEqual(fl.bound(), "host")
        self.assertLess(card, fl.ms())

    def test_a_group_s_floor_adds_its_launches_bounds(self):
        w = step_budget.Work()
        w.kinds = [({"bf16": 183.5e9}, dict(bytes=0.0)), ({}, dict(bytes=6e8))]   # 1 ms of compute, then 1 ms of bytes
        fl, compute, card = w.floor(self.ARGS, self.PEAK)
        self.assertAlmostEqual(fl.ms(), 2.0)
        self.assertEqual((round(compute, 6), round(card, 6)), (1.0, 1.0))


class SeveralRequestsBytesTest(unittest.TestCase):
    def tearDown(self):
        step_budget.REQUESTS = 0

    def test_each_request_reads_its_own_kv_and_state(self):
        use_model("qwen3.8-27b")
        attn = ("attention_rows", "attention_rows_M8_T8_Q12KV2_ROWS_PG2048", 16, True, 0)
        gdn = ("delta_step", "delta_step_rows_defer_M8_W32_GK8V24", 16, True, 0)
        kv, state = 2048 * 2 * 256 * 2 * 2, 24 * 128 * 128 * 4 * 2
        for call, one in ((attn, kv), (gdn, state)):
            step_budget.REQUESTS = 2
            two = launch_bytes(*call)[1]
            step_budget.REQUESTS = 4
            self.assertEqual(launch_bytes(*call)[1] - two, 2 * one)


class ExchangeFloorTest(unittest.TestCase):
    def table(self, send):
        prof = (f"launch 8-row    15.000 us  d0 L0 cards_step_send {send}\n"
                "launch 8-row    20.000 us  d0 L0 linear_rows linear_rows_M8_K5120_N8704\n")
        with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False) as f:
            f.write(prof)
        out = io.StringIO()
        try:
            with mock.patch.object(sys, "argv", ["step_budget.py", f.name, "--model", "qwen3.8-27b", "--rows", "8",
                                                 "--experts", "0", "--link-gbs", "8", "--cross-us", "5"]), \
                    contextlib.redirect_stdout(out):
                step_budget.main()
        finally:
            os.unlink(f.name)
        return next(l for l in out.getvalue().splitlines() if l.startswith("| tp exchange"))

    def test_a_send_crosses_its_rows_at_the_wire_s_width(self):
        # 8 rows of 5120 columns: 81,920 B as bf16, 163,840 B as fp32, at 8 GB/s, plus the crossing's 5 us
        self.assertIn("| 0.015 |", self.table("cards_step_M8_K5120_G20_S4_F_BF16"))
        self.assertIn("| 0.025 |", self.table("cards_step_M8_K5120_G20_S4_F"))


    def test_a_launch_smaller_than_an_empty_one_is_bound_by_launches(self):
        use_model("qwen3.8-27b")
        fl = step_budget.Floor()
        fl.add(launches=0.00045, bytes=launch_bytes("residual_step_norm", "residual_step_norm_M1_K5120", 1, False, 0)[1] / 6e8)
        self.assertEqual(fl.bound(), "launches")


class DraftAttnBytesTest(unittest.TestCase):
    def test_part_reads_a_ring_a_request_and_writes_the_partials(self):
        g, b = draft_bytes("drafter_attn_part", PART, 8)
        self.assertEqual(g, "attention + reduce")
        self.assertEqual(b, 8 * RING_KV + 32 * (16 + 2 * 2) * 128 * 4 + PARTIALS)
        # three requests in the same list read three rings
        self.assertEqual(draft_bytes("drafter_attn_part", PART, 3)[1] - draft_bytes("drafter_attn_part", PART, 8)[1],
                         -5 * RING_KV)

    def test_rings_without_a_request_count(self):
        seqs4 = "drafter_attn_M16_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS"
        m64 = "drafter_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS"   # SEQS 8 behind a _SEQS name
        ring = "drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk"
        rest = lambda m: m * 20 * 128 * 4 + 16 * 32 * m * 130 * 4
        self.assertEqual(draft_bytes("drafter_attn_part", seqs4)[1], 4 * RING_KV + rest(16))
        self.assertEqual(draft_bytes("drafter_attn_part", m64)[1], 8 * RING_KV + rest(64))
        seqs16 = "drafter_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_SEQS16"
        self.assertEqual(draft_bytes("drafter_attn_part", seqs16)[1], 16 * RING_KV + rest(64))
        self.assertEqual(draft_bytes("drafter_attn_part", ring)[1], RING_KV + rest(8))

    def test_reduce_reads_the_partials(self):
        self.assertEqual(draft_bytes("drafter_attn_reduce", REDUCE, 8)[1], 32 * 16 * 128 * 4 * 2 + PARTIALS)

    def test_a_recorded_list_drafts_for_the_requests_given(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(f"# a list of 8 requests\nlaunch {PART} drafter_attn_part 16x32x8 50.000 0.000\n"
                    f"launch {REDUCE} drafter_attn_reduce 16x32x1 10.000 2.000\n")
        try:
            a = argparse.Namespace(profile=f.name, gbs=600.0, cross_us=0.0, link_gbs=1.0, launch_us=1.0, requests=8)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                draft(a)
        finally:
            os.unlink(f.name)
        mb = (draft_bytes("drafter_attn_part", PART, 8)[1] + draft_bytes("drafter_attn_reduce", REDUCE, 8)[1]) / 1e6
        self.assertIn(f"| attention + reduce | 2 | {mb:.1f} |", out.getvalue())


class WalkTest(unittest.TestCase):
    """Inkling 2 Mini's and Muse Glimmer 1.5's launches take their group from their place in the walk."""

    def table(self, model, launches):
        text = "".join(f"launch 1-row {us} us d0 {rest}\n" for us, rest in launches)
        with tempfile.NamedTemporaryFile("w", suffix=".out", delete=False) as f:
            f.write(text)
        out = io.StringIO()
        try:
            with mock.patch.object(sys, "argv", ["step_budget.py", f.name, "--model", model]), \
                    contextlib.redirect_stdout(out):
                step_budget.main()
        finally:
            os.unlink(f.name)
        return {l.split(" | ")[0].strip("| "): l.split(" | ")[1] for l in out.getvalue().splitlines() if l.startswith("| ")}

    def test_inkling_s_controllers_belong_to_the_half_they_open(self):
        stages = step_budget.ink_stages([(1, 1.0, "0", "L7", e, v) for e, v in (
            ("linear_step_bf16", "linear_step_bf16_M1_K64_N2304"), ("linear_rows_int8", "linear_rows_int8_M1_K2304_N3072_QKV1024"),
            ("attention_step_window", "attention_step_window_M1_T32_W1024"), ("linear_rows_int8", "linear_rows_int8_M1_K3072_N2304"),
            ("linear_step_bf16", "linear_step_bf16_M1_K64_N2304"), ("experts_step_fp4_down", "experts_step_fp4_M1"),
            ("linear_step_bf16", "linear_step_bf16_M1_K64_N2304"))])
        self.assertEqual(stages, ["controller qkv linear_step_bf16", "qkv linear_rows_int8", "attention window attention_step_window",
                                  "o_proj linear_rows_int8", "controller experts linear_step_bf16", "experts experts_step_fp4_down",
                                  "controller qkv linear_step_bf16"])

    def test_muse_s_four_linears_a_layer_and_its_head(self):
        fq4 = "linear_rows_int4_offset linear_rows_int4_offset_M8"
        rows = self.table("muse-glimmer-1.5", [
            (1.0, "-- residual_step_fp32_embed residual_step_fp32_M1_W2048_R8192"), (2.0, f"L0 {fq4}"), (2.0, f"L0 {fq4}"), (2.0, f"L0 {fq4}"),
            (1.0, "L0 residual_step_fp32_swiglu_quant_sg residual_step_fp32_M1_W2048_R8192"), (2.0, f"L0 {fq4}"), (2.0, f"-- {fq4}")])
        for g in ("linears q|k|v|g", "linears o_proj", "linears gate|up", "linears down", "head"):
            self.assertEqual(rows[g], "1", g)
        self.assertNotIn("other", rows)


if __name__ == "__main__":
    unittest.main()
