#!/usr/bin/env bash
# One command: Bienenelfe 1.1 (Aleph-Alpha/Bienenelfe-1.1, block-scaled FP8) -> bf16 -> int4 g64 symmetric
# AutoRound, GPTQ export, German-first calibration. Kolibri-1's recipe (tools/quantize_kolibri1.sh, which this
# runs with KOLIBRI_VARIANT=bienenelfe11) with one stage in front:
#
#   tools/quantize_bienenelfe11.sh [--only STAGE | --from STAGE] [--dry-run] [--list]
#
#   bf16      the FP8 release dequantised: w = fp8 x weight_scale_inv per 128 x 128 block, rounded once to
#             bf16; modules_to_not_convert (lm_head, attention, routers) copied as they are; the rounding
#             measured against the exact product (dequant_fp8.json)        tools/quantize/kolibri/dequant_fp8.py
#   calib, coverage, rtn, tune, eval, check, card    as tools/quantize_kolibri1.sh, on the bf16 snapshot, with:
#             - generation by vLLM + aleph-alpha-inference on the FP8 release, tensor parallel 1 (its sparse
#               layers run at no other size; one H100 / H200 / B200 holds the 77.5 GB release), sampling
#               top-p 0.99 (its generation_config.json)
#             - the dense MLPs of layers 0 and 1 kept bf16 beside the router and norms; the sparse layers
#               have no weights of their own to keep (they route with the attention's own q and k)
#             - coverage over the 48 MoE layers; Kolibri-1's KL bars (none are published for 1.1)
#             - the export's config.json keeping every key of the source's (index_*, kv_source_layers,
#               mlp_only_*), the port's files beside it (tools/oracle/third_party/kolibri1_1 + kolibri1)
#
# Overridables (environment) - tools/quantize_kolibri1.sh's, with these defaults:
#   FP8       the release: HF id or snapshot dir             (Aleph-Alpha/Bienenelfe-1.1)
#   OUT       work + output directory                        ($HOME/models/bienenelfe11-w4g64)
#   MODEL     where the bf16 stage writes the bf16 snapshot, which every later stage reads
#                                                            ($OUT/Bienenelfe-1.1-BF16, ~155 GB)
#   NSAMPLES  512 base calibration rows (Kolibri-1: 1024)
#   TP        must stay 1 (vLLM generation)
#   VENVPY    as Kolibri-1's, with transformers 5.27 or later (the ports' `cache` argument)
#   GEN_PY    vLLM with aleph-alpha-inference 3.0.0 (an SM90 / SM100 GPU)
set -euo pipefail
case "${1:-}" in -h|--help) sed -n '2,28p' "$0"; exit 0 ;; esac
[ "${TP:-1}" = 1 ] || { echo "quantize_bienenelfe11: TP=$TP - the plugin serves Bienenelfe 1.1 at tensor parallel 1 only" >&2; exit 2; }
KOLIBRI_VARIANT=bienenelfe11 exec "$(dirname "${BASH_SOURCE[0]}")/quantize_kolibri1.sh" "$@"
