#!/usr/bin/env bash
# Run G-STAR-Pro-8B on an sm_120 GPU (RTX 5090).
#
# Pro-8B cannot be paired with its published SR2x refiners on 32 GB:
#   model 17.95 GiB + refiner 21.42 GiB = 39.37 GiB  (card has 31.84)
# The repository also ships a compact g16 export, tokenizer/ (3.25 GiB), which
# decodes to 1024 px. Valid options:
#
#   GSTAR_PRO_REFINER=tokenizer  (default)   direct inference.py, 1024 px, ~36 s
#   GSTAR_PRO_REFINER=refiner                staged, 52-step SR2x, 2048 px  <- max quality
#   GSTAR_PRO_REFINER=one_step               staged, distilled 1-step SR2x, 2048 px
#
# All three are g16, which is what Pro-8B needs. Anything that does not fit
# beside the model goes through the staged runner: sampling completes, the
# language model is freed, then the visual export is loaded.
#
# Usage
#   tools/sm120/run_pro.sh --prompt 'A red apple on a wooden table'
#   GSTAR_PRO_REFINER=refiner tools/sm120/run_pro.sh --prompt '...' --output out_2048.png
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv-sm120/bin/python}"
MODEL="${GSTAR_PRO_MODEL:-$ROOT/weights/gstar-pro}"
PRO_ROOT="${GSTAR_PRO_ROOT:-$ROOT/weights/gstar-pro}"
REFINER="${GSTAR_PRO_REFINER:-tokenizer}"

if [[ ! -x "$PYTHON" ]]; then
    echo "error: $PYTHON not found -- run tools/sm120/setup.sh first" >&2
    exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
    echo "error: Pro-8B not found in $MODEL" >&2
    echo "       tools/sm120/setup.sh --download-pro" >&2
    exit 1
fi

# Repository root on PYTHONPATH as well as the shim directory: the staged entry
# point lives in tools/sm120, so its own directory would otherwise be the import
# root and `gstar` would not be found.
export PYTHONPATH="$ROOT/tools/sm120:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export USE_TF=0
export TOKENIZERS_PARALLELISM=false
export OMNI_DISABLE_WAVELET_COLOR_FIX="${OMNI_DISABLE_WAVELET_COLOR_FIX:-1}"

# Hardware limits of the RTX 5090 under this pipeline:
#  - the fused CUDA extensions are gated on compute capability 9.0, so they never
#    build on sm_120
#  - the refiner's Triton attention wants 147,456 B of shared memory; this card
#    allows 101,376 B, so it must be off
#  - do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: measured to
#    break the 1024x1024 VAE decode here
export GSTAR_FAST_LM_KERNELS="${GSTAR_FAST_LM_KERNELS:-0}"
export GSTAR_FAST_REFINER_ATTN="${GSTAR_FAST_REFINER_ATTN:-0}"
export GSTAR_FAST_REFINER_KERNELS="${GSTAR_FAST_REFINER_KERNELS:-0}"

# The compact g16 export fits beside the model, so sampling and decoding stay in
# one process and the model is only loaded once.
if [[ "$REFINER" == "tokenizer" ]]; then
    exec "$PYTHON" inference.py \
        --task t2i \
        --model "$MODEL" \
        --visual-tokenizer "$PRO_ROOT/tokenizer" \
        --prompt-mode pretrain \
        --height 1024 --width 1024 \
        --cfg 2.4 --top-k 4096 --top-p 0.75 --temperature 0.7 \
        "$@"
fi

# Anything else (notably refiner/ and oneStep-SR2x_refiner/, 21.42 GiB each)
# exceeds the card together with the model, so free the model between sampling
# and decoding.
exec "$PYTHON" tools/sm120/generate_pro_staged.py \
    --model "$MODEL" \
    --refiner "$REFINER" \
    --refiner-root "$PRO_ROOT" \
    --prompt-mode pretrain \
    --height 1024 --width 1024 \
    --cfg 2.4 --top-k 4096 --top-p 0.75 --temperature 0.7 \
    "$@"
