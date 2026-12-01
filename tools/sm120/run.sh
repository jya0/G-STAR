#!/usr/bin/env bash
# Run G-STAR-Flash-1.7B locally on an sm_120 GPU (RTX 5090 / 5080 / 5070 /
# RTX PRO 6000 Blackwell / DGX Spark).
#
# Why a wrapper is needed on Blackwell consumer cards
# ---------------------------------------------------
# 1. There is no published flash-attn wheel with sm_120 kernels, and building
#    one from source needs a matching nvcc. G-STAR imports `flash_attn` at
#    module scope, so the package must at least be importable.
#    tools/sm120/flash_attn.py provides an SDPA-backed implementation; it is put
#    on PYTHONPATH only for this GPU family. The t2i path never calls it (see
#    the docstring in that file).
# 2. Some checkpoint code needs transformers 4.x (`Qwen2RMSNorm` moved in 5.x),
#    while a Blackwell-capable torch is 2.13 / CUDA 13. The venv created by
#    tools/sm120/setup.sh inherits torch from the user site and pins
#    transformers 4.57.
# 3. `gstar/fast.py` enables its fused CUDA kernels only on compute capability
#    9.0, and only when the matching headers exist. On sm_120 every fast path
#    falls back on its own, so nothing here is disabled -- expect the reference
#    speed, not the H200 numbers.
#
# Usage
# -----
#   tools/sm120/setup.sh                       # once: venv + dependencies
#   tools/sm120/run.sh --prompt 'A red apple'  # generate
#   tools/sm120/run.sh --help                  # all inference.py flags
#
# Environment overrides:
#   GSTAR_FLASH_MODEL    model folder    (default weights/gstar/gstar-flash-1.7b)
#   GSTAR_FLASH_REFINER  refiner folder  (default weights/gstar/gstar-flash-1.7b-refiner)
#   PYTHON               interpreter     (default .venv-sm120/bin/python)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv-sm120/bin/python}"
MODEL="${GSTAR_FLASH_MODEL:-$ROOT/weights/gstar/gstar-flash-1.7b}"
REFINER="${GSTAR_FLASH_REFINER:-$ROOT/weights/gstar/gstar-flash-1.7b-refiner}"

if [[ ! -x "$PYTHON" ]]; then
    echo "error: $PYTHON not found -- run tools/sm120/setup.sh first" >&2
    exit 1
fi
for path in "$MODEL" "$REFINER"; do
    if [[ ! -f "$path/config.json" ]]; then
        echo "error: missing checkpoint files in $path" >&2
        echo "       download with: tools/sm120/setup.sh --download" >&2
        exit 1
    fi
done

# The SDPA flash-attn stand-in goes first on PYTHONPATH so it shadows any
# partial/incomplete install. Drop this line once a real sm_120 flash-attn
# build is available.
export PYTHONPATH="$ROOT/tools/sm120${PYTHONPATH:+:$PYTHONPATH}"

# Reproducibility / noise reduction, per docs/installation-and-usage.md.
export USE_TF=0
export TOKENIZERS_PARALLELISM=false
export OMNI_DISABLE_WAVELET_COLOR_FIX="${OMNI_DISABLE_WAVELET_COLOR_FIX:-1}"

# Keep the fast paths that matter and skip the ones sm_120 cannot use.
#
# The packaged refiner (gstar/vendor/refiner, selected by GSTAR_FAST_REFINER) is
# left ON: it is the hash-verified implementation with SDPA fallbacks. Turning it
# off would load the folder's own trust_remote_code instead, which needs the same
# dependencies and is no faster here.
#
# REFINER_ATTN=0 is required, not an optimisation. The refiner's Triton attention
# kernel is tiled for Hopper's 227 KB of shared memory: at the refiner's shape
# (S 17,408, H 18, D 256) it needs 147,456 bytes, while a consumer Blackwell SM
# (RTX 5090) offers 101,376. Leaving it on fails with
#   triton.runtime.errors.OutOfResources: out of resource: shared memory,
#   Required: 147456, Hardware limit: 101376
# The fallback is attention_forward_varlen -> SDPA, which is correct and uses
# torch's own flash kernel, so this costs little.
export GSTAR_FAST_REFINER_ATTN="${GSTAR_FAST_REFINER_ATTN:-0}"

# The fused CUDA kernels are gated on compute capability 9.0 and never build on
# sm_120, so those are already inert. The Triton kernel groups are NOT arch
# gated: they run a live equivalence check on first use and keep the reference op
# when it differs. On this GPU the RMSNorm check reports "reference ops kept", so
# they only cost first-run compile time.
export GSTAR_FAST_LM_KERNELS="${GSTAR_FAST_LM_KERNELS:-0}"
export GSTAR_FAST_REFINER_KERNELS="${GSTAR_FAST_REFINER_KERNELS:-0}"

# Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True. It was measured to
# turn a working 1024x1024 run (29.97 GB peak allocated / 32.45 GB reserved) into
# "CUDA driver error: device not ready" inside the VAE upsampler.

# 1024x1024 is the checkpoint's trained resolution. The g8 refiner returns 1024
# pixels for a 1024 image (fixed_sr_scale = 1), unlike the g16 SR2x refiners.
exec "$PYTHON" inference.py \
    --task t2i \
    --model "$MODEL" \
    --visual-tokenizer "$REFINER" \
    --prompt-mode sft \
    --height 1024 --width 1024 \
    --cfg 1.8 --top-k 4096 --top-p 0.75 --temperature 0.7 \
    "$@"
