#!/usr/bin/env bash
# One-time environment setup for running G-STAR on an sm_120 GPU (RTX 5090).
#
#   tools/sm120/setup.sh                # venv + dependencies
#   tools/sm120/setup.sh --download     # also fetch G-STAR-Flash-1.7B (~32 GB)
#   tools/sm120/setup.sh --download-pro # also fetch G-STAR-Pro-8B (~21 GB)
#
# The venv is created with --system-site-packages so it reuses the CUDA-enabled
# torch already installed for this Python (2.13 + CUDA 13 on a Blackwell-capable
# driver). Rebuilding torch inside the venv would need a matching CUDA wheel and
# is not faster: torch 2.13 already contains sm_120 kernels.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${VENV:-$ROOT/.venv-sm120}"
DOWNLOAD=0
DOWNLOAD_PRO=0
for arg in "$@"; do
    case "$arg" in
        --download) DOWNLOAD=1 ;;
        --download-pro) DOWNLOAD_PRO=1 ;;
        -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

pick_python() {
    for candidate in python3.12 /usr/bin/python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            "$candidate" - <<'PY' >/dev/null 2>&1 && { echo "$candidate"; return 0; }
import sys, torch
assert sys.version_info[:2] == (3, 12), sys.version
assert torch.cuda.is_available()
assert torch.cuda.get_device_capability() in {(12, 0), (12, 1)}, torch.cuda.get_device_capability()
PY
        fi
    done
    return 1
}

PYTHON_BIN="$(pick_python)" || {
    echo "error: no Python 3.12 interpreter with a CUDA-enabled torch that sees an sm_120 GPU." >&2
    echo "       install one first, e.g.:" >&2
    echo "         python3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cu130" >&2
    exit 1
}
echo "==> using $PYTHON_BIN"
"$PYTHON_BIN" - <<'PY'
import torch
print(f"    torch {torch.__version__} (CUDA {torch.version.cuda}) on "
      f"{torch.cuda.get_device_name(0)}, compute capability {torch.cuda.get_device_capability(0)}")
print(f"    sm_120 kernels compiled in: {'sm_120' in torch.cuda.get_arch_list()}")
PY

if [[ ! -x "$VENV/bin/python" ]]; then
    echo "==> creating $VENV (inherits the existing torch)"
    "$PYTHON_BIN" -m venv --system-site-packages "$VENV"
fi

echo "==> installing dependencies"
# transformers 4.57, not 5.x: gstar/vendor/model imports Qwen2RMSNorm from
# transformers.models.qwen2_5_vl.modeling_qwen2_5_vl, which 5.x no longer
# exports. `numpy` is deliberately unpinned: the 2.x build already installed is
# what torch 2.13 was built against, and 1.x breaks cv2.
"$VENV/bin/python" -m pip install --quiet --upgrade pip wheel packaging ninja
"$VENV/bin/python" -m pip install --quiet \
    "transformers==4.57.0" \
    "accelerate>=1.0,<2" \
    "diffusers==0.38.0" \
    "deepspeed==0.19.0" \
    einops json5 timm fire scipy tqdm \
    "safetensors>=0.4" "Pillow>=10" omegaconf pyyaml

# processor_omni.py imports torchaudio at module scope even though the t2i path
# only uses it for audio. --no-deps: its pinned torch version would pull a second
# torch into the venv; the API it needs is unchanged.
"$VENV/bin/python" -m pip install --quiet --no-deps torchaudio

# flash-attn is intentionally not installed: no public wheel carries sm_120
# kernels. tools/sm120/flash_attn.py is used instead (see run.sh).

if [[ "$DOWNLOAD" == "1" ]]; then
    echo "==> downloading G-STAR-Flash-1.7B + g8 refiner (~32 GB) to $ROOT/weights/gstar"
    mkdir -p "$ROOT/weights"
    HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV/bin/hf" download DAGroup-PKU/G-star \
        --include "gstar-flash-1.7b/*" "gstar-flash-1.7b-refiner/*" \
        --local-dir "$ROOT/weights/gstar"
fi

if [[ "$DOWNLOAD_PRO" == "1" ]]; then
    # Pro-8B (repo root, 18 GB) plus the three g16 visual exports:
    #   tokenizer/              3.25 GB, 1024 px, fits beside the model
    #   refiner/                21 GB, 52-step SR2x, 2048 px, max quality
    #   oneStep-SR2x_refiner/   21 GB, distilled 1-step SR2x, 2048 px
    echo "==> downloading G-STAR-Pro-8B + g16 exports (~64 GB) to $ROOT/weights/gstar-pro"
    mkdir -p "$ROOT/weights/gstar-pro"
    HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV/bin/hf" download DAGroup-PKU/G-star \
        --include "*.safetensors" "*.json" "*.txt" "*.py" \
                  "tokenizer/*" "refiner/*" "oneStep-SR2x_refiner/*" \
        --exclude "gstar-*/*" \
        --local-dir "$ROOT/weights/gstar-pro"
fi

echo
echo "==> verifying the environment"
PYTHONPATH="$ROOT/tools/sm120" "$VENV/bin/python" - <<'PY'
import torch, transformers
from gstar.vendor.model.modeling_omni import OmniForCausalLM          # noqa: F401
from gstar.vendor.generation.pipeline_image_head import GenerationImageHead  # noqa: F401
from gstar.vendor.refiner import modeling_unified_tokenizer            # noqa: F401
import flash_attn
print(f"    transformers {transformers.__version__}, torch {torch.__version__}")
print(f"    flash_attn -> {flash_attn.__version__} ({flash_attn.__file__})")
print("    model, generation pipeline and refiner all import")
PY

echo
echo "==> done. Generate an image with:"
echo "      tools/sm120/run.sh --prompt 'A golden retriever on a wooden floor' --seed 20260915"
