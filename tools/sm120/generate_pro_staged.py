#!/usr/bin/env python3
"""Generate with G-STAR-Pro-8B on a GPU that cannot hold the model and its
refiner at the same time (e.g. a single RTX 5090, 31.84 GiB).

The problem
-----------
The documented Pro-8B pairing is ``model/`` (17.95 GiB) + ``oneStep-SR2x_refiner/``
(21.42 GiB), which the generation pipeline wants resident simultaneously because
``generate_t2i_batch`` decodes each prompt right after sampling it. That is
39.37 GiB of weights alone -- 7.5 GiB more than an RTX 5090 has, so ``inference.py``
raises out-of-memory there regardless of image size.

The escape hatch
----------------
Generation and decoding are separate phases that share nothing but the discrete
token grid. So:

  1. load the Pro-8B model, sample the image codes, keep the codes on the CPU;
  2. free the model and empty the CUDA cache;
  3. load the visual export and decode codes -> pixels.

This script drives phase 1 through the *unmodified* ``generate_t2i_batch`` by
passing it a capture-only stand-in for the visual tokenizer. Every prompt, CFG,
role-token and sampling decision therefore stays in the upstream code; only the
final ``decode_to_pixels`` call is intercepted.

Visual exports, both g16 and interchangeable for Pro-8B
-------------------------------------------------------
``--refiner tokenizer``  the repo's ``tokenizer/`` folder (3.25 GiB). Encodes and
                         decodes through the tokenizer's own ViT pixel decoder.
                         Lowest total footprint (21.2 GiB); needs no staging and
                         could even run in one process.
``--refiner one_step``   ``oneStep-SR2x_refiner/`` (21.42 GiB), the published
                         SR2x refiner: one 34-layer DiT evaluation, 2048 px
                         output. Highest quality, needs staging.

Run through ``tools/sm120/run_pro.sh``, which sets the environment correctly.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from gstar.models import load_model, resolve_pretrained
from gstar.vendor.generation.pipeline_image_head import GenerationImageHead


class CaptureTokenizer:
    """Stands in for the visual tokenizer during sampling.

    ``generate_t2i_batch`` calls exactly two things on it: this method, and a
    ``_needs_bf16_autocast`` attribute. Returning a zero image lets the upstream
    loop finish without touching a decoder, and keeps the sampled codes.
    """

    _needs_bf16_autocast = False

    def __init__(self):
        self.captured = None

    def decode_to_pixels(self, indices, grid_h, grid_w, target_height, target_width):
        # `indices` is already the (1, code_h, code_w, depth) grid the decoder wants.
        self.captured = {
            "indices": indices.detach().to("cpu"),
            "grid_h": int(grid_h),
            "grid_w": int(grid_w),
            "target_h": int(target_height),
            "target_w": int(target_width),
        }
        return torch.zeros(1, 3, target_height, target_width)


def parse_args():
    parser = argparse.ArgumentParser(description="Staged-loading inference for G-STAR-Pro-8B on a small GPU")
    group = parser.add_argument_group("Model")
    group.add_argument("--model", required=True, help="Pro-8B generation folder")
    group.add_argument("--refiner", required=True,
                       help="visual export: a folder, or the shorthand 'tokenizer' / 'one_step' / "
                            "'refiner' (the 52-step SR2x export, the highest-quality one)")
    group.add_argument("--refiner-root", default="weights/gstar-pro",
                       help="repository download holding tokenizer/, oneStep-SR2x_refiner/ and refiner/")
    group = parser.add_argument_group("Generation")
    group.add_argument("--prompt", required=True)
    group.add_argument("--height", type=int, default=1024)
    group.add_argument("--width", type=int, default=1024)
    group.add_argument("--cfg", type=float, default=2.4)
    group.add_argument("--top-k", type=int, default=4096)
    group.add_argument("--top-p", type=float, default=0.75)
    group.add_argument("--temperature", type=float, default=0.7)
    group.add_argument("--seed", type=int, default=20260915)
    group.add_argument("--prompt-mode", choices=("auto", "pretrain", "sft"), default="pretrain",
                       help="Pro-8B is a pretrain-format model: it has no role_config.json and "
                            "the documented command passes --prompt-mode pretrain")
    group = parser.add_argument_group("Output")
    group.add_argument("--output", default="outputs/pro_staged.png")
    group.add_argument("--keep-codes", metavar="FILE",
                       help="save the sampled token grid here so a failed decode can be retried without resampling")
    return parser.parse_args()


def resolve_exports(args):
    """Map the shorthands to the folders inside the Hugging Face download."""
    root = Path(args.refiner_root)
    shorthands = {
        "tokenizer": root / "tokenizer",
        "one_step": root / "oneStep-SR2x_refiner",
        "refiner": root / "refiner",          # 52-step SR2x, the quality reference
    }
    refiner = Path(shorthands.get(args.refiner, args.refiner))
    if not (refiner / "config.json").is_file():
        raise SystemExit(f"no config.json in {refiner}; pass --refiner <folder> or download the export")
    return resolve_pretrained(args.model), str(refiner)


def role_kwargs(model_path, prompt_mode):
    from gstar.utils.config import ROOT, read_json
    roles_file = Path(model_path) / "role_config.json"
    if prompt_mode == "sft" and not roles_file.is_file():
        raise SystemExit("SFT generation requires role_config.json in the model directory")
    if prompt_mode == "pretrain" or not roles_file.is_file():
        return {}
    roles = read_json(roles_file)
    return {"user_token_id": roles["user"], "assistant_token_id": roles["assistant"]}


def load_text_side(model_path):
    """The model, text tokenizer and processor, without the visual tokenizer.

    Same steps as ``gstar.models.load`` minus ``load_frozen_visual_tokenizer``:
    that call is what would put the refiner on the GPU during sampling.
    """
    from gstar.vendor.model.processor_omni import OmniMMProcessor
    from transformers import AutoTokenizer

    model = load_model(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, model_max_length=8192)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = model.config.pad_token_id
    processor = OmniMMProcessor(tokenizer, model.config, training=False, relative_path="")
    model.processor = processor
    return model, tokenizer, processor


@torch.inference_mode()
def main():
    args = parse_args()
    model_path, refiner_path = resolve_exports(args)
    kwargs = role_kwargs(model_path, args.prompt_mode)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ---- phase 1: sample the codes -------------------------------------
    print(f"[1/3] loading {model_path} and sampling codes", flush=True)
    start = time.perf_counter()
    # Load the language model on its own: gstar.models.load() always loads the
    # visual tokenizer too, which is exactly what must not happen here.
    model, tokenizer, processor = load_text_side(model_path)
    capture = CaptureTokenizer()
    model = model.cuda().eval()
    from gstar.vendor.generation import generate_t2i_batch
    generate_t2i_batch(
        model, tokenizer, [args.prompt],
        image_height=args.height, image_width=args.width,
        cfg_scale=args.cfg, top_k=args.top_k, top_p=args.top_p,
        temperature=args.temperature, visual_tokenizer=capture, **kwargs)
    if capture.captured is None:
        raise RuntimeError("no image codes were captured")

    codes = capture.captured
    sampled = time.perf_counter()
    print(f"      sampled a {codes['grid_h']}x{codes['grid_w']} grid of "
          f"{codes['indices'].shape[-1]} codes in {sampled - start:.1f}s", flush=True)

    if args.keep_codes:
        Path(args.keep_codes).parent.mkdir(parents=True, exist_ok=True)
        torch.save(codes, args.keep_codes)
        print(f"      codes saved to {args.keep_codes}", flush=True)

    # ---- phase 2: free the LLM -----------------------------------------
    print("[2/3] releasing the language model", flush=True)
    del model, tokenizer, processor, generate_t2i_batch
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    print(f"      {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB", flush=True)

    # ---- phase 3: decode ----------------------------------------------
    print(f"[3/3] loading {refiner_path} and decoding", flush=True)
    # Reuse the model config for geometry; the visual export reads its own too.
    from gstar.utils.config import validate_geometry, read_json
    from gstar.vendor.model.configuration_omni import OmniConfig
    from gstar.vendor.visual_tokenizer import load_frozen_visual_tokenizer
    llm_config = OmniConfig(**validate_geometry(read_json(Path(model_path) / "config.json")))
    visual = load_frozen_visual_tokenizer(refiner_path, llm_config, torch.device("cuda", 0))
    print(f"      {torch.cuda.memory_allocated() / 2**30:.1f} GiB of weights resident", flush=True)

    autocast = getattr(visual, "_needs_bf16_autocast", False)
    context = torch.autocast("cuda", dtype=torch.bfloat16) if autocast else torch.autocast(
        "cuda", enabled=False)
    with context, torch.inference_mode():
        pixels = visual.decode_to_pixels(
            codes["indices"].cuda(), codes["grid_h"], codes["grid_w"],
            codes["target_h"], codes["target_w"])
    decoded = time.perf_counter()
    print(f"      decoded in {decoded - sampled:.1f}s", flush=True)

    from gstar.vendor.generation.infer import _denorm_to_pil
    image = _denorm_to_pil(pixels.float())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print(f"{output}  ({image.width}x{image.height}, total {decoded - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
