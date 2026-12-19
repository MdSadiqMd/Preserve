"""Pre-fetch every model the pipeline needs.

Run with: python -m preserve.scripts.download_models

Each model is fetched with explicit allow-patterns. The Stable Diffusion repos
also ship single-file checkpoints (v1-5-pruned safetensors files) and non-EMA and
fp16 duplicates of every component; pulling the whole repo downloads roughly 18GB
to use about 4GB of it, so only the diffusers component layout is requested.
"""

import sys
import urllib.request
from pathlib import Path

from preserve.config import settings

# Component weights only. Repos vary in what they ship: SD 1.5 has fp32
# safetensors, while the inpainting repo only has fp32 .bin plus fp16
# safetensors, so both extensions are requested and diffusers picks what exists.
# Starred single-file variants are excluded deliberately — the repos also carry
# single-file checkpoints and non-EMA/fp16 duplicates of every component, which
# turns a ~4GB install into ~18GB.
DIFFUSERS_COMPONENTS = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "feature_extractor/*",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "text_encoder/pytorch_model.bin",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "unet/diffusion_pytorch_model.bin",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.bin",
]

PROPAINTER_BASE = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0"
PROPAINTER_FILES = [
    "ProPainter.pth",
    "recurrent_flow_completion.pth",
    "raft-things.pth",
]

YOLO_WEIGHTS = (
    "yolo11m-seg.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m-seg.pt",
)


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  have    {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  get     {dest.name}")
    urllib.request.urlretrieve(url, dest)


def download_propainter() -> None:
    print("ProPainter (object removal by temporal propagation)")
    target = settings.model_dir / "propainter"
    for name in PROPAINTER_FILES:
        _download(f"{PROPAINTER_BASE}/{name}", target / name)


def download_yolo() -> None:
    print("YOLO11-seg (instance segmentation)")
    name, url = YOLO_WEIGHTS
    _download(url, settings.model_dir / "yolo" / name)


def download_generation() -> None:
    from huggingface_hub import snapshot_download

    config = settings.get_generation_config()
    adapter = config.get("motion_adapter")
    base = config.get("base_model")

    print(f"AnimateDiff motion adapter ({adapter})")
    snapshot_download(adapter, allow_patterns=["*.json", "*.safetensors"])

    print(f"Stable Diffusion base ({base})")
    snapshot_download(base, allow_patterns=DIFFUSERS_COMPONENTS)


def download_replacement() -> None:
    from huggingface_hub import snapshot_download

    model = settings.get_replacement_config().get("model")
    print(f"SD inpainting ({model})")
    snapshot_download(model, allow_patterns=DIFFUSERS_COMPONENTS)


def download_grounding() -> None:
    from huggingface_hub import snapshot_download

    model = settings.get_grounding_config().get("model")
    print(f"CLIPSeg text grounding ({model})")
    snapshot_download(model, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"])


def main() -> int:
    settings.ensure_dirs()

    steps = [
        download_generation,
        download_replacement,
        download_grounding,
        download_yolo,
        download_propainter,
    ]

    failures: list[str] = []
    for step in steps:
        try:
            step()
        except Exception as exc:
            print(f"  FAILED  {step.__name__}: {exc}")
            failures.append(step.__name__)

    if failures:
        print(f"\n{len(failures)} download(s) failed: {', '.join(failures)}")
        return 1

    print("\nAll models present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
