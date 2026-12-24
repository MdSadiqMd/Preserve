"""Guaranteed-subject source clip: SD1.5 keyframe -> Wan2.2 TI2V image-to-video.

Text-only Wan prompts dropped the cap 3/3 times; conditioning on a keyframe
pins the subject. uv run python tests/gen_i2v_clip.py <name> "<prompt>" [frames] [seed]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.mps import (  # noqa: E402
    bound_vae_memory,
    enable_flash_attention,
    wrap_scheduler_step_on_cpu,
)
from preserve.video import probe_video, write_playable  # noqa: E402

DATA = Path("/Users/sadiq/Developer/preserve/data")
WAN = "/Users/sadiq/Developer/preserve/models/wan22-ti2v-5b"


def keyframe(prompt: str, seed: int, width: int, height: int) -> Image.Image:
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
    ).to("mps")
    pipe.set_progress_bar_config(disable=True)
    image = pipe(
        prompt + ", photograph, 85mm, sharp focus, natural light",
        negative_prompt="blurry, deformed, cartoon, painting, text, watermark, extra limbs",
        height=512,
        width=768,
        num_inference_steps=30,
        guidance_scale=7.0,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).images[0]
    del pipe
    torch.mps.empty_cache()
    return image.resize((width, height), Image.LANCZOS)


def main() -> None:
    name, prompt = sys.argv[1], sys.argv[2]
    frames = int(sys.argv[3]) if len(sys.argv) > 3 else 33
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    width, height = 1280, 704
    started = time.time()
    image = keyframe(prompt, seed, width, height)
    image.save(DATA / f"{name}-keyframe.png")
    print(f"keyframe in {time.time() - started:.0f}s", flush=True)

    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    enable_flash_attention()
    vae = AutoencoderKLWan.from_pretrained(WAN, subfolder="vae", torch_dtype=torch.float32)
    bound_vae_memory(vae)
    pipe = WanImageToVideoPipeline.from_pretrained(WAN, vae=vae, torch_dtype=torch.bfloat16).to(
        "mps"
    )
    pipe.set_progress_bar_config(disable=True)
    wrap_scheduler_step_on_cpu(pipe)
    negative = (
        "Bright tones, overexposed, static, blurred details, subtitles, low quality, worst "
        "quality, JPEG compression residue, ugly, deformed, disfigured, still picture, "
        "messy background"
    )
    video = pipe(
        image=image,
        prompt=prompt,
        negative_prompt=negative,
        height=height,
        width=width,
        num_frames=frames,
        num_inference_steps=40,
        guidance_scale=5.0,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).frames[0]
    if isinstance(video, np.ndarray) and video.max() <= 1.0:
        video = (video * 255).round().clip(0, 255).astype(np.uint8)
    out = [np.asarray(f, dtype=np.uint8) for f in video]
    path = DATA / f"{name}.mp4"
    if path.exists():
        path.chmod(0o644)
        path.unlink()
    write_playable(out, path, 24.0)
    meta = probe_video(path)
    (DATA / f"{name}.json").write_text(
        json.dumps(
            {
                "backend": "Wan2.2-TI2V-5B (image-to-video)",
                "prompt": prompt,
                "seed": seed,
                "num_frames": frames,
                "resolution": f"{width}x{height}",
                "keyframe": "stable-diffusion-v1-5",
            },
            indent=2,
        )
    )
    elapsed = time.time() - started
    print(f"{meta.width}x{meta.height} {meta.frame_count}f in {elapsed:.0f}s -> {name}.mp4")


if __name__ == "__main__":
    main()
