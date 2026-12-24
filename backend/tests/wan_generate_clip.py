import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from preserve.generate.service import generate_to_path  # noqa: E402
from preserve.models import GenerateRequest  # noqa: E402

t = time.time()
req = GenerateRequest(
    prompt="a red sports car driving on an empty highway, sunny day",
    num_frames=81,
    height=720,
    width=1280,
    fps=16,
    guidance_scale=5.0,
    num_inference_steps=40,
    seed=0,
)
meta = generate_to_path(req, Path("/tmp/wan-car-81f.mp4"))
print("GENERATED", meta.frame_count, meta.width, meta.height, meta.fps, flush=True)
print("hash", meta.file_hash, flush=True)
print("TOTAL", round(time.time() - t, 1), "s", flush=True)
