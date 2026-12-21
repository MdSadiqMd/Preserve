"""Generate a source clip for edge-case probes.

uv run python tests/gen_clip.py <name> "<prompt>" [frames] [w] [h] [steps] [seed]
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.generate.service import generate_to_path  # noqa: E402
from preserve.models import GenerateRequest  # noqa: E402

DATA = Path("/Users/sadiq/Developer/preserve/data")


def main() -> None:
    name, prompt = sys.argv[1], sys.argv[2]
    frames = int(sys.argv[3]) if len(sys.argv) > 3 else 33
    width = int(sys.argv[4]) if len(sys.argv) > 4 else 832
    height = int(sys.argv[5]) if len(sys.argv) > 5 else 480
    steps = int(sys.argv[6]) if len(sys.argv) > 6 else 30
    seed = int(sys.argv[7]) if len(sys.argv) > 7 else 7
    started = time.time()
    meta = generate_to_path(
        GenerateRequest(
            prompt=prompt,
            num_frames=frames,
            height=height,
            width=width,
            num_inference_steps=steps,
            seed=seed,
        ),
        DATA / f"{name}.mp4",
    )
    elapsed = time.time() - started
    print(f"{meta.width}x{meta.height} {meta.frame_count}f in {elapsed:.0f}s -> {name}.mp4")


if __name__ == "__main__":
    main()
