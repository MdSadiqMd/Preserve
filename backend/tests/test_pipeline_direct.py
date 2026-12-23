"""Pipeline integration test using a deterministic box mask.

Covers extract -> mask -> inpaint -> composite -> verify without depending on
object detection, so it stays fast and does not need the YOLO checkpoint.
"""

import sys
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.composite import composite_sequence
from preserve.inpaint import InpaintRequest
from preserve.inpaint.propainter import create_propainter_backend
from preserve.mask import compute_allowed_region, compute_protected_region, process_mask
from preserve.models import BoundingBox, MaskDefinition, MaskType
from preserve.verify import verify_sequence_preservation
from preserve.video import extract_frames, probe_video, write_frames


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    """A moving red block over a flat background, plus a static green marker."""
    path = tmp_path_factory.mktemp("video") / "synthetic.mp4"
    width, height, fps, frames = 320, 240, 24, 36

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for i in range(frames):
        frame = np.full((height, width, 3), (200, 180, 160), dtype=np.uint8)
        x = 50 + i * 5
        cv2.rectangle(frame, (x, 80), (x + 40, 140), (0, 0, 200), -1)
        cv2.circle(frame, (260, 180), 25, (0, 180, 0), -1)
        writer.write(frame)
    writer.release()

    return path


def test_box_mask_pipeline_preserves_outside_region(synthetic_video, tmp_path):
    meta = probe_video(synthetic_video)
    frames = extract_frames(synthetic_video)
    assert len(frames) > 0

    height, width = frames[0].shape[:2]

    mask_def = MaskDefinition(
        mask_type=MaskType.BOX,
        box=BoundingBox(x=0.1, y=0.3, width=0.5, height=0.3, frame=0),
        dilation_px=6,
        feather_px=3,
    )
    core_mask, alpha, keepout, stats = process_mask(
        mask_def, width, height, len(frames), frames
    )

    assert core_mask.shape == (len(frames), height, width)
    assert stats == {}, "box masks should not produce detection stats"
    assert keepout is None, "box masks have no object semantics"
    assert core_mask.max() == 255

    allowed = compute_allowed_region(core_mask, mask_def.dilation_px)
    protected = compute_protected_region(allowed)
    assert np.array_equal(protected, ~allowed)

    backend = create_propainter_backend()
    if not backend.is_available():
        backend.load()

    result = backend.inpaint(
        InpaintRequest(frames=frames, masks=core_mask, denoise_strength=0.8)
    )
    assert len(result.frames) == len(frames)

    outputs = composite_sequence(
        sources=frames, generated=result.frames, alphas=alpha, allowed=allowed
    )

    report = verify_sequence_preservation(
        outputs=outputs,
        sources=frames,
        protected=protected,
        job_id=uuid4(),
        edited_frame_indices=list(range(len(frames))),
        tolerance=0,
    )

    assert report.passed
    assert report.changed_pixels_outside_mask == 0
    assert report.max_diff_outside_mask == 0.0

    # The static green marker sits outside the mask and must survive byte-exact.
    for src, out in zip(frames, outputs, strict=True):
        assert np.array_equal(src[165:195, 240:280], out[165:195, 240:280])

    out_path = tmp_path / "out.mp4"
    write_frames(outputs, out_path, meta.fps)
    assert out_path.exists() and out_path.stat().st_size > 0


def test_frame_range_covers_every_frame_when_request_reaches_the_end():
    from preserve.pipeline import frame_range

    # 33 frames at 16fps probe as 2062ms; truncation used to give 32.
    assert frame_range(0, 2062, 16.0, 33, 2062) == (0, 33)
    assert frame_range(0, 1000, 16.0, 33, 2062) == (0, 16)
    assert frame_range(500, 1000, 16.0, 33, 2062) == (8, 16)
    assert frame_range(0, 99999, 16.0, 33, 2062) == (0, 33)
