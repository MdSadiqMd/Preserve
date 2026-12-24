"""Integration test for ProPainter video inpainting."""

from uuid import uuid4

import numpy as np
import pytest

from preserve.composite import composite_with_preservation
from preserve.inpaint.base import InpaintRequest
from preserve.inpaint.propainter import create_propainter_backend
from preserve.mask import compute_allowed_region, compute_protected_region
from preserve.verify import verify_sequence_preservation


@pytest.fixture(scope="module")
def propainter_backend():
    """Load ProPainter once for all tests in module."""
    backend = create_propainter_backend()
    backend.load()
    yield backend
    backend.unload()


def create_test_video(n_frames: int = 10, h: int = 256, w: int = 256) -> list[np.ndarray]:
    """Create a synthetic test video with a moving square."""
    frames = []
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = [50, 100, 150]

        x = 50 + i * 10
        y = 50 + i * 5
        frame[y:y+40, x:x+40] = [200, 50, 50]

        frames.append(frame)
    return frames


def create_test_masks(n_frames: int = 10, h: int = 256, w: int = 256) -> np.ndarray:
    """Create masks covering the moving square."""
    masks = np.zeros((n_frames, h, w), dtype=np.uint8)
    for i in range(n_frames):
        x = 50 + i * 10
        y = 50 + i * 5
        masks[i, max(0,y-5):min(h,y+45), max(0,x-5):min(w,x+45)] = 255
    return masks


@pytest.mark.slow
def test_propainter_inpaint_basic(propainter_backend):
    """Test basic inpainting removes masked region."""
    frames = create_test_video(n_frames=10)
    masks = create_test_masks(n_frames=10)

    request = InpaintRequest(
        frames=frames,
        masks=masks,
    )

    result = propainter_backend.inpaint(request)

    assert len(result.frames) == len(frames)
    assert result.frames[0].shape == frames[0].shape

    for i, (out_frame, mask) in enumerate(zip(result.frames, masks, strict=False)):
        mask_region = mask > 127
        if mask_region.any():
            original_red = frames[i][mask_region, 0].mean()
            result_red = out_frame[mask_region, 0].mean()
            assert result_red < original_red, f"Frame {i}: masked region not changed"


@pytest.mark.slow
def test_propainter_preservation_guarantee(propainter_backend):
    """Test that protected pixels are exactly preserved after compositing."""
    frames = create_test_video(n_frames=10)
    masks = create_test_masks(n_frames=10)

    request = InpaintRequest(
        frames=frames,
        masks=masks,
    )

    result = propainter_backend.inpaint(request)

    dilation_px = 10
    allowed = compute_allowed_region(masks, dilation_px)
    protected = compute_protected_region(allowed)

    alpha = np.zeros_like(masks, dtype=np.float32)
    alpha[masks > 127] = 1.0

    final_frames = []
    for src, gen, a, allow in zip(frames, result.frames, alpha, allowed, strict=False):
        final = composite_with_preservation(src, gen, a, allow)
        final_frames.append(final)

    report = verify_sequence_preservation(
        outputs=final_frames,
        sources=frames,
        protected=protected,
        job_id=uuid4(),
        edited_frame_indices=list(range(len(frames))),
    )

    assert report.passed, (
        f"Preservation failed: {report.changed_pixels_outside_mask} pixels changed"
    )
    assert report.changed_pixels_outside_mask == 0
    assert report.max_diff_outside_mask == 0


@pytest.mark.slow
def test_propainter_output_valid_rgb(propainter_backend):
    """Test output frames are valid RGB in [0, 255]."""
    frames = create_test_video(n_frames=5)
    masks = create_test_masks(n_frames=5)

    request = InpaintRequest(
        frames=frames,
        masks=masks,
    )

    result = propainter_backend.inpaint(request)

    for i, frame in enumerate(result.frames):
        assert frame.dtype == np.uint8, f"Frame {i} wrong dtype: {frame.dtype}"
        assert frame.min() >= 0
        assert frame.max() <= 255
        assert frame.shape[2] == 3
