"""Tests for background reconstruction from other frames."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.background import (
    blend_fills,
    build_background_plate,
    estimate_frame_transforms,
    fill_by_nearest_donor,
    gate_by_local_background,
    gate_by_patch_coherence,
)

HEIGHT, WIDTH = 120, 200


def make_scene(shift: int, block_x: int) -> np.ndarray:
    """Textured background plus a solid block, both positionable."""
    scene = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    xs = (np.arange(WIDTH) + shift) % WIDTH
    ys = np.arange(HEIGHT)
    # High-frequency stripes make softening measurable.
    pattern = ((xs[None, :] // 4 + ys[:, None] // 4) % 2) * 200 + 30
    scene[:] = pattern[..., None]
    scene[..., 1] = np.broadcast_to(xs[None, :] % 256, (HEIGHT, WIDTH))
    if block_x is not None:
        scene[40:80, block_x : block_x + 30] = (255, 0, 0)
    return scene


@pytest.fixture
def moving_block_clip():
    """A static background with a block that moves left to right."""
    frames, masks = [], []
    for i in range(12):
        block_x = 10 + i * 14
        frames.append(make_scene(0, block_x))
        mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        mask[40:80, block_x : block_x + 30] = 255
        masks.append(mask)
    return frames, np.stack(masks)


def test_static_camera_yields_identity_transforms():
    frames = [make_scene(0, 20) for _ in range(4)]
    transforms = estimate_frame_transforms(frames)
    for transform in transforms:
        assert np.allclose(transform, np.eye(3), atol=0.5)


def test_recovers_background_behind_moving_object(moving_block_clip):
    frames, masks = moving_block_clip
    plate = build_background_plate(frames, masks)

    index = 6
    fill, available = plate.fill_for_frame(index, window=len(frames), min_samples=1)

    region = masks[index] > 0
    assert available[region].all(), "background was exposed in other frames"

    # The block is pure red; recovered background must not be.
    recovered = fill[region]
    assert not np.all(recovered == (255, 0, 0), axis=-1).any()

    clean = make_scene(0, None)
    assert np.abs(recovered.astype(int) - clean[region].astype(int)).mean() < 12


def test_recovered_fill_is_sharp_not_blurred(moving_block_clip):
    frames, masks = moving_block_clip
    plate = build_background_plate(frames, masks)
    fill, available = plate.fill_for_frame(6, window=len(frames), min_samples=1)

    region = masks[6] > 0
    ys, xs = np.nonzero(region)
    patch = fill[ys.min() : ys.max(), xs.min() : xs.max()]
    clean = make_scene(0, None)[ys.min() : ys.max(), xs.min() : xs.max()]

    detail = cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    expected = cv2.Laplacian(cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    assert detail > expected * 0.5, "recovered background lost the source's detail"


def test_never_exposed_region_reports_unavailable():
    """A block that never moves can't be recovered, so coverage must be honest."""
    frames, masks = [], []
    for _ in range(8):
        frames.append(make_scene(0, 50))
        mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        mask[40:80, 50:80] = 255
        masks.append(mask)

    plate = build_background_plate(frames, np.stack(masks))
    _, available = plate.fill_for_frame(4, window=8, min_samples=1)
    assert not available[40:80, 50:80].any()


def test_nearest_donor_fills_whole_region_coherently(moving_block_clip):
    frames, masks = moving_block_clip
    transforms = estimate_frame_transforms(frames)
    fill, filled = fill_by_nearest_donor(frames, masks, transforms, 6)

    region = masks[6] > 0
    assert filled[region].mean() > 0.9
    assert not np.all(fill[region & filled] == (255, 0, 0), axis=-1).any()


def test_blend_prefers_real_pixels_and_falls_back():
    plate = np.full((20, 20, 3), 90, dtype=np.uint8)
    fallback = np.full((20, 20, 3), 200, dtype=np.uint8)

    available = np.zeros((20, 20), dtype=bool)
    available[:, :10] = True

    blended = blend_fills(plate, fallback, available, feather_px=0)
    assert np.array_equal(blended[:, :10], plate[:, :10])
    assert np.array_equal(blended[:, 10:], fallback[:, 10:])

    none_available = np.zeros((20, 20), dtype=bool)
    assert np.array_equal(blend_fills(plate, fallback, none_available), fallback)


def test_blend_feathering_produces_gradient():
    plate = np.zeros((30, 30, 3), dtype=np.uint8)
    fallback = np.full((30, 30, 3), 255, dtype=np.uint8)
    available = np.zeros((30, 30), dtype=bool)
    available[:, :15] = True
    blended = blend_fills(plate, fallback, available, feather_px=4)
    seam = blended[15, 10:20, 0].astype(int)
    assert len(set(seam.tolist())) > 3, "expected a gradient across the seam"


def _flicker_clip():
    """Donors agree on geometry but the background illumination jumps mid-clip,
    so valid donors for one pixel bimodally disagree (the misalignment proxy)."""
    frames, masks = [], []
    for i in range(6):
        v = 100 if i < 3 else 200
        frame = np.full((HEIGHT, WIDTH, 3), v, dtype=np.uint8)
        block_x = 20 if i == 0 else 100
        frame[40:80, block_x : block_x + 30] = (255, 0, 0)
        frames.append(frame)
        mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        mask[40:80, block_x : block_x + 30] = 255
        masks.append(mask)
    return frames, np.stack(masks)


def test_disagreeing_donors_fall_back_to_diffusion():
    """Bimodal donors (median 200, MAD 40) must be rejected by the gate so the
    pixel falls through to the diffusion fill instead of pasting a shard."""
    frames, masks = _flicker_clip()
    plate = build_background_plate(frames, masks)
    _, available = plate.fill_for_frame(0, window=6, min_samples=1, mode="median", max_spread=28.0)
    assert not available[40:80, 20:50].any()
    # Legacy path (no gate) keeps the old behavior exactly.
    _, legacy = plate.fill_for_frame(0, window=6, min_samples=1, mode="median", max_spread=None)
    assert legacy[40:80, 20:50].all()


def test_agreeing_donors_survive_the_gate():
    """Static-background donors (spread ~0) stay available with the gate on,
    and the legacy None path preserves exact old behavior on the flicker clip."""
    frames, masks = _flicker_clip()
    for i in range(6):
        frames[i][:] = 100
        frames[i][40:80, (20 if i == 0 else 100) : (20 if i == 0 else 100) + 30] = (255, 0, 0)
    plate = build_background_plate(frames, masks)
    _, available = plate.fill_for_frame(0, window=6, min_samples=1, mode="median", max_spread=28.0)
    assert available[40:80, 20:50].all()
    _, legacy = plate.fill_for_frame(0, window=6, min_samples=1, mode="median", max_spread=None)
    assert legacy[40:80, 20:50].all()


def test_local_gate_rejects_shard_on_plain_background():
    """Dark shard over plain asphalt: local mean ~100 with tiny sigma, so a
    value-30 fill exceeds max(3 sigma, 12) and is rejected; a matching fill
    is kept. Small hole so the window has background support everywhere."""
    frame = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    edit = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    edit[40:52, 50:62] = 255
    occ = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    available = np.zeros((HEIGHT, WIDTH), dtype=bool)
    available[40:52, 50:62] = True
    kept = gate_by_local_background(
        np.full((HEIGHT, WIDTH, 3), 105, dtype=np.uint8),
        available, frame, edit, occ,
    )
    assert kept[40:52, 50:62].all()
    dropped = gate_by_local_background(
        np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8),
        available, frame, edit, occ,
    )
    assert not dropped[40:52, 50:62].any()


def test_local_gate_fails_open_without_support():
    """Deep hole interiors have no background inside any reasonable window:
    they pass through unjudged (diffusion owns the interior) rather than
    being vetoed on an empty model."""
    frame = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    edit = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    edit[40:80, 50:80] = 255
    occ = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    available = np.zeros((HEIGHT, WIDTH), dtype=bool)
    available[40:80, 50:80] = True
    out = gate_by_local_background(
        np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8),
        available, frame, edit, occ, win=15,
    )
    assert out[58:62, 63:67].all()


def _coherence_setup():
    """Plain asphalt frame with a 40x30 edit hole; returns frame/edit/occ/base."""
    frame = np.full((HEIGHT, WIDTH, 3), 100, dtype=np.uint8)
    edit = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    edit[40:80, 50:80] = 255
    occ = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    available = np.zeros((HEIGHT, WIDTH), dtype=bool)
    available[40:80, 50:80] = True
    return frame, edit, occ, available


def test_coherence_gate_rejects_twinless_shard():
    """Flat dark fill has no twin in plain asphalt (flat-fallback distance
    70 > 36) and is rejected to diffusion fill."""
    frame, edit, occ, available = _coherence_setup()
    out = gate_by_patch_coherence(
        np.full((HEIGHT, WIDTH, 3), 30, dtype=np.uint8),
        available, frame, edit, occ,
    )
    assert not out[40:80, 50:80].any()


def test_coherence_gate_keeps_matching_fill_and_small_spots():
    """A fill identical to striped background correlates ~1.0 with its twin
    (kept); sub-64px spots are left to the pixel gates; shape mismatch fails
    open. Near-flat fills cannot correlate, so the keep-path needs texture."""
    frame = make_scene(0, None)
    edit = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    edit[40:80, 50:80] = 255
    occ = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    available = np.zeros((HEIGHT, WIDTH), dtype=bool)
    available[40:80, 50:80] = True
    out = gate_by_patch_coherence(frame.copy(), available, frame, edit, occ)
    assert out[40:80, 50:80].all()


def test_coherence_ignores_pixels_outside_component():
    """L-shaped fill identical to striped background: bbox corners outside the
    component must not veto it (naive matchTemplate correlated zeros)."""
    frame = make_scene(0, None)
    edit = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    edit[40:80, 50:60] = 255
    edit[40:50, 50:90] = 255
    occ = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    available = np.zeros((HEIGHT, WIDTH), dtype=bool)
    available[40:80, 50:60] = True
    available[40:50, 50:90] = True
    out = gate_by_patch_coherence(frame.copy(), available, frame, edit, occ)
    assert out[40:80, 50:60].all()
    assert out[40:50, 50:90].all()


def test_blend_fills_never_leaks_unsampled_plate_pixels():
    from preserve.background import blend_fills

    plate = np.zeros((40, 40, 3), np.uint8)  # unsampled canvas is black
    plate[:, :20] = 200
    available = np.zeros((40, 40), bool)
    available[:, :20] = True
    fallback = np.full((40, 40, 3), 150, np.uint8)
    out = blend_fills(plate, fallback, available, feather_px=4)
    assert (out[:, 26:] == 150).all()
    assert out[:, 20:26].min() >= 150
