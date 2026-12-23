"""Tests for anchor selection and flow-based patch propagation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.edits.replace import (
    _anchor_indices,
    _flow_to_frame,
    _warp_by_flow,
)


def test_anchor_indices_include_first_last_and_stride():
    edited = list(range(16))
    assert _anchor_indices(edited, 4) == [0, 4, 8, 12, 15]


def test_anchor_indices_stride_one_renders_everything():
    edited = [2, 3, 7]
    assert _anchor_indices(edited, 1) == edited


def _moving_block_video(n=8, size=64, speed=3):
    # Textured block: uniform patches make optical flow ill-posed in their
    # interior (the aperture problem), and globally periodic textures alias
    # large displacements onto half-period jumps, so use unstructured noise
    # attached to the object so its appearance translates rigidly.
    rng = np.random.default_rng(0)
    obj_texture = rng.integers(60, 240, (24, 20), dtype=np.uint8)

    frames = []
    for i in range(n):
        frame = np.full((size, size, 3), 30, dtype=np.uint8)
        x = 5 + i * speed
        frame[20:44, x : x + 20] = obj_texture[..., None]
        frames.append(frame)
    return frames


def test_flow_tracks_constant_motion():
    frames = _moving_block_video()
    flow = _flow_to_frame(cv_gray(frames[0]), cv_gray(frames[1]))
    # Interior of the block's destination position; background stays ~0.
    block_flow = float(np.median(flow[26:38, 12:22, 0]))
    assert abs(block_flow - 3.0) < 0.6
    assert np.median(flow[:10, :10, 0]) < 0.5


def cv_gray(frame):
    import cv2

    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


def test_warp_moves_patch_with_scene():
    frames = _moving_block_video()
    flow = _flow_to_frame(cv_gray(frames[0]), cv_gray(frames[2]))
    warped = _warp_by_flow(frames[0], flow)

    # Pull-warp: dst(x) = src(x + flow). Interior content at src cols 12..23
    # therefore reappears 6 px to the left in the warped frame.
    src_texture = frames[0][26:38, 12:24, 0].astype(int)
    dst_texture = warped[26:38, 6:18, 0].astype(int)
    assert np.abs(src_texture - dst_texture).mean() < 12.0


def test_warp_identity_when_flow_zero():
    frame = _moving_block_video(1)[0]
    flow = np.zeros((64, 64, 2), dtype=np.float32)
    np.testing.assert_array_equal(_warp_by_flow(frame, flow), frame)


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_propagation_fills_only_inbetween(stride):
    from preserve.edits.replace import SDInpaintReplacer

    replacer = SDInpaintReplacer()
    frames = _moving_block_video(9)
    edited = list(range(9))
    anchors = set(_anchor_indices(edited, stride))

    candidates: list[np.ndarray | None] = [
        anchors_frame if i in anchors else None for i, anchors_frame in enumerate(frames)
    ]
    filled = replacer._fill_propagated(candidates, frames, edited, anchors)

    expected_rendered = len(_anchor_indices(edited, stride))
    assert filled == len(edited) - expected_rendered
    assert all(c is not None for c in candidates)
