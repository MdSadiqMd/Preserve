"""Tests for the recolour strategies."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.edits.recolor import (
    recolor_region,
    recolor_sequence,
)


def _hsv(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)


def test_chromatic_source_rotates_and_stays_shaded():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    # Red panel with a vertical shading gradient: value must survive untouched.
    for x in range(8, 24):
        shade = 60 + (x - 8) * 10
        frame[:, x] = (shade, 30, 30)

    region = np.zeros((32, 32), dtype=bool)
    region[:, 8:24] = True

    out = recolor_region(frame, region, "blue")

    src_hsv = _hsv(frame).astype(int)
    out_hsv = _hsv(out).astype(int)
    # Value channel preserved exactly: shading survives.
    np.testing.assert_array_equal(out_hsv[:, 8:24, 2], src_hsv[:, 8:24, 2])
    # Everything in the panel now reads as blue.
    body = out_hsv[16, 9:23, 0]
    assert ((body >= 96) & (body <= 130)).all()


def test_neutral_pixels_stay_neutral_under_rotation():
    frame = np.full((32, 32, 3), 40, dtype=np.uint8)
    # Saturated red block plus a desaturated glass strip inside it.
    frame[:, 8:24] = (120, 40, 40)
    frame[:, 14:18] = (70, 70, 75)

    region = np.zeros((32, 32), dtype=bool)
    region[:, 8:24] = True

    out = recolor_region(frame, region, "blue")
    out_hsv = _hsv(out).astype(int)

    # Glass strip stays near-neutral instead of being painted at a hard floor.
    assert out_hsv[16, 15, 1] < 90
    # Body is vividly blue.
    assert out_hsv[16, 10, 0] >= 96


def test_grey_source_assigns_target_colour():
    frame = np.full((32, 32, 3), 128, dtype=np.uint8)
    region = np.ones((32, 32), dtype=bool)

    out = recolor_region(frame, region, "red")
    hsv = _hsv(out).astype(int)

    center = hsv[16, 16]
    assert center[1] >= 80
    assert center[0] <= 12 or center[0] >= 168


def test_outside_region_byte_identical():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
    region = np.zeros((48, 48), dtype=bool)
    region[10:30, 10:30] = True

    out = recolor_region(frame, region, "green")
    np.testing.assert_array_equal(out.copy()[~region], frame[~region])


def test_wrap_straddle_does_not_flicker_across_frames():
    # Red straddles OpenCV's hue origin (170-179 / 0-10). A per-frame arithmetic
    # median flips between the two sides and swings the rotation by ~90°, which
    # reads as flicker; the clip-wide circular estimate must not.
    frames = []
    for i in range(4):
        base_hue = (178 + i * 2) % 180 # walks across the wrap: 178,0,2,4
        hsv = np.zeros((16, 16, 3), dtype=np.uint8)
        hsv[..., 0] = base_hue
        hsv[..., 1] = 150
        hsv[..., 2] = 180
        frames.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))

    masks = np.full((4, 16, 16), 255, dtype=np.uint8)

    outputs = recolor_sequence(frames, masks, "blue")
    hues = [float(np.median(cv2.cvtColor(f, cv2.COLOR_RGB2HSV)[..., 0])) for f in outputs]
    spread = max(hues) - min(hues)
    # All frames land within a few degrees of each other around blue.
    assert spread < 12.0, f"output hue spread {spread} across frames"
    assert all(96 <= h % 180 <= 130 for h in hues)
