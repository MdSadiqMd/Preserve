"""Plate must stand down for attached objects: donors under a cap are the head, not background."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.background import attachment_ratio  # noqa: E402


def test_object_on_background_is_not_attached():
    mask = np.zeros((2, 96, 96), np.uint8)
    mask[:, 40:60, 40:60] = 255
    occluders = mask > 0
    assert attachment_ratio(mask, occluders) == 0.0


def test_cap_on_head_is_attached():
    mask = np.zeros((2, 96, 96), np.uint8)
    mask[:, 20:32, 36:60] = 255
    head = np.zeros((2, 96, 96), bool)
    head[:, 20:80, 30:66] = True
    ratio = attachment_ratio(mask, head)
    assert ratio > 0.5, ratio


def test_empty_mask_is_zero():
    assert attachment_ratio(np.zeros((1, 8, 8), np.uint8), np.zeros((1, 8, 8), bool)) == 0.0
