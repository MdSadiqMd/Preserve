"""Tests for SAM refinement candidate selection."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.refine import SamRefiner


def _mask(circle_center, radius, size=64):
    m = np.zeros((size, size), dtype=bool)
    yy, xx = np.mgrid[0:size, 0:size]
    m[(yy - circle_center[1]) ** 2 + (xx - circle_center[0]) ** 2 <= radius**2] = True
    return m


def test_selection_prefers_full_extent_over_partial():
    # Coarse mask is the left half of an object; one candidate repeats it
    # exactly (IoU 1.0) and one completes the object (IoU ~0.66). Completion
    # must win: ranking by IoU would lock in the under-segmentation that
    # refinement exists to fix.
    full = _mask((32, 32), 14)
    partial = full & (np.mgrid[0:64, 0:64][1] <= 32)
    assert partial.sum() < full.sum()

    chosen = SamRefiner._best_match(
        np.stack([partial.astype(np.uint8), full.astype(np.uint8)]),
        partial,
        confidences=np.array([0.9, 0.9]),
        min_coverage=0.85,
    )
    assert chosen is not None
    np.testing.assert_array_equal(chosen, full)


def test_selection_requires_coarse_coverage():
    # A candidate that misses the coarse mask entirely is a different object.
    coarse = _mask((20, 32), 12)
    elsewhere = _mask((52, 52), 8)

    chosen = SamRefiner._best_match(
        np.stack([elsewhere.astype(np.uint8)]),
        coarse,
        confidences=np.array([0.99]),
        min_coverage=0.85,
    )
    assert chosen is None


def test_selection_breaks_coverage_ties_by_quality():
    coarse = _mask((32, 32), 10)
    a = _mask((32, 32), 11)
    b = _mask((32, 32), 12)

    chosen = SamRefiner._best_match(
        np.stack([a.astype(np.uint8), b.astype(np.uint8)]),
        coarse,
        confidences=np.array([0.95, 0.60]),
        min_coverage=0.85,
    )
    assert chosen is not None
    np.testing.assert_array_equal(chosen, a)
