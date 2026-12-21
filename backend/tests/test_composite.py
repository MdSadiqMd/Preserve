"""Tests for compositing with preservation guarantees."""

import numpy as np

from preserve.composite import (
    composite_over,
    composite_with_preservation,
    hard_restore_protected,
)


def test_hard_restore_protected_exact():
    """Protected pixels must be exactly restored."""
    source = np.array([[[100, 150, 200], [50, 100, 150]]], dtype=np.uint8)
    candidate = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    protected = np.array([[True, False]], dtype=np.bool_)

    result = hard_restore_protected(candidate, source, protected)

    np.testing.assert_array_equal(result[0, 0], source[0, 0])
    np.testing.assert_array_equal(result[0, 1], candidate[0, 1])


def test_composite_over_basic():
    """Basic alpha compositing."""
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    patch = np.full((2, 2, 3), 255, dtype=np.uint8)
    alpha = np.array([[0.0, 0.5], [1.0, 0.0]], dtype=np.float32)

    result = composite_over(source, patch, alpha)

    assert result[0, 0, 0] == 0
    assert result[0, 1, 0] == 127 or result[0, 1, 0] == 128
    assert result[1, 0, 0] == 255
    assert result[1, 1, 0] == 0


def test_composite_with_preservation_guarantee():
    """Full composite pipeline guarantees protected pixel equality."""
    h, w = 100, 100
    source = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    generated = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)

    allowed = np.zeros((h, w), dtype=np.bool_)
    allowed[40:60, 40:60] = True

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[40:60, 40:60] = 1.0

    result = composite_with_preservation(source, generated, alpha, allowed)

    protected = ~allowed
    protected_3d = np.broadcast_to(protected[..., np.newaxis], result.shape)

    np.testing.assert_array_equal(result[protected_3d], source[protected_3d])


def test_protected_pixels_unchanged_after_composite():
    """The preservation invariant: Q_t(x,y)=1 => F_t(x,y)=S_t(x,y)."""
    np.random.seed(42)

    source = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    generated = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)

    allowed = np.zeros((64, 64), dtype=np.bool_)
    allowed[20:40, 20:40] = True
    protected = ~allowed

    alpha = np.zeros((64, 64), dtype=np.float32)
    alpha[22:38, 22:38] = 1.0
    alpha[20:22, 20:40] = np.linspace(0, 1, 2)[:, np.newaxis]

    result = composite_with_preservation(source, generated, alpha, allowed)

    protected_broadcast = np.broadcast_to(protected[..., np.newaxis], result.shape)
    diff = np.abs(result.astype(np.int32) - source.astype(np.int32))
    protected_diff = diff[protected_broadcast]

    assert protected_diff.max() == 0, f"Protected pixels changed! Max diff: {protected_diff.max()}"
    assert protected_diff.sum() == 0
