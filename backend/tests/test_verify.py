"""Tests for preservation verification."""

from uuid import uuid4

import numpy as np

from preserve.verify import verify_frame_preservation, verify_sequence_preservation


def test_verify_frame_preservation_pass():
    """Verification passes when protected pixels match."""
    source = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    output = source.copy()

    output[30:40, 30:40] = 0

    protected = np.ones((64, 64), dtype=np.bool_)
    protected[30:40, 30:40] = False

    result = verify_frame_preservation(output, source, protected)

    assert result.passed
    assert result.changed_pixels == 0
    assert result.max_diff == 0.0


def test_verify_frame_preservation_fail():
    """Verification fails when protected pixels differ."""
    source = np.full((64, 64, 3), 100, dtype=np.uint8)
    output = source.copy()

    output[10, 10] = [200, 200, 200]

    protected = np.ones((64, 64), dtype=np.bool_)

    result = verify_frame_preservation(output, source, protected)

    assert not result.passed
    assert result.changed_pixels > 0
    assert result.max_diff == 100.0


def test_verify_sequence_preservation():
    """Verify preservation across frame sequence."""
    n_frames = 10
    h, w = 32, 32

    sources = [np.random.randint(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(n_frames)]
    outputs = [s.copy() for s in sources]

    for out in outputs:
        out[10:20, 10:20] = 0

    protected = np.ones((n_frames, h, w), dtype=np.bool_)
    protected[:, 10:20, 10:20] = False

    report = verify_sequence_preservation(
        outputs=outputs,
        sources=sources,
        protected=protected,
        job_id=uuid4(),
        edited_frame_indices=list(range(n_frames)),
    )

    assert report.passed
    assert report.changed_pixels_outside_mask == 0


def test_verify_detects_any_change():
    """Even a single pixel change outside mask should be detected."""
    source = np.zeros((10, 10, 3), dtype=np.uint8)
    output = source.copy()
    output[0, 0, 0] = 1

    protected = np.ones((10, 10), dtype=np.bool_)

    result = verify_frame_preservation(output, source, protected)

    assert not result.passed
    assert result.changed_pixels == 1
