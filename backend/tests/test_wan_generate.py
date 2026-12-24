"""Unit tests for the Wan 2.2 generation backend (no weights needed)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.generate.base import GenerationRequest
from preserve.generate.wan import _snap_frames, _snap_size, create_wan_backend


def test_snap_frames_to_4k_plus_1():
    assert _snap_frames(81) == 81
    assert _snap_frames(16) == 17  # floored: counts below 17 render mush
    assert _snap_frames(80) == 77
    assert _snap_frames(9) == 17


def test_snap_size_to_32():
    assert _snap_size(720) == 704  # 32-grid: diffusers would silently do this
    assert _snap_size(1280) == 1280
    assert _snap_size(100) == 256  # floor clamp, not zero
    assert _snap_size(383) == 352


def test_generate_converts_and_reports():
    backend = create_wan_backend()

    class FakePipe:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            video = np.zeros((3, 16, 16, 3), dtype=np.float32) + 0.5
            return type("Out", (), {"frames": [video]})()

    captured = {}
    backend._pipe = FakePipe()
    backend._device = "mps"
    result = backend.generate(
        GenerationRequest(prompt="a red car", num_frames=16, height=384, width=384)
    )
    assert len(result.frames) == 3
    assert result.frames[0].dtype == np.uint8
    assert result.frames[0].max() == 127 or result.frames[0].max() == 128
    assert captured["num_frames"] == 17  # snapped to 4k+1 with 17 floor
    assert captured["height"] == 384 and captured["width"] == 384
    assert result.provenance["backend"] == backend.name
    assert "car" in result.provenance["prompt"]
