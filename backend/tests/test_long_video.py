"""Tests for long-video windowed processing.

The windowed path previously crashed with NameError: cv2 on any clip
longer than the native window (real footage is 171 frames; all probes use
16) because only slow end-to-end runs exercise it. These tests pin the
branch at unit speed.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.long_video import (  # noqa: E402
    WindowConfig,
    compute_id_reference_frame,
    process_long_video,
    split_into_windows,
)


def _clip(n=30, h=48, w=64):
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8) for _ in range(n)]
    masks = np.zeros((n, h, w), dtype=np.uint8)
    masks[:, 8:40, 8:56] = 255
    return frames, masks


def test_id_reference_picks_largest_visible_mask():
    frames, masks = _clip()
    masks[:, :, :] = 0
    masks[5, 8:40, 8:56] = 255 # biggest single-frame mask
    masks[10, 8:16, 8:16] = 255
    idx, frame = compute_id_reference_frame(frames, masks, 0, 12)
    assert idx == 5
    assert frame is frames[5]


def test_id_reference_skips_empty_masks():
    frames, masks = _clip()
    masks[:, :, :] = 0
    idx, _ = compute_id_reference_frame(frames, masks, 0, 12)
    assert idx == 0


def test_windows_cover_full_range_with_overlap():
    config = WindowConfig(window_size=24, overlap=8, min_window=8)
    windows = split_into_windows(171, config)
    assert windows[0][0] == 0
    assert windows[-1][1] == 171
    for _, _, valid_start, valid_end in windows:
        assert valid_end > valid_start


def test_short_clip_skips_windowing():
    frames, masks = _clip(n=10)
    seen = {}

    def process_fn(w_frames, w_masks):
        seen["n"] = len(w_frames)
        return list(w_frames)

    out = process_long_video(
        frames, masks, process_fn, WindowConfig(window_size=24, overlap=8)
    )
    assert seen["n"] == 10
    assert len(out) == 10


def test_id_resampling_accepts_tuples_without_aliasing():
    """process fns may return tuples; resampling must list-copy and never
    mutate the caller's arrays in place (real-footage crash + aliasing)."""
    from preserve.long_video import apply_id_resampling
    frames, masks = _clip(n=4)
    snapshot = [f.copy() for f in frames]
    out = apply_id_resampling(
        tuple(frames), masks, frames[0], masks[0] > 0, 0, 2, strength=0.3
    )
    assert isinstance(out, list) and len(out) == 4
    for a, b in zip(frames, snapshot, strict=True):
        assert np.array_equal(a, b)


def test_sequential_windows_anchor_on_previous_overlap(monkeypatch):
    import numpy as np

    from preserve.edits.classify import classify_edit
    from preserve.pipeline import EditPipeline

    calls = []

    def fake_produce(self, job, spec, frames, masks, request, meta, parent, hand, prior_anchors=None):
        calls.append((len(frames), sorted(prior_anchors) if prior_anchors else None))
        return [np.full_like(f, 200) for f in frames], {}

    monkeypatch.setattr(EditPipeline, "_produce_candidate", fake_produce)
    frames = [np.zeros((16, 16, 3), np.uint8) for _ in range(30)]
    masks = np.full((30, 16, 16), 255, np.uint8)
    spec = classify_edit("remove his cap")

    class Job:
        message = ""

    out, stats = EditPipeline()._produce_candidate_sequential(
        Job(), spec, frames, masks, None, None, "person", False, window=12
    )
    assert len(out) == 30 and all((o == 200).all() for o in out)
    assert calls[0] == (12, None)
    assert all(prior is not None and prior[0] == 0 for _, prior in calls[1:])
    assert stats["num_windows"] == len(calls) >= 3
