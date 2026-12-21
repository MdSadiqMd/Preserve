"""Tests for edit scoring, especially that the preservation gate dominates."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.score import score_edit

HEIGHT, WIDTH, FRAMES = 64, 64, 8


def build_clip(fill=(120, 120, 120)):
    return [np.full((HEIGHT, WIDTH, 3), fill, dtype=np.uint8) for _ in range(FRAMES)]


def build_allowed():
    allowed = np.zeros((FRAMES, HEIGHT, WIDTH), dtype=bool)
    allowed[:, 20:44, 20:44] = True
    return allowed


def test_clean_localized_edit_scores_high():
    sources = build_clip()
    allowed = build_allowed()
    outputs = [f.copy() for f in sources]
    for frame, region in zip(outputs, allowed, strict=True):
        frame[region] = (200, 30, 30)

    score = score_edit(sources, outputs, allowed, expected_color="red")
    assert score.preservation_passed
    assert score.total >= 85, score.summary()
    assert score.grade in {"good", "excellent"}


def test_change_outside_region_fails_the_gate_and_caps_the_score():
    sources = build_clip()
    allowed = build_allowed()
    outputs = [f.copy() for f in sources]
    for frame, region in zip(outputs, allowed, strict=True):
        frame[region] = (200, 30, 30)
    # A single stray pixel outside the authorized region.
    outputs[3][0, 0] = (255, 255, 255)

    score = score_edit(sources, outputs, allowed, expected_color="red")
    assert not score.preservation_passed
    assert score.total <= 45, "failing the gate must cap the total"
    assert any("preservation gate FAILED" in note for note in score.notes)


def test_no_change_at_all_scores_low():
    sources = build_clip()
    allowed = build_allowed()
    outputs = [f.copy() for f in sources]

    score = score_edit(sources, outputs, allowed)
    assert score.preservation_passed, "doing nothing cannot violate preservation"
    assert score.components["edit_applied"] == 0.0
    assert score.total < 80, "an edit that did nothing must not pass the bar"


def test_flicker_is_penalized():
    sources = build_clip()
    allowed = build_allowed()
    outputs = [f.copy() for f in sources]
    # Apply the edit on alternating frames only — the numeric signature of flicker.
    for index, (frame, region) in enumerate(zip(outputs, allowed, strict=True)):
        if index % 2 == 0:
            frame[region] = (200, 30, 30)

    steady = [f.copy() for f in sources]
    for frame, region in zip(steady, allowed, strict=True):
        frame[region] = (200, 30, 30)

    flickering = score_edit(sources, outputs, allowed, expected_color="red")
    consistent = score_edit(sources, steady, allowed, expected_color="red")

    assert (
        flickering.components["coverage_stability"]
        < consistent.components["coverage_stability"]
    )
    assert any("flicker" in note for note in flickering.notes)


def test_identity_drift_is_penalized():
    """Re-inventing the edited content each frame must cost points, even when the
    changed area is perfectly steady — that is how per-frame generative editing fails."""
    sources = build_clip()
    allowed = build_allowed()

    steady = [f.copy() for f in sources]
    for frame, region in zip(steady, allowed, strict=True):
        frame[region] = (200, 30, 30)

    drifting = [f.copy() for f in sources]
    palette = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)]
    for index, (frame, region) in enumerate(zip(drifting, allowed, strict=True)):
        frame[region] = palette[index % len(palette)]

    stable_score = score_edit(sources, steady, allowed)
    drift_score = score_edit(sources, drifting, allowed)

    assert (
        drift_score.components["appearance_stability"]
        < stable_score.components["appearance_stability"]
    )
    assert drift_score.total < stable_score.total
    assert any("identity drifts" in note for note in drift_score.notes)


def test_wrong_colour_is_reported():
    sources = build_clip()
    allowed = build_allowed()
    outputs = [f.copy() for f in sources]
    for frame, region in zip(outputs, allowed, strict=True):
        frame[region] = (30, 60, 200) # blue

    score = score_edit(sources, outputs, allowed, expected_color="red")
    assert score.components["color_match"] < 3
    assert any("reads as red" in note for note in score.notes)


def test_correct_colour_scores_full_marks():
    sources = build_clip()
    allowed = build_allowed()
    outputs = [f.copy() for f in sources]
    for frame, region in zip(outputs, allowed, strict=True):
        frame[region] = (30, 60, 200)

    score = score_edit(sources, outputs, allowed, expected_color="blue")
    assert score.components["color_match"] == 10.0


def test_softened_output_is_penalized():
    import cv2

    rng = np.random.default_rng(0)
    textured = [
        rng.integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8) for _ in range(FRAMES)
    ]
    allowed = build_allowed()
    blurred = [cv2.GaussianBlur(f, (9, 9), 0) for f in textured]

    score = score_edit(textured, blurred, allowed)
    assert score.components["detail_retention"] < 15
    assert any("softened" in note for note in score.notes)
