"""Cast shadows start at the contact line, not below the silhouette's lowest pixel."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.effects import detect_shadow_regions  # noqa: E402


def _scene():
    frame = np.full((120, 160, 3), 170, np.uint8)  # bright grey road
    obj = np.zeros((120, 160), bool)
    obj[30:90, 50:100] = True  # red car body, wheels reach row 89
    frame[obj] = (220, 30, 30)
    # Shadow on the road beside the lower half of the car, above its lowest row.
    frame[70:88, 100:135] = (60, 60, 60)
    return frame, obj


def test_shadow_beside_lower_body_is_detected():
    frame, obj = _scene()
    shadow = detect_shadow_regions(frame, obj)
    assert shadow[75:85, 105:130].mean() > 0.8, shadow[75:85, 105:130].mean()
    assert not shadow[obj].any()


def test_dark_patch_above_object_midline_is_not_a_shadow():
    frame, obj = _scene()
    frame[70:88, 100:135] = 170
    frame[32:45, 100:135] = (60, 60, 60)
    shadow = detect_shadow_regions(frame, obj)
    assert not shadow[32:45, 100:135].any()


def test_wearer_shadow_keeps_dark_band_touching_object_only():
    from preserve.effects import detect_wearer_shadow

    frame = np.full((120, 120, 3), 200, np.uint8)
    obj = np.zeros((120, 120), bool)
    obj[20:50, 30:90] = True  # the cap
    parent = np.zeros((120, 120), bool)
    parent[20:110, 25:95] = True  # the head below it
    frame[50:58, 30:90] = 120  # brim shadow band right under the cap
    frame[50:53, 30:90] = 70  # contact shadow: as dark as a brow, but touching the cap
    frame[64:68, 40:80] = 40  # eyebrows: far darker than shadow, beyond the contact zone
    frame[80:84, 40:80] = 60  # more dark features further down
    frame[25:45, 25:30] = 60  # dark hair beside the cap: not shadow
    shadow = detect_wearer_shadow(frame, obj, parent)
    assert shadow[50:56, 40:80].all()
    assert not shadow[64:68, 40:80].any()
    assert not shadow[25:45, 25:30].any()
    assert not shadow[80:84, 40:80].any()
    assert not shadow[obj].any()
    assert not detect_wearer_shadow(frame, obj, np.zeros_like(parent)).any()
