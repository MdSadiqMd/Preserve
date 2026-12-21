"""Seam match must be local: a two-tone ring gets per-side offsets, not one global shift."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.edits.coherence import match_boundary_color  # noqa: E402


def _two_tone_case():
    h, w = 96, 128
    source = np.zeros((h, w, 3), np.uint8)
    source[:, : w // 2] = 40
    source[:, w // 2 :] = 220
    region = np.zeros((h, w), bool)
    region[24:72, 24:104] = True
    generated = source.copy()
    # Left half of the fill came out 30 levels too bright; right half is exact.
    left_fill = region.copy()
    left_fill[:, w // 2 :] = False
    generated[left_fill] = 70
    return source, generated, region


def test_local_seam_offset_fixes_only_the_wrong_side():
    source, generated, region = _two_tone_case()
    (out,) = match_boundary_color([generated], [source], region[None], band_px=5)
    seam_left = out[40:56, 24, 0].astype(int)
    seam_right = out[40:56, 103, 0].astype(int)
    assert abs(seam_left.mean() - 40) < 3, seam_left.mean()
    assert abs(seam_right.mean() - 220) < 3, seam_right.mean()
    # The correction fades monotonically into the band.
    fade = out[48, 24:30, 0].astype(int)
    assert (np.diff(fade) >= 0).all() and fade[-1] == 70, fade
    # Core untouched, exterior untouched.
    assert (out[40:56, 40:60] == 70).all()
    assert (out[~region] == source[~region]).all()


def test_noop_without_region_or_band():
    source, generated, region = _two_tone_case()
    (out,) = match_boundary_color([generated], [source], region[None], band_px=0)
    assert (out == generated).all()
    (out,) = match_boundary_color([generated], [source], np.zeros_like(region)[None])
    assert (out == generated).all()


def test_interior_mode_harmonises_the_whole_fill_for_removal():
    source, generated, region = _two_tone_case()
    # A removal fill that came out 20 levels too bright everywhere.
    generated = source.copy()
    generated[region] = np.clip(generated[region].astype(int) + 20, 0, 255).astype(np.uint8)
    (band_only,) = match_boundary_color([generated], [source], region[None], band_px=5)
    (interior,) = match_boundary_color(
        [generated], [source], region[None], band_px=5, interior=True
    )
    core = (slice(40, 56), slice(40, 60), 0)
    assert abs(int(band_only[core].mean()) - 60) <= 2  # band mode leaves the core alone
    assert abs(int(interior[core].mean()) - 40) <= 3  # interior mode pulls it to the source
    assert (interior[~region] == source[~region]).all()


def test_warp_keyframe_fill_follows_translation():
    from preserve.edits.coherence import warp_keyframe_fill

    rng = np.random.default_rng(0)
    texture = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (0, 0), 2)
    source_from = texture.copy()
    source_to = np.roll(texture, 6, axis=1)  # scene shifts 6px right
    keyframe = source_from.copy()
    keyframe[40:80, 50:90] = (255, 0, 0)  # the fill
    region_to = np.zeros((120, 160), bool)
    region_to[40:80, 56:96] = True
    anchor, carried = warp_keyframe_fill(keyframe, source_from, source_to, region_to)
    assert carried[45:75, 62:90].all()
    inside = anchor[45:75, 62:90]
    assert (inside[..., 0] > 200).mean() > 0.9 and (inside[..., 1] < 60).mean() > 0.9
    assert np.array_equal(anchor[~region_to], source_to[~region_to])


def test_transfer_surface_detail_adds_texture_only_inside_region():
    from preserve.edits.coherence import transfer_surface_detail

    rng = np.random.default_rng(3)
    source = (128 + rng.normal(0, 12, (120, 120, 3))).clip(0, 255).astype(np.uint8)
    fill = np.full((120, 120, 3), 128, np.uint8)
    region = np.zeros((120, 120), bool)
    region[40:80, 40:80] = True
    donor = ~region
    out = transfer_surface_detail(fill, source, region, donor)
    assert out[region].astype(np.float32).std() > 2
    assert (out[~region] == 128).all()
