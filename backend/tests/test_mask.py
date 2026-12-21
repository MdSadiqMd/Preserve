"""Tests for mask operations."""

import numpy as np

from preserve.mask import (
    compute_allowed_region,
    compute_protected_region,
    create_mask_from_box,
    dilate_mask,
    feather_mask,
)
from preserve.models import BoundingBox


def test_create_mask_from_box():
    """Box mask creates correct binary region."""
    box = BoundingBox(x=0.25, y=0.25, width=0.5, height=0.5, frame=0)

    masks = create_mask_from_box(box, width=100, height=100, frame_count=5)

    assert masks.shape == (5, 100, 100)
    assert masks[0, 50, 50] == 255
    assert masks[0, 10, 10] == 0
    assert masks[4, 50, 50] == 255


def test_dilate_mask():
    """Dilation expands mask region."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[45:55, 45:55] = 255

    dilated = dilate_mask(mask, pixels=5)

    assert dilated[40, 50] == 255
    assert dilated[30, 50] == 0


def test_feather_mask():
    """Feathering creates soft edges."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:60, 40:60] = 255

    feathered = feather_mask(mask, pixels=5)

    assert feathered[50, 50] > 0.9
    assert 0 < feathered[40, 50] < 1
    assert feathered[30, 50] < 0.1


def test_allowed_protected_complement():
    """Allowed and protected regions are complements."""
    mask = np.zeros((10, 100, 100), dtype=np.uint8)
    mask[:, 40:60, 40:60] = 255

    allowed = compute_allowed_region(mask, dilation_px=2)
    protected = compute_protected_region(allowed)

    assert np.all(allowed != protected)
    assert np.all(allowed | protected)


def test_temporal_max_pool_covers_flicker():
    """A pixel masked in frames 0 and 2 but missed in 1 must be covered in
    all three: otherwise the object flashes at full opacity for one frame."""
    from preserve.segment import temporal_max_pool

    masks = np.zeros((3, 8, 8), dtype=np.uint8)
    masks[0, 2:5, 2:5] = 255
    masks[2, 2:5, 2:5] = 255
    pooled = temporal_max_pool(masks, radius=1)
    assert pooled[1, 3, 3] == 255
    assert pooled[0, 3, 3] == 255
    assert pooled[2, 3, 3] == 255
    assert pooled[1, 0, 0] == 0


def test_temporal_max_pool_zero_radius_noop():
    from preserve.segment import temporal_max_pool

    masks = np.zeros((2, 4, 4), dtype=np.uint8)
    masks[0, 1, 1] = 255
    out = temporal_max_pool(masks, radius=0)
    assert out[1, 1, 1] == 0


def test_grow_by_object_colour_follows_the_rim_not_the_skin():
    from preserve.mask import grow_by_object_colour

    frame = np.full((100, 100, 3), (200, 160, 130), np.uint8)  # skin
    frame[40:60, 20:80] = (220, 30, 30)  # red frame bar, 20px tall
    mask = np.zeros((1, 100, 100), np.uint8)
    mask[0, 44:56, 24:76] = 255  # segmentation under-covers the bar by 4px
    grown, added = grow_by_object_colour([frame], mask, ring_px=8)
    assert added > 0
    assert (grown[0, 40:60, 20:80] > 0).mean() > 0.95
    assert not (grown[0, 70:, :] > 0).any() and not (grown[0, :30, :] > 0).any()


def test_replace_alpha_is_opaque_inside_the_object(monkeypatch):
    from preserve import mask as mask_module
    from preserve.models import MaskDefinition, MaskType

    frames = [np.full((64, 64, 3), 120, np.uint8) for _ in range(2)]
    core = np.zeros((2, 64, 64), np.uint8)
    core[:, 16:48, 16:48] = 255
    monkeypatch.setattr(mask_module, "create_mask_from_prompt", lambda *a, **k: (core, None, {}))
    monkeypatch.setattr(
        "preserve.alpha_propagation.build_alpha_with_transparency",
        lambda frames, dilated: (dilated > 0).astype(np.float32) * 0.4,
    )
    definition = MaskDefinition(
        mask_type=MaskType.SEGMENTATION, segmentation_prompt="car", dilation_px=4, feather_px=2
    )
    _, alpha, _, _ = mask_module.process_mask(definition, 64, 64, 2, frames=frames, hug_object=True)
    assert (alpha[:, 24:40, 24:40] == 1.0).all()
    assert alpha[0, 17, 17] < 1.0


def test_touching_hand_joins_only_hands_that_touch_the_target(monkeypatch):
    from preserve import mask as mask_module

    frames = [np.zeros((80, 80, 3), np.uint8)] * 3
    masks = np.zeros((3, 80, 80), np.uint8)
    masks[:, 20:40, 30:50] = 255  # the popsicle
    heat = np.zeros((3, 80, 80), np.float32)
    heat[0, 40:60, 30:50] = 0.9  # hand right under it (frame 0 only)
    heat[0, 5:15, 60:75] = 0.9  # another hand far away
    heat[1, 48:66, 30:50] = 0.9  # frame 1: hand detected but no longer touching the matte
    parent = np.ones((3, 80, 80), bool)

    class Grounder:
        def relevance(self, frames, phrase):
            return heat

    monkeypatch.setattr("preserve.groundseg.get_grounder", lambda: Grounder())
    hand, added = mask_module._touching_hand(frames, masks, parent)
    assert added > 0
    assert (hand[0, 45:58, 32:48] > 0).all()
    assert not (hand[0, 5:15, 60:75] > 0).any()
    assert (hand[1, 50:64, 32:48] > 0).all()  # kept by overlap with frame 0's hand
    assert (hand[2, 52:62, 32:48] > 0).all()  # carried by flow to the frame with no detection


def test_grounder_keeps_every_strong_component(monkeypatch):
    from preserve.groundseg import ClipSegGrounder

    heat = np.zeros((3, 100, 100), np.float32)
    heat[:, 10:30, 10:30] = 0.9  # first cap
    heat[:, 10:30, 60:80] = 0.8  # second cap, nearly as strong
    heat[:, 80:95, 40:60] = 0.45  # weak texture patch
    heat[1, 10:30, 60:80] = 0.0  # second cap dips out for one frame
    grounder = ClipSegGrounder.__new__(ClipSegGrounder)
    grounder._model = object()
    grounder._settings = {"threshold": 0.4, "min_area_ratio": 0.002, "close_px": 0}
    grounder.name = "stub"
    monkeypatch.setattr(grounder, "relevance", lambda frames, phrase, batch_size=8: heat)
    frames = [np.zeros((100, 100, 3), np.uint8)] * 3
    masks, stats = grounder.segment_frames(frames, "caps", multiple=True)
    assert (masks[:, 15:25, 15:25] > 0).all() and (masks[:, 15:25, 65:75] > 0).all()
    assert not (masks[:, 80:95, 40:60] > 0).any()
    assert stats["components_per_frame"] == 2.0
    single, stats = grounder.segment_frames(frames, "cap", multiple=False)
    assert (single[:, 15:25, 15:25] > 0).all() and not (single[:, 15:25, 65:75] > 0).any()
    assert stats["components_per_frame"] == 1.0
    # Strongest instance at frame 2 only; frames 0-1 must follow it, not frame 0's favourite
    heat2 = heat.copy()
    heat2[:2, 10:30, 10:30] = 0.6
    heat2[2, 10:30, 60:80] = 0.95
    heat2[:, 10:30, 60:80] = np.maximum(heat2[:, 10:30, 60:80], 0.7)
    monkeypatch.setattr(grounder, "relevance", lambda frames, phrase, batch_size=8: heat2)
    tracked, _ = grounder.segment_frames(frames, "cap", multiple=False)
    assert (tracked[:, 15:25, 65:75] > 0).all() and not (tracked[:, 15:25, 15:25] > 0).any()


def test_matte_marks_survive_as_region_and_erase_values():
    from preserve.mask import BACKGROUND_SIDE_VALUE, ERASE_VALUES, INTERACTION_VALUE, SHADOW_VALUE, dilate_mask

    m = np.zeros((1, 20, 20), np.uint8)
    m[0, 5:10, 5:10] = 255
    m[0, 10:12, 5:10] = SHADOW_VALUE
    m[0, 2:5, 5:10] = BACKGROUND_SIDE_VALUE
    m[0, 12:14, 5:10] = INTERACTION_VALUE
    assert (dilate_mask(m, 1)[0, 2:14, 5:10] > 0).all()
    assert np.isin(m[0], ERASE_VALUES).sum() == 7 * 5
    assert INTERACTION_VALUE in ERASE_VALUES


def test_beyond_wearer_marks_the_side_bordering_background():
    from preserve.mask import _beyond_wearer

    region = np.zeros((60, 60), bool)
    region[20:40, 10:50] = True  # a brim: wide band
    parent = np.zeros((60, 60), bool)
    parent[30:60, 5:55] = True  # head/body below
    parent[16:44, 6:54] = True  # detector overshoot: the mask also covers the hat and a margin
    beyond = _beyond_wearer(region, parent)
    assert beyond[22, 12] and beyond[22, 47]  # brim ends over background
    assert not beyond[38, 30]  # bottom middle borders the head


def test_smooth_outline_rounds_jagged_edges_and_keeps_marks():
    from preserve.mask import SHADOW_VALUE, _smooth_outline

    m = np.zeros((1, 80, 80), np.uint8)
    m[0, 20:60, 20:60] = 255
    m[0, 60:64, 20:60] = SHADOW_VALUE
    m[0, 18:20, 30:32] = 255  # a 2px spike on the top edge
    out = _smooth_outline(m)
    assert not (out[0, 18:20, 30:32] > 0).any()
    assert (out[0, 61:63, 30:50] == SHADOW_VALUE).all()
    assert (out[0, 30:50, 30:50] == 255).all()
