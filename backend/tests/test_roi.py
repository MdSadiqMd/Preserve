"""ROI crop selection for generative renders (pipeline._roi_box / _render_in_roi)."""

import numpy as np

from preserve.pipeline import EditPipeline


def test_roi_box_pads_snaps_and_respects_min_side():
    mask = np.zeros((3, 528, 960), np.uint8)
    mask[:, 20:120, 700:900] = 255
    y0, y1, x0, x1 = EditPipeline._roi_box(mask, (528, 960, 3))
    assert (y1 - y0) % 16 == 0 and (x1 - x0) % 16 == 0
    assert y1 - y0 >= 448 and x1 - x0 >= 448
    assert y0 <= 20 and y1 >= 120 and x0 <= 700 and x1 >= 900
    assert 0 <= y0 and y1 <= 528 and 0 <= x0 and x1 <= 960


def test_roi_box_declines_regions_spanning_the_frame():
    mask = np.zeros((2, 528, 960), np.uint8)
    mask[:, 10:518, 10:950] = 255
    assert EditPipeline._roi_box(mask, (528, 960, 3)) is None
    assert EditPipeline._roi_box(np.zeros((2, 528, 960), np.uint8), (528, 960, 3)) is None


def test_render_in_roi_pastes_back_only_the_crop():
    frames = [np.full((528, 960, 3), 50, np.uint8) for _ in range(2)]
    mask = np.zeros((2, 528, 960), np.uint8)
    mask[:, 100:200, 100:300] = 255
    seen = {}

    def render(crop_frames, crop_masks, box):
        seen["shape"] = crop_frames[0].shape
        assert crop_masks.shape[1:] == crop_frames[0].shape[:2]
        return [np.full_like(f, 200) for f in crop_frames]

    out, stats = EditPipeline()._render_in_roi(frames, mask, render)
    x0, y0, x1, y1 = stats["roi"]
    assert seen["shape"] == (y1 - y0, x1 - x0, 3)
    assert (out[0][y0:y1, x0:x1] == 200).all()
    assert out[0][527, 959, 0] == 50 and x1 < 959 and y1 < 527


def test_replacement_footprint_keeps_only_the_attached_object(monkeypatch):
    region = np.zeros((200, 200), bool)
    region[80:120, 60:140] = True  # the car matte
    heat = np.zeros((200, 200), np.float32)
    heat[60:125, 55:145] = 0.9  # the taxi: taller roof above the matte
    heat[10:30, 10:40] = 0.9  # unrelated object far away

    class Grounder:
        def relevance(self, frames, phrase):
            return heat[None]

    monkeypatch.setattr("preserve.groundseg.get_grounder", lambda: Grounder())
    footprint = EditPipeline._replacement_footprint(
        np.zeros((200, 200, 3), np.uint8), region, "a yellow taxi"
    )
    assert footprint[60:80, 70:130].all()
    assert not footprint[region].any()
    assert not footprint[10:30, 10:40].any()
