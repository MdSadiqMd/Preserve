"""Routing tests for the step-4 cascade (VACE refinement of unknown pixels).

_reconstruct_background blends plate fills over a fallback; pixels with no
trusted plate coverage should be re-rendered by video diffusion conditioned
on the plate surroundings (DiffuEraser cascade), and diffusion errors must
fail soft back to the propagation fill. The replacer is stubbed so these
run at unit speed.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import preserve.pipeline as pipeline_module  # noqa: E402
from preserve.pipeline import EditPipeline  # noqa: E402

H, W = 48, 64


def _static_clip(n=6, block_x=10):
    """Flat gray clip with a static dark block; background never exposed
    behind the block, so the plate reports no coverage there."""
    frames, masks = [], []
    for _ in range(n):
        frame = np.full((H, W, 3), 100, dtype=np.uint8)
        frame[10:30, block_x : block_x + 20] = (20, 20, 20)
        frames.append(frame)
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[10:30, block_x : block_x + 20] = 255
        masks.append(mask)
    return frames, np.stack(masks)


def _run_reconstruct(frames, edit_mask, occupancy, fallback, stub=None, **kw):
    calls = {}

    class StubReplacer:
        def replace_sequence(self, f, m, prompt, negative, task="replace"):
            calls["count"] = calls.get("count", 0) + 1
            calls["mask_sum"] = int((m > 0).sum())
            calls["prompt"] = prompt
            calls["task"] = task
            if stub is not None:
                raise stub
            return [np.full_like(x, 200) for x in f], {"backend": "stub"}
    import preserve.pipeline as pm
    original = pm.get_replacer
    pm.get_replacer = lambda: StubReplacer()
    try:
        out, stats = EditPipeline()._reconstruct_background(
            frames, edit_mask, occupancy, fallback, **kw
        )
    finally:
        pm.get_replacer = original
    _ = pipeline_module # keep import used
    return out, stats, calls


def test_cascade_fires_on_unknown_pixels():
    frames, masks = _static_clip()
    fallback = [f.copy() for f in frames]
    out, stats, calls = _run_reconstruct(
        frames,
        masks,
        np.zeros_like(masks),
        fallback,
        refine_prompt="empty road",
        refine_negative="car",
        refine_enabled=True,
    )
    assert calls.get("count") == 1
    assert calls.get("task") == "remove"
    assert stats["cascade_ran"] is True


def test_cascade_skipped_without_prompt():
    frames, masks = _static_clip()
    fallback = [f.copy() for f in frames]
    out, stats, calls = _run_reconstruct(frames, masks, np.zeros_like(masks), fallback)
    assert calls.get("count", 0) == 0
    assert stats["cascade_ran"] is False
    assert np.array_equal(np.asarray(out[0]), np.asarray(fallback[0]))


def test_cascade_off_by_default_despite_prompt():
    """Production default is opt-in: prompt alone must not trigger a diffusion
    render (costly on long clips with zero measured gain on the audit clip)."""
    frames, masks = _static_clip()
    fallback = [f.copy() for f in frames]
    out, stats, calls = _run_reconstruct(
        frames, masks, np.zeros_like(masks), fallback, refine_prompt="empty road"
    )
    assert calls.get("count", 0) == 0
    assert stats["cascade_ran"] is False
    assert np.array_equal(np.asarray(out[0]), np.asarray(fallback[0]))


def test_cascade_fail_soft_on_diffusion_error():
    frames, masks = _static_clip()
    fallback = [f.copy() for f in frames]
    out, stats, calls = _run_reconstruct(
        frames,
        masks,
        np.zeros_like(masks),
        fallback,
        stub=RuntimeError("model down"),
        refine_prompt="empty road",
        refine_enabled=True,
    )
    assert calls.get("count") == 1
    assert stats["cascade_ran"] is False
    assert np.array_equal(np.asarray(out[0]), np.asarray(fallback[0]))


def test_cascade_skipped_beyond_single_shot_capacity():
    """Windowed VACE over long clips OOM-kills this hardware (SIGKILL,
    uncatchable — measured on 171 frames), so the cascade refuses long
    clips up front instead of dying mid-render."""
    frames, masks = _static_clip()
    frames = frames * 15 # 90 frames > 81-frame single-shot window
    masks = np.concatenate([masks] * 15, axis=0)
    fallback = [f.copy() for f in frames]
    out, stats, calls = _run_reconstruct(
        frames, masks, np.zeros_like(masks), fallback,
        refine_prompt="empty road", refine_enabled=True,
    )
    assert calls.get("count", 0) == 0
    assert stats["cascade_ran"] is False


def test_removal_prompt_never_names_target():
    """Audit find (2026-09-04): the fallback template interpolated the
    target phrase ("...where the blue cars ... was"), and the diffusion
    fill painted a blue ghost blob. An inpainting model fills WITH the
    positive prompt, so the target lives in the negative prompt only."""
    from preserve.edits.classify import EditOperation, EditSpec
    from preserve.prompt import TargetSpec
    spec = EditSpec(
        operation=EditOperation.REMOVE,
        target=TargetSpec(raw_prompt="blue cars"),
        target_phrase="blue cars",
    )
    prompt = EditPipeline._removal_prompt(spec, None)
    assert "car" not in prompt.lower()
    assert "vehicle" in prompt.lower() # negation context only
    from preserve.edits.replace import _prompt_color
    assert _prompt_color(prompt) is None

