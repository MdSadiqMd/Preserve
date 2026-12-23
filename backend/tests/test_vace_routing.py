"""Routing-level tests for task-specific diffusion overrides (VACE).

The REMOVE→diffusion pipeline branch previously had zero unit coverage: a
crashing first render still showed a green suite because only slow probes
exercise it. These tests stub the model call and assert the override
plumbing, fast and deterministic.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.edits.vace import VACEReplacer  # noqa: E402


def _stubbed_replacer(**overrides):
    replacer = VACEReplacer.__new__(VACEReplacer)
    replacer._pipe = object() # truthy: skips checkpoint load
    replacer._settings = {
        "num_inference_steps": 30,
        "guidance_scale": 6.0,
        "seed": 12345,
        "conditioning_scale": 1.0,
        "color_evidence_min": 0.0,
        "max_rerolls": 0,
        "use_reference_pass": True,
        "use_cfg_zero_star": False,
        "use_temporal_consistency": False,
        "use_prompt_enhancement": False,
        "negative_prompt": "blurry",
    }
    replacer._settings.update(overrides)
    replacer._config = {"model": "test", "name": "test"}
    replacer.name = "test"
    captured = {}

    def fake_run(*args, **kwargs):
        captured["steps"] = args[7]
        captured["guidance"] = args[8]
        captured["seed"] = args[10]
        return np.zeros((9, 48, 64, 3), dtype=np.float32)

    replacer._run_pipeline = fake_run
    return replacer, captured


def _clip():
    frames = [np.full((48, 64, 3), 120, dtype=np.uint8) for _ in range(2)]
    masks = np.zeros((2, 48, 64), dtype=np.uint8)
    masks[:, 8:40, 8:56] = 255
    return frames, masks


def test_remove_task_uses_removal_overrides():
    replacer, captured = _stubbed_replacer(
        removal_guidance_scale=7.5, removal_num_inference_steps=40
    )
    frames, masks = _clip()
    candidates, _ = replacer.replace_sequence(
        frames, masks, "empty highway with no car", "car", task="remove"
    )
    assert captured["guidance"] == 7.5
    assert captured["steps"] == 40
    assert len(candidates) == 2


def test_replace_task_ignores_removal_overrides():
    replacer, captured = _stubbed_replacer(
        removal_guidance_scale=7.5, removal_num_inference_steps=40
    )
    frames, masks = _clip()
    replacer.replace_sequence(frames, masks, "a yellow taxi", None)
    assert captured["guidance"] == 6.0
    assert captured["steps"] == 30

def test_null_overrides_fall_back_to_shared_values():
    replacer, captured = _stubbed_replacer(
        removal_guidance_scale=None, removal_num_inference_steps=None,
        removal_seed=None,
    )
    frames, masks = _clip()
    replacer.replace_sequence(frames, masks, "empty highway", None, task="remove")
    assert captured["guidance"] == 6.0
    assert captured["steps"] == 30
    assert captured["seed"] == 12345


def test_remove_task_uses_removal_seed():
    replacer, captured = _stubbed_replacer(removal_seed=2024)
    frames, masks = _clip()
    replacer.replace_sequence(frames, masks, "empty highway", None, task="remove")
    assert captured["seed"] == 2024
    replacer2, captured2 = _stubbed_replacer(removal_seed=2024)
    replacer2.replace_sequence(frames, masks, "a yellow taxi", None)
    assert captured2["seed"] == 12345


def test_remove_task_skips_reference_pass():
    """Swap-Anything anchors an object identity; on a removal render that
    biases toward keeping the object. Even a color-bearing removal prompt
    must render a single pass."""
    replacer, _ = _stubbed_replacer()
    def fail_ref(*args, **kwargs):
        raise AssertionError("reference pass must not run for removal")
    replacer._reference_pass = fail_ref
    frames, masks = _clip()
    candidates, _ = replacer.replace_sequence(
        frames, masks, "remove the red car", None, task="remove"
    )
    assert len(candidates) == 2


def test_partial_anchor_keeps_only_carried_pixels():
    import numpy as np

    from preserve.edits.vace import VACEReplacer

    replacer = VACEReplacer()
    frames = [np.full((32, 32, 3), 10, np.uint8) for _ in range(2)]
    masks = np.zeros((2, 32, 32), np.uint8)
    masks[:, 8:24, 8:24] = 255
    anchor = np.full((32, 32, 3), 200, np.uint8)
    keep = np.ones((32, 32), bool)
    keep[8:24, 8:16] = False  # left half of the region was not carried
    src, mask_images = replacer._build_vace_inputs(frames, masks, {0: (anchor, keep), 1: (anchor, None)})
    m0 = np.asarray(mask_images[0])
    assert (m0[8:24, 8:16] == 255).all() and (m0[8:24, 16:24] == 0).all()
    assert (np.asarray(mask_images[1]) == 0).all()
    assert (np.asarray(src[1].convert("RGB")) == 200).all()
