"""Attached removal targets route to a prompted reveal fill, never to the background remover."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from uuid import uuid4  # noqa: E402

from preserve import pipeline as pipeline_module  # noqa: E402
from preserve.edits.classify import classify_edit  # noqa: E402
from preserve.models import (  # noqa: E402
    EditJob,
    EditRequest,
    EditType,
    MaskDefinition,
    MaskType,
    TimeRange,
)
from preserve.pipeline import EditPipeline  # noqa: E402


class _StubReplacer:
    def __init__(self):
        self.calls = []

    def replace_sequence(self, frames, masks, prompt, negative, task="replace"):
        self.calls.append({"prompt": prompt, "negative": negative, "task": task})
        return list(frames), {"backend": "stub"}


def _job(prompt):
    return EditJob(
        id=uuid4(),
        request=EditRequest(
            video_id="v",
            edit_type=EditType.INPAINT,
            time_range=TimeRange(start_ms=0, end_ms=1000),
            mask=MaskDefinition(mask_type=MaskType.SEGMENTATION, segmentation_prompt=prompt),
            prompt=prompt,
        ),
    )


def test_attached_removal_uses_reveal_task(monkeypatch):
    stub = _StubReplacer()
    monkeypatch.setattr(pipeline_module, "get_replacer", lambda: stub)
    frames = [np.full((48, 64, 3), 100, np.uint8) for _ in range(2)]
    masks = np.zeros((2, 48, 64), np.uint8)
    masks[:, 10:20, 20:40] = 255
    spec = classify_edit("remove his cap")
    candidates, stats = EditPipeline()._produce_candidate(
        _job("remove his cap"),
        spec,
        frames,
        masks,
        _job("remove his cap").request,
        None,
        reveal_parent="person",
    )
    assert len(candidates) == 2
    assert stats["method"] == "masked-diffusion-reveal"
    assert stub.calls[0]["task"] == "reveal"
    assert "cap" in stub.calls[0]["negative"]
    assert "without any cap" in stub.calls[0]["prompt"]


def test_reveal_prompt_keeps_subject_and_drops_target_clause():
    spec = classify_edit("remove his cap")
    scene = "a young boy wearing a red baseball cap, standing in a park, smiling"
    prompt = EditPipeline._reveal_prompt(spec, scene, "person")
    assert prompt.startswith("a young boy, standing in a park, smiling")
    assert "baseball" not in prompt
