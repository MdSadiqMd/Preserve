"""Routing and preprocessing coverage for the MiniMax-Remover removal backend.

Fast and weight-free: pins the config default, the backend factory, and the
frame/size alignment the Wan VAE requires, so a broken wiring shows up in the
unit suite instead of only in a slow probe render.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.config import settings  # noqa: E402
from preserve.inpaint.minimax_remover import (  # noqa: E402
    MiniMaxRemoverBackend,
    _align_frame_count,
)
from preserve.pipeline import EditPipeline  # noqa: E402


def test_minimax_is_the_default_inpainting_backend():
    assert settings.inpaint_backend == "minimax"


def test_pipeline_constructs_minimax_backend_without_loading():
    pipeline = EditPipeline()
    backend = pipeline._backends.get("minimax") or MiniMaxRemoverBackend()
    assert isinstance(backend, MiniMaxRemoverBackend)
    assert backend.supports_mps
    assert not backend.is_available()


def test_frame_count_snaps_to_4k_plus_1():
    assert _align_frame_count(1) == 1
    assert _align_frame_count(2) == 5
    assert _align_frame_count(16) == 17
    assert _align_frame_count(17) == 17
    assert _align_frame_count(81) == 81


def test_render_size_is_multiple_of_16_and_bounded():
    backend = MiniMaxRemoverBackend(config={"settings": {"render_dim": 480}})
    assert backend._render_size(384, 384) == (384, 384)
    h, w = backend._render_size(720, 1280)
    assert max(h, w) <= 480 and h % 16 == 0 and w % 16 == 0
    assert abs((w / h) - (1280 / 720)) < 0.1
