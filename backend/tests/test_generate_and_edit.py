"""End-to-end loop: generate a video, edit one region of it, then score the edit.

This is the product's whole contract in one file:

  1. generate a clip from a text prompt and lock it as an immutable source
  2. ask for a localized change in plain language
  3. verify only the authorized region changed, exactly (validated-solution.md 10.3)
  4. score the result and require a high score

Run directly: uv run python tests/test_generate_and_edit.py
"""

import json
import sys
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.config import settings  # noqa: E402
from preserve.edits.classify import EditOperation, classify_edit  # noqa: E402
from preserve.generate.service import generate_to_path  # noqa: E402
from preserve.mask import compute_allowed_region  # noqa: E402
from preserve.models import (  # noqa: E402
    EditJob,
    EditRequest,
    EditType,
    GenerateRequest,
    JobStatus,
    MaskDefinition,
    MaskType,
    TimeRange,
)
from preserve.pipeline import EditPipeline  # noqa: E402
from preserve.refine import get_refiner  # noqa: E402
from preserve.score import EditScore, extended_audit, score_edit  # noqa: E402
from preserve.segment import get_segmenter  # noqa: E402
from preserve.video import extract_frames, probe_video  # noqa: E402

DATA = Path("/Users/sadiq/Developer/preserve/data")
# Per-edit artefacts are named <clip>-<op>.mp4 (playable), <clip>-<op>-master.mp4
# (lossless, carries the guarantee), and a comparison PNG.

# Clips are rendered with the configured generator's recipe (Wan2.2: 720p@24fps);
# only the frame count is bounded so the loop stays runnable on a laptop.
GENERATE_FRAMES = 33
# Each clip carries the edits that exercise it. The car covers the three rungs
# of the hierarchy in validated-solution.md 3.3; each has its own bar because
# the methods differ in kind: a tracked matte is exact, propagation reconstructs
# from real pixels, and diffusion re-samples appearance. The boy covers the
# attached-object removal edge case (cap on a head: the hidden surface is the
# head, never the background, so the plate must stand down).
CLIPS = [
    (
        "generated",
        "a single red sports car driving on an empty highway, bright daylight, wide shot",
        [
            ("make the car blue", EditOperation.RECOLOR, 90.0),
            ("remove the car", EditOperation.REMOVE, 75.0),
            # Masked video diffusion still drifts in identity between frames;
            # this bar is deliberately lower and the score reports the drift.
            ("replace the car with a yellow taxi", EditOperation.REPLACE, 60.0),
        ],
    ),
    (
        "boy",
        "a young boy wearing a red baseball cap, standing in a sunny park, looking at the "
        "camera and smiling, medium shot, natural daylight, photorealistic",
        [("remove his cap", EditOperation.REMOVE, 70.0)],
    ),
]


def write_comparison(sources, outputs, dest: Path, indices=(0, 5, 10, 15)) -> None:
    rows = []
    for index in indices:
        if index >= len(sources):
            continue
        left = cv2.cvtColor(sources[index], cv2.COLOR_RGB2BGR)
        right = cv2.cvtColor(outputs[index], cv2.COLOR_RGB2BGR)
        divider = np.full((left.shape[0], 4, 3), (0, 255, 255), np.uint8)
        rows.append(np.hstack([left, divider, right]))
    if rows:
        cv2.imwrite(str(dest), np.vstack(rows))


def main() -> int:
    started = time.time()
    results: list[tuple[str, EditScore]] = []
    for name, generate_prompt, cases in CLIPS:
        results.extend(run_clip(name, generate_prompt, cases))

    print(f"\nTOTAL {time.time() - started:.0f}s")
    print("\nsummary")
    for prompt, score in results:
        print(f"  {score.total:5.1f}  {score.grade:10s} {prompt}")
    print("PASSED\n")
    return 0


def run_clip(name: str, generate_prompt: str, cases) -> list[tuple[str, EditScore]]:
    generated = DATA / f"{name}.mp4"
    print(f"\nGenerate: {generate_prompt!r}")
    print(f"Then {len(cases)} localized edits\n")

    # 1. Generate and lock the source asset.
    step = time.time()
    if generated.exists() and "--reuse" in sys.argv:
        meta = probe_video(generated)
        sidecar = generated.with_suffix(".json")
        if sidecar.exists():
            meta.generation = json.loads(sidecar.read_text())
        print(f"Reusing {generated.name}")
    else:
        meta = generate_to_path(
            GenerateRequest(prompt=generate_prompt, num_frames=GENERATE_FRAMES, seed=42),
            generated,
        )
        print(f"Generated in {time.time() - step:.0f}s")

    print(f"  {meta.width}x{meta.height} @ {meta.fps}fps, {meta.frame_count} frames")
    print(f"  sha256={meta.file_hash[:16]} -> {generated.name}")
    assert meta.frame_count >= 8, "generated clip is too short to edit"

    sources = extract_frames(generated)
    segmenter = get_segmenter()
    if not segmenter.is_available():
        segmenter.load()

    results: list[tuple[str, EditScore]] = []

    for prompt, expected_operation, min_score in cases:
        print(f"\n--- {prompt!r}")

        spec = classify_edit(prompt)
        assert spec.operation is expected_operation, (
            f"{prompt!r} routed to {spec.operation.value}, expected {expected_operation.value}"
        )
        print(f"    operation: {spec.operation.value} — {spec.describe()}")

        step = time.time()
        job = EditJob(
            id=uuid4(),
            request=EditRequest(
                video_id=meta.id,
                edit_type=EditType.INPAINT,
                time_range=TimeRange(start_ms=0, end_ms=meta.duration_ms),
                mask=MaskDefinition(
                    mask_type=MaskType.SEGMENTATION,
                    segmentation_prompt=prompt,
                    dilation_px=6,
                    feather_px=3,
                ),
                prompt=prompt,
                denoise_strength=0.8,
                context_frames=8,
            ),
        )
        result = EditPipeline().process(job, meta)
        assert result.status is JobStatus.COMPLETED, f"pipeline failed: {result.error}"

        stats = result.result["mask_stats"]
        report = result.result["preservation_report"]
        print(
            f"    {time.time() - step:.0f}s via {stats.get('method')} "
            f"(generative={stats.get('generative')})"
        )
        print(
            f"    pipeline preservation: {'PASS' if report['passed'] else 'FAIL'} "
            f"({report['changed_pixels_outside_mask']} outside)"
        )
        assert report["passed"], "preservation failed inside the pipeline"

        # Keep both artefacts: the lossless master carries the guarantee, the
        # derivative is what a browser can play.
        master = Path(result.result["master_path"])
        tag = spec.operation.value
        derivative_copy = DATA / f"{name}-{tag}.mp4"
        master_copy = DATA / f"{name}-{tag}-master.mp4"
        derivative_copy.write_bytes(Path(result.result["output_path"]).read_bytes())
        master_copy.write_bytes(master.read_bytes())

        # Judge the master against the exact allowed region the pipeline
        # composited and verified against (shipped as .allowed.npy alongside
        # the master). Independent re-derivation is kept only as a fallback:
        # SAM/YOLO are nondeterministic across processes (MPS), and a
        # re-derived lookalike false-fails the gate on fringe pixels.
        outputs = extract_frames(master_copy)
        assert len(outputs) == len(sources), (
            f"frame count changed: {len(sources)} -> {len(outputs)}"
        )
        shipped = Path(result.result.get("allowed_path", ""))
        if shipped.exists():
            allowed = np.load(shipped).astype(bool)
            assert allowed.shape == (len(sources), meta.height, meta.width), allowed.shape
            print("    audit mask: authoritative .allowed.npy from pipeline")
        else:
            proc_width = min(960, meta.width)
            scale = proc_width / meta.width
            small = [
                cv2.resize(f, (proc_width, int(f.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                for f in sources
            ]
            hug_object = spec.operation is not EditOperation.REMOVE
            core, keepout, _ = segmenter.segment_frames(small, spec.target, hug_object=hug_object)
            # The pipeline refines masks with SAM 2; the independent check must share
            # the policy or its allowed region is smaller than what was actually
            # edited and preservation would be judged against the wrong region.
            if settings.get_refinement_config().get("settings", {}).get("enabled", False):
                core, _ = get_refiner().refine_sequence(small, core)
            # Pipeline also applies temporal stabilization to masks
            from preserve.edits.coherence import stabilize_mask_sequence

            core = stabilize_mask_sequence(core, hug_object=hug_object)
            # For removal, pipeline also extends mask with detected shadows/reflections
            if not hug_object:
                from preserve.effects import build_effect_mask, extend_mask_with_effects

                effect_mask = build_effect_mask(small, core)
                core = extend_mask_with_effects(core, effect_mask)
            target_size = (meta.width, meta.height)
            core_full = np.stack(
                [cv2.resize(m, target_size, interpolation=cv2.INTER_NEAREST) for m in core]
            )
            keepout_full = np.stack(
                [
                    cv2.resize(m, target_size, interpolation=cv2.INTER_NEAREST)
                    for m in keepout.astype(np.uint8)
                ]
            ).astype(bool)
            # Same per-operation dilation the pipeline uses: generative ops grow to
            # 8px so old-object residue is authorized; recolour stays at 6px.
            dilation = 8 if spec.operation is not EditOperation.RECOLOR else 6
            allowed = compute_allowed_region(core_full, int(dilation / scale), keepout_full)
            print("    audit mask: re-derived (legacy path, no shipped matte)")
        score = score_edit(
        sources,
        outputs,
        allowed,
        expected_color=spec.result_color,
        tolerance=0,
        removal_target=spec.target_phrase if spec.operation is EditOperation.REMOVE else None,
    )
        print("    " + score.summary().replace("\n", "\n    "))
        audit = extended_audit(sources, outputs, allowed, prompt=prompt)
        for key, value in audit.items():
            note = f"! {value}" if key.endswith("_note") else f"  {key:26s} {value}"
            print("   ", note)
        results.append((prompt, score))

        write_comparison(sources, outputs, DATA / f"{name}-{tag}-comparison.png")

        assert score.preservation_passed, (
            f"{prompt!r}: preservation gate failed on the delivered master"
        )
        assert score.total >= min_score, (
            f"{prompt!r}: score {score.total:.1f} below its {min_score} bar\n{score.summary()}"
        )

    return results


if __name__ == "__main__":
    sys.exit(main())
