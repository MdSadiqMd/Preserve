"""End-to-end pipeline check against the real sample footage.

Runs the same code path the API uses, writes the result next to the input, and
asserts on removal completeness, fill sharpness, preservation, and audio.

Run directly: uv run python tests/test_sample_video.py
"""

import sys
import time
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.models import (  # noqa: E402
    EditJob,
    EditRequest,
    EditType,
    JobStatus,
    MaskDefinition,
    MaskType,
    TimeRange,
)
from preserve.pipeline import EditPipeline  # noqa: E402
from preserve.prompt import parse_prompt  # noqa: E402
from preserve.segment import get_segmenter  # noqa: E402
from preserve.video import extract_frames, has_audio_stream, probe_video  # noqa: E402

DATA = Path("/Users/sadiq/Developer/preserve/data")
SAMPLE = DATA / "sample-5s.mp4"
OUTPUT = DATA / "sample-5s-output.mp4"
COMPARISON = DATA / "sample-5s-comparison.png"
PROMPT = "remove blue cars in the video and keep the trucks intact"


def count_targets(path: Path, prompt: str, width: int = 960) -> dict:
    """Re-run detection on a video to measure what is actually still present."""
    frames = [
        cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1])))
        for f in extract_frames(path)
    ]
    segmenter = get_segmenter()
    if not segmenter.is_available():
        segmenter.load()
    _, _, stats = segmenter.segment_frames(frames, parse_prompt(prompt))
    return stats


def sharpness(path: Path, indices: list[int]) -> float:
    capture = cv2.VideoCapture(str(path))
    values = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if ok:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            values.append(cv2.Laplacian(gray, cv2.CV_64F).var())
    capture.release()
    return float(np.mean(values)) if values else 0.0


def write_comparison(source: Path, output: Path, dest: Path, indices: list[int]) -> None:
    src_cap, out_cap = cv2.VideoCapture(str(source)), cv2.VideoCapture(str(output))
    rows = []
    for index in indices:
        src_cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        out_cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok_a, a = src_cap.read()
        ok_b, b = out_cap.read()
        if not (ok_a and ok_b):
            continue
        h, w = a.shape[:2]
        y1, y2, x2 = int(h * 0.66), int(h * 0.96), int(w * 0.5)
        f = 220 / (y2 - y1)
        left = cv2.resize(a[y1:y2, :x2], (0, 0), fx=f, fy=f)
        right = cv2.resize(b[y1:y2, :x2], (0, 0), fx=f, fy=f)
        divider = np.full((left.shape[0], 5, 3), (0, 255, 255), np.uint8)
        rows.append(np.hstack([left, divider, right]))
    src_cap.release()
    out_cap.release()
    if rows:
        cv2.imwrite(str(dest), np.vstack(rows))


def main() -> int:
    if not SAMPLE.exists():
        print(f"ERROR: sample video not found at {SAMPLE}")
        return 1

    started = time.time()
    print(f"\nPrompt: {PROMPT!r}\n")

    meta = probe_video(SAMPLE)
    print(f"[1/5] Source {meta.width}x{meta.height} @ {meta.fps}fps, {meta.frame_count} frames")

    before = count_targets(SAMPLE, PROMPT)
    print(f"[2/5] Target present in source: {before['tracks_matched']} tracks, "
          f"{before['frames_with_detections']}/{meta.frame_count} frames")
    assert before["tracks_matched"] > 0, "prompt matches nothing in the source"

    job = EditJob(
        id=uuid4(),
        request=EditRequest(
            video_id=meta.id,
            edit_type=EditType.INPAINT,
            time_range=TimeRange(start_ms=0, end_ms=meta.duration_ms),
            mask=MaskDefinition(
                mask_type=MaskType.SEGMENTATION,
                segmentation_prompt=PROMPT,
                dilation_px=10,
                feather_px=4,
            ),
            prompt=PROMPT,
            denoise_strength=0.8,
            context_frames=8,
        ),
    )

    result = EditPipeline().process(job, meta)
    assert result.status == JobStatus.COMPLETED, f"pipeline failed: {result.error}"

    stats = result.result["mask_stats"]
    report = result.result["preservation_report"]
    print(f"[3/5] Edited {stats['tracks_matched']}/{stats['tracks_total']} tracks "
          f"({stats['instances_protected']} protected, "
          f"{stats['instances_rejected_color']} wrong-colour)")
    print(f"       fill from real background: {stats.get('real_background_pct', 0)}% "
          f"of {stats.get('pixels_needing_fill', 0)} px")
    print(f"       preservation: {'PASSED' if report['passed'] else 'FAILED'} "
          f"({report['changed_pixels_outside_mask']} px changed outside mask)")
    assert report["passed"], "preservation verification failed"

    produced = Path(result.result["output_path"])
    OUTPUT.write_bytes(produced.read_bytes())

    after = count_targets(OUTPUT, PROMPT)
    print(f"[4/5] Target remaining in output: {after['tracks_matched']} tracks, "
          f"{after['frames_with_detections']} frames")
    assert after["tracks_matched"] == 0, (
        f"{after['tracks_matched']} target objects still detected in the output"
    )

    out_meta = probe_video(OUTPUT)
    indices = [10, 60, 110, 160]
    src_sharp = sharpness(SAMPLE, indices)
    out_sharp = sharpness(OUTPUT, indices)
    retained = out_sharp / src_sharp

    print(f"[5/5] Output {out_meta.width}x{out_meta.height} @ {out_meta.fps:.1f}fps, "
          f"audio={'yes' if has_audio_stream(OUTPUT) else 'no'}")
    print(f"       sharpness retained: {retained * 100:.1f}% "
          f"(source {src_sharp:.0f} -> output {out_sharp:.0f})")

    assert out_meta.width == meta.width and out_meta.height == meta.height, "resolution changed"
    assert abs(out_meta.fps - meta.fps) < 0.5, f"frame rate changed to {out_meta.fps}"
    assert has_audio_stream(OUTPUT) == has_audio_stream(SAMPLE), "audio track lost"
    assert retained > 0.90, f"output is too soft: only {retained * 100:.0f}% of source sharpness"

    write_comparison(SAMPLE, OUTPUT, COMPARISON, indices)
    print(f"       wrote {OUTPUT.name} and {COMPARISON.name}")
    print(f"\nTOTAL {time.time() - started:.1f}s — PASSED\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
