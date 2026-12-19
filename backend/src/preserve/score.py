"""Score an edit against the guarantees the architecture is supposed to provide.

validated-solution.md 10.5 is explicit that PSNR/SSIM-style summaries "can hide
isolated changed pixels" and that strict preservation needs direct equality. So
this module keeps the two concerns separate:

Preservation is a pass/fail gate, checked by exact comparison, not scored.
Quality is scored, and only over things a metric can legitimately judge:
  did the edit actually happen, is it localised, is it temporally stable, and did
  the untouched area keep its detail.

A high score with a failed gate is still a failure.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass
class EditScore:
    total: float
    grade: str
    components: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    preservation_passed: bool = True

    def summary(self) -> str:
        lines = [f"score {self.total:.1f}/100  ({self.grade})"]
        for name, value in self.components.items():
            lines.append(f"  {name:22s} {value:5.1f}")
        for note in self.notes:
            lines.append(f"  ! {note}")
        return "\n".join(lines)


def _grade(total: float) -> str:
    if total >= 90:
        return "excellent"
    if total >= 80:
        return "good"
    if total >= 65:
        return "acceptable"
    if total >= 50:
        return "weak"
    return "failing"


def _laplacian_detail(image: NDArray[np.uint8]) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def score_edit(
    sources: list[NDArray[np.uint8]],
    outputs: list[NDArray[np.uint8]],
    allowed: NDArray[np.bool_],
    expected_color: str | None = None,
    tolerance: int = 0,
    removal_target: str | None = None,
) -> EditScore:
    """Score an edit given source frames, output frames, and the allowed region.

    allowed is the per-frame boolean region authorized to change.
    removal_target names the phrase a removal was meant to erase; the
    edit_applied term is then the residue-weighted change, because a
    repainted ghost changes every pixel (audit 2026-09-20: Lucy left the cap
    in place at residue 1.04 and still scored 99.3).
    """
    components: dict[str, float] = {}
    notes: list[str] = []

    protected = ~allowed

    # Gate: nothing outside the authorized region may differ.
    changed_outside = 0
    max_outside = 0
    for source, output, prot in zip(sources, outputs, protected, strict=True):
        diff = np.abs(output.astype(np.int32) - source.astype(np.int32))
        masked = diff[prot]
        if masked.size:
            changed_outside += int((masked > tolerance).sum())
            max_outside = max(max_outside, int(masked.max()))

    preservation_passed = changed_outside == 0
    if not preservation_passed:
        notes.append(
            f"{changed_outside} samples changed outside the allowed region "
            f"(max delta {max_outside}) — preservation gate FAILED"
        )

    # 1. Did the edit actually happen inside the region it was authorized for?
    edited_pixels = 0
    region_pixels = 0
    per_frame_change: list[float] = []
    for source, output, region in zip(sources, outputs, allowed, strict=True):
        if not region.any():
            continue
        diff = np.abs(output.astype(np.int32) - source.astype(np.int32)).sum(axis=2)
        changed = int((diff[region] > 12).sum())
        edited_pixels += changed
        region_pixels += int(region.sum())
        per_frame_change.append(changed / max(1, int(region.sum())))

    applied_ratio = edited_pixels / max(1, region_pixels)
    components["edit_applied"] = min(1.0, applied_ratio / 0.5) * 30
    if applied_ratio < 0.1:
        notes.append(f"only {applied_ratio * 100:.0f}% of the region changed — edit barely applied")
    if removal_target:
        from preserve.metrics import removal_residue

        residue = removal_residue(sources, outputs, allowed, removal_target)
        if residue is not None:
            # 0.1 residue (clean fill) keeps ~90%; 0.6+ (ghost) keeps nothing
            components["edit_applied"] *= float(np.clip((0.6 - residue) / 0.5, 0.0, 1.0))
            if residue > 0.6:
                notes.append(
                    f"region still reads {residue:.2f}x as '{removal_target}' — not removed"
                )

    # 2. Localisation: the changed area should sit inside the authorized region.
    # This is the perceptual counterpart to the exactness gate above.
    components["localization"] = 20.0 if preservation_passed else 0.0

    # 3a. Coverage stability: the fraction of the region being changed should not
    # swing frame to frame, which is what flicker looks like numerically.
    if len(per_frame_change) > 2:
        swing = float(np.std(per_frame_change))
        components["coverage_stability"] = max(0.0, 1.0 - swing / 0.25) * 10
        if swing > 0.2:
            notes.append(f"edit coverage varies {swing:.2f} across frames — possible flicker")
    else:
        components["coverage_stability"] = 10.0

    # 3b. Appearance stability: coverage can be perfectly steady while the edited
    # content is re-invented every frame. Per-frame generative editing drifts in
    # identity (validated-solution.md 5.2), and only comparing the region's
    # appearance across frames catches it. The source's own drift is the
    # baseline, so genuine subject motion is not counted against the edit.
    drift_ratio = _appearance_drift_ratio(sources, outputs, allowed)
    if drift_ratio is None:
        components["appearance_stability"] = 15.0
    else:
        components["appearance_stability"] = max(0.0, 1.0 - max(0.0, drift_ratio - 1.0)) * 15
        if drift_ratio > 1.5:
            notes.append(
                f"edited region changes {drift_ratio:.1f}x faster than the source did "
                "— identity drifts between frames"
            )

    # 4. Detail retention outside the edit: the untouched picture must not have
    # been softened by a round trip through resizing or re-encoding.
    src_detail = float(np.mean([_laplacian_detail(f) for f in sources]))
    out_detail = float(np.mean([_laplacian_detail(f) for f in outputs]))
    retention = out_detail / max(1e-6, src_detail)
    components["detail_retention"] = min(1.0, retention / 0.95) * 15
    if retention < 0.9:
        notes.append(f"output detail is {retention * 100:.0f}% of source — softened")

    # 5. Did the requested colour actually land, when one was requested?
    if expected_color is not None:
        hit = _color_hit_ratio(outputs, allowed, expected_color)
        components["color_match"] = min(1.0, hit / 0.5) * 10
        if hit < 0.25:
            notes.append(f"only {hit * 100:.0f}% of the region reads as {expected_color}")
    else:
        components["color_match"] = 10.0

    total = sum(components.values())
    if not preservation_passed:
        # The gate is not a weighted term; failing it invalidates the result.
        total = min(total, 45.0)

    return EditScore(
        total=total,
        grade=_grade(total),
        components=components,
        notes=notes,
        preservation_passed=preservation_passed,
    )


def _region_histogram(image: NDArray[np.uint8], region: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Normalised hue/saturation histogram of a masked region."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], region.astype(np.uint8), [30, 32], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def _appearance_drift_ratio(
    sources: list[NDArray[np.uint8]],
    outputs: list[NDArray[np.uint8]],
    allowed: NDArray[np.bool_],
) -> float | None:
    """How much faster the edited region changes frame-to-frame than the source.

    Returns None when too few frames share a region to compare. A value near 1.0
    means the edit is as temporally steady as the footage it replaced; large values
    mean the edited content is being re-invented each frame.
    """
    source_deltas: list[float] = []
    output_deltas: list[float] = []

    previous: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
    for source, output, region in zip(sources, outputs, allowed, strict=True):
        if region.sum() < 64:
            previous = None
            continue

        current = (
            _region_histogram(source, region),
            _region_histogram(output, region),
        )
        if previous is not None:
            # Correlation distance: 0 = identical appearance, 1 = unrelated.
            source_deltas.append(
                1.0 - float(cv2.compareHist(previous[0], current[0], cv2.HISTCMP_CORREL))
            )
            output_deltas.append(
                1.0 - float(cv2.compareHist(previous[1], current[1], cv2.HISTCMP_CORREL))
            )
        previous = current

    if len(output_deltas) < 2:
        return None

    source_drift = float(np.mean(source_deltas))
    output_drift = float(np.mean(output_deltas))

    # A floor keeps a perfectly static source from making any edit look unstable.
    return output_drift / max(source_drift, 0.05)


def _color_hit_ratio(
    outputs: list[NDArray[np.uint8]],
    allowed: NDArray[np.bool_],
    color: str,
) -> float:
    """Fraction of the edited region whose hue matches the requested colour."""
    from preserve.segment import _color_pixel_mask

    matched = 0
    total = 0
    for output, region in zip(outputs, allowed, strict=True):
        if not region.any():
            continue
        hsv = cv2.cvtColor(output, cv2.COLOR_RGB2HSV)
        hit = _color_pixel_mask(hsv, color) & region
        matched += int(hit.sum())
        total += int(region.sum())

    return matched / max(1, total)


def extended_audit(
    sources: list[NDArray[np.uint8]],
    outputs: list[NDArray[np.uint8]],
    allowed: NDArray[np.bool_],
    prompt: str | None = None,
) -> dict[str, float | str | None]:
    """Structure-aware diagnostics beyond the headline score.

    The histogram drift ratio above notices colour swings but is blind to
    geometry re-inventing itself. Two instruments from the video-inpainting
    literature close that gap: flow-based warp consistency measured inside the
    edit region (does the edited content obey the scene's motion?), and
    CLIP-temporal prompt adherence whose per-frame minimum exposes a replacement
    collapsing mid-clip. Reported alongside, never folded into, the headline
    total so runs stay comparable.
    """
    from preserve.metrics import clip_temporal_adherence, removal_residue, warp_consistency_ratio

    result: dict[str, float | str | None] = {}

    ratio = warp_consistency_ratio(sources, outputs, allowed)
    if ratio is not None:
        result["warp_consistency_ratio"] = round(ratio, 3)
        if ratio > 1.5:
            result["warp_consistency_note"] = (
                f"edited region carries {ratio:.2f}x the source's photometric "
                "warp error — content does not follow scene motion"
            )

    if prompt:
        adherence = clip_temporal_adherence(outputs, prompt)
        if adherence is not None:
            mean_similarity, min_similarity = adherence
            result["clip_prompt_mean"] = round(mean_similarity, 4)
            result["clip_prompt_min"] = round(min_similarity, 4)

        from preserve.edits.classify import EditOperation, classify_edit

        spec = classify_edit(prompt)
        if spec.operation is EditOperation.REMOVE and spec.target_phrase:
            residue = removal_residue(sources, outputs, allowed, spec.target_phrase)
            if residue is not None:
                result["removal_residue"] = round(residue, 3)
                if residue > 0.6:
                    result["removal_residue_note"] = (
                        f"edit region still reads {residue:.2f}x as '{spec.target_phrase}' "
                        "— the subject was repainted, not removed"
                    )

    return result
