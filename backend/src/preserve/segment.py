"""Object-aware mask generation via YOLO instance segmentation.

Replaces motion differencing, which cannot distinguish a car from wind-blown
foliage. Each frame is segmented into instances; instances are then filtered by
class (from the prompt) and optionally by colour before being unioned into the
per-frame mask.
"""

from pathlib import Path

import cv2
import numpy as np
import structlog
from numpy.typing import NDArray

from preserve.config import settings
from preserve.prompt import (
    ACHROMATIC_COLORS,
    COLOR_HUE_RANGES,
    TargetSpec,
)

log = structlog.get_logger()


def _color_pixel_mask(hsv_patch: NDArray[np.uint8], color: str) -> NDArray[np.bool_]:
    """Boolean mask of pixels in an HSV patch matching a named colour."""
    hue = hsv_patch[..., 0]
    sat = hsv_patch[..., 1]
    val = hsv_patch[..., 2]

    if color in ACHROMATIC_COLORS:
        low_sat = sat < 60
        if color == "black":
            return low_sat & (val < 70)
        if color == "white":
            return low_sat & (val > 185)
        return low_sat & (val >= 70) & (val <= 185)

    ranges = COLOR_HUE_RANGES.get(color)
    if not ranges:
        return np.ones(hue.shape, dtype=bool)

    # Require reasonable saturation and brightness so dark or washed-out pixels
    # are not attributed to a hue they only nominally fall into.
    chromatic = (sat > 70) & (val > 50)
    hue_match = np.zeros(hue.shape, dtype=bool)
    for lo, hi in ranges:
        hue_match |= (hue >= lo) & (hue <= hi)

    return hue_match & chromatic


def _fill_track_gaps(
    per_frame: dict[int, NDArray[np.bool_]],
    total_frames: int,
    edge_extend: int,
) -> dict[int, NDArray[np.bool_]]:
    """Cover frames where a tracked object was missed by the detector.

    Detection drops out intermittently (motion blur, partial occlusion). Any
    frame left unmasked shows the object at full opacity, so the object never
    appears removed. Interior gaps are filled with the union of the surrounding
    detections, which brackets the object's path across the gap.
    """
    indices = sorted(per_frame)
    if not indices:
        return per_frame

    filled = dict(per_frame)

    for start, end in zip(indices, indices[1:], strict=False):
        if end - start <= 1:
            continue
        bridge = per_frame[start] | per_frame[end]
        for idx in range(start + 1, end):
            filled[idx] = bridge | filled.get(idx, False)

    # The object may already be present before its first detection (or linger
    # after the last), so extend a bounded number of frames outward.
    first, last = indices[0], indices[-1]
    for offset in range(1, edge_extend + 1):
        before = first - offset
        if before >= 0:
            filled[before] = per_frame[first] | filled.get(before, False)
        after = last + offset
        if after < total_frames:
            filled[after] = per_frame[last] | filled.get(after, False)

    return filled


def temporal_max_pool(masks: NDArray[np.uint8], radius: int = 1) -> NDArray[np.uint8]:
    """Spread each frame's mask to its temporal neighbours (3-frame max-pool).

    Per-frame instance masks flicker at object boundaries (motion blur,
    partial occlusion): a boundary pixel covered in frame t but missed in
    t+1 shows the object at full opacity for one frame — the melt/flicker
    artefact. Max-pooling over time makes the matte conservative in extent
    and stable across frames (same practice as de-watermark benchmarks:
    dilate spatially, then max-pool over a 3-frame window).
    """
    if radius <= 0 or len(masks) < 2:
        return masks
    pooled = masks.copy()
    for offset in range(1, radius + 1):
        pooled[offset:] |= masks[:-offset]
        pooled[:-offset] |= masks[offset:]
    return pooled


class YoloSegmenter:
    """Wraps a YOLO segmentation checkpoint to produce prompt-filtered masks."""

    def __init__(self) -> None:
        self._model = None
        self._config = settings.get_segmentation_config()
        self._settings = self._config.get("settings", {})
        self.name = self._config.get("name", "YOLO-seg")

    @property
    def weights_path(self) -> Path:
        weights = self._config.get("weights", "yolo11m-seg.pt")
        return settings.model_dir / "yolo" / weights

    def is_available(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        from ultralytics import YOLO

        path = self.weights_path
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = self._config.get("download_url")
            if not url:
                raise FileNotFoundError(f"Segmentation weights missing at {path}")
            log.info("Downloading segmentation weights", url=url, dest=str(path))
            import urllib.request

            urllib.request.urlretrieve(url, path)

        self._model = YOLO(str(path))
        log.info("Segmentation model loaded", weights=str(path), backend=self.name)

    @property
    def class_names(self) -> dict[int, str]:
        if self._model is None:
            raise RuntimeError("Segmentation model not loaded")
        return self._model.names

    def resolve_class_ids(self, class_names: set[str]) -> list[int]:
        """Map COCO class names onto the loaded model's class indices."""
        wanted = {n.lower() for n in class_names}
        return [i for i, name in self.class_names.items() if name.lower() in wanted]

    def instance_union(
        self, frames: list[NDArray[np.uint8]]
    ) -> tuple[NDArray[np.bool_], dict[str, NDArray[np.bool_]]]:
        """Every detected instance of any class, per frame (T, H, W), plus the
        same union split by class name.

        Used as donor occupancy for background reconstruction (a pixel that sits
        on a person, car or dog in some frame is not background evidence, even
        when the edit target has no detector class of its own) and to name the
        object an attached target sits on (cap -> person).
        """
        if self._model is None:
            self.load()
        height, width = frames[0].shape[:2]
        union = np.zeros((len(frames), height, width), dtype=bool)
        per_class: dict[str, NDArray[np.bool_]] = {}
        conf = float(self._settings.get("confidence", 0.25))
        device = str(settings.get_device())
        for idx, rgb in enumerate(frames):
            result = self._model.predict(
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                conf=conf,
                device=device,
                verbose=False,
                retina_masks=True,
            )[0]
            if result.masks is None:
                continue
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            for inst, class_id in zip(result.masks.data.cpu().numpy(), class_ids, strict=False):
                binary = inst > 0.5
                if binary.shape != (height, width):
                    binary = (
                        cv2.resize(
                            binary.astype(np.uint8),
                            (width, height),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        > 0
                    )
                union[idx] |= binary
                name = str(self.class_names.get(int(class_id), class_id))
                per_class.setdefault(name, np.zeros_like(union))[idx] |= binary
        return union, per_class

    def segment_frames(
        self,
        frames: list[NDArray[np.uint8]],
        spec: TargetSpec,
        hug_object: bool = False,
    ) -> tuple[NDArray[np.uint8], NDArray[np.bool_], dict]:
        """Build per-frame masks covering only instances matching the spec.

        Detections are tracked across the clip and each track is judged as a
        whole, not each frame independently. Per-frame judging leaves an object
        visible in any frame where detection or colour matching happens to fail,
        so the object never actually disappears; voting over a track's lifetime
        removes it consistently.

        hug_object keeps the mask to frames where the object was actually
        detected. Bridging gaps and extending past the first/last detection is
        right for removal — any unmasked frame leaves the object fully visible —
        but wrong for an appearance change, where a mask reaching beyond the
        object repaints the background instead.

        Frames are RGB. Returns (masks, keepout, stats): masks is (T, H, W) uint8
        with 255 marking pixels to edit, keepout is a boolean array of pixels
        belonging to other objects that must survive mask dilation untouched.
        """
        if self._model is None:
            self.load()

        conf = float(self._settings.get("confidence", 0.25))
        iou = float(self._settings.get("iou", 0.5))
        mask_thresh = float(self._settings.get("mask_threshold", 0.5))
        color_ratio = float(self._settings.get("color_match_ratio", 0.30))
        min_area_ratio = float(self._settings.get("min_area_ratio", 0.0002))
        color_vote_ratio = float(self._settings.get("color_vote_ratio", 0.25))
        edge_extend = 0 if hug_object else int(self._settings.get("track_edge_extend", 2))

        target_ids = set(self.resolve_class_ids(spec.targets))
        protect_ids = set(self.resolve_class_ids(spec.protect))

        if not target_ids:
            raise ValueError(
                f"No detectable object classes in prompt {spec.raw_prompt!r}. "
                f"Supported: {sorted(set(self.class_names.values()))}"
            )

        height, width = frames[0].shape[:2]
        min_area = max(1, int(min_area_ratio * height * width))
        device = str(settings.get_device())

        # track_id -> {frame_idx: mask}, plus colour/class vote tallies
        track_masks: dict[int, dict[int, NDArray[np.bool_]]] = {}
        track_color_votes: dict[int, list[bool]] = {}
        track_is_protected: dict[int, bool] = {}
        untracked = 0

        # Pixels belonging to objects that must not be edited. Mask dilation would
        # otherwise spill the inpainted region onto neighbouring vehicles, which
        # visibly damages objects the prompt asked to keep.
        keepout = np.zeros((len(frames), height, width), dtype=bool)

        # Tracking is stateful, so frames must be fed in order one at a time.
        for idx, rgb in enumerate(frames):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            result = self._model.track(
                bgr,
                persist=True,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False,
                retina_masks=True,
                tracker="bytetrack.yaml",
            )[0]

            if result.masks is None or result.boxes is None:
                continue

            inst_masks = result.masks.data.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            if result.boxes.id is not None:
                ids = result.boxes.id.cpu().numpy().astype(int)
            else:
                # Detector fired but the tracker produced no IDs; fall back to
                # synthetic per-frame IDs so the instance is still considered.
                ids = np.array([-(idx * 1000 + k + 1) for k in range(len(class_ids))])
                untracked += len(class_ids)

            frame_hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

            for inst_mask, class_id, track_id in zip(inst_masks, class_ids, ids, strict=False):
                binary = inst_mask > mask_thresh
                if binary.shape != (height, width):
                    binary = cv2.resize(
                        binary.astype(np.uint8),
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)

                area = int(binary.sum())

                if class_id in protect_ids:
                    track_is_protected[int(track_id)] = True
                    keepout[idx] |= binary
                    continue
                if class_id not in target_ids:
                    keepout[idx] |= binary
                    continue

                if area < min_area:
                    continue

                tid = int(track_id)
                track_masks.setdefault(tid, {})[idx] = binary

                if spec.colors:
                    matched = False
                    for color in spec.colors:
                        inside = _color_pixel_mask(frame_hsv, color) & binary
                        if inside.sum() / max(1, area) >= color_ratio:
                            matched = True
                            break
                    track_color_votes.setdefault(tid, []).append(matched)

        masks = np.zeros((len(frames), height, width), dtype=np.uint8)
        stats = {
            "instances_matched": 0,
            "instances_rejected_color": 0,
            "instances_protected": sum(1 for v in track_is_protected.values() if v),
            "tracks_total": len(track_masks),
            "tracks_matched": 0,
            "untracked_detections": untracked,
            "frames_gap_filled": 0,
        }

        for tid, per_frame in track_masks.items():
            if track_is_protected.get(tid):
                for idx, binary in per_frame.items():
                    keepout[idx] |= binary
                continue

            if spec.colors:
                votes = track_color_votes.get(tid, [])
                # A blue car is often only recognisably blue in a subset of
                # frames (shadow, motion blur, partial occlusion), so accept the
                # track if a minority of its frames match confidently.
                if not votes or (sum(votes) / len(votes)) < color_vote_ratio:
                    stats["instances_rejected_color"] += 1
                    for idx, binary in per_frame.items():
                        keepout[idx] |= binary
                    continue

            dense = (
                per_frame if hug_object else _fill_track_gaps(per_frame, len(frames), edge_extend)
            )
            stats["frames_gap_filled"] += len(dense) - len(per_frame)

        # Temporal max-pool AFTER gap-fill: flickering boundary pixels are
        # covered in every adjacent frame, so no single frame shows the
        # object at full opacity at its silhouette edge.
        pool_radius = int(self._settings.get("temporal_pool_radius", 1))
        if pool_radius > 0:
            before = int((masks > 0).sum())
            masks = temporal_max_pool(masks, pool_radius)
            stats["frames_temporal_pooled"] = int((masks > 0).sum() - before)
        # A target's own pixels must always be editable, even where a neighbouring
        # object's mask overlaps it.
        keepout &= ~(masks > 0)

        stats["frames_with_detections"] = int(np.sum(masks.reshape(len(frames), -1).any(axis=1)))
        stats["keepout_coverage_pct"] = round(float(np.mean(keepout) * 100), 3)
        return masks, keepout, stats


_segmenter: YoloSegmenter | None = None


def get_segmenter() -> YoloSegmenter:
    """Process-wide segmenter so the checkpoint loads only once."""
    global _segmenter
    if _segmenter is None:
        _segmenter = YoloSegmenter()
    return _segmenter
