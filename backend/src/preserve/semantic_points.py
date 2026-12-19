"""Semantic point correspondence for shape-changing video editing (VideoSwap-style).

VideoSwap (CVPR 2024) uses sparse semantic point correspondences to transfer
motion from source object to target object with different shape. Only a few
key points (head, shoulders, elbows, hips, knees, etc.) are needed to align
motion while allowing shape change.

This module extracts and propagates semantic points for shape-aware editing.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from preserve.metrics import _flow_pair


@dataclass
class SemanticPoints:
    """Semantic keypoints for an object instance.

    Points are in image coordinates (x, y) normalized to [0, 1] relative
    to frame dimensions.
    """

    points: NDArray[np.float32]  # (N, 2) - normalized coordinates
    labels: list[str]  # Semantic labels for each point
    frame_idx: int
    confidence: NDArray[np.float32]  # (N,) - detection confidence per point


def detect_semantic_points(
    frame: NDArray[np.uint8],
    object_mask: NDArray[np.bool_],
    object_class: str,
) -> SemanticPoints | None:
    """Detect semantic keypoints on an object using contour analysis.

    For common COCO classes, uses heuristic point detection based on
    object geometry. In production, would use a pose estimation model
    (MediaPipe, YOLO-pose, RTMPose).
    """
    if not object_mask.any():
        return None

    # Get object contour
    mask_u8 = object_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 100:
        return None

    h, w = frame.shape[:2]
    points = []
    labels = []
    confidences = []

    # Bounding box and centroid
    x, y, bw, bh = cv2.boundingRect(largest)
    cx = (x + bw / 2) / w
    cy = (y + bh / 2) / h

    if object_class in ("person", "human", "people"):
        # Person: head, shoulders, hips, knees, ankles
        points.extend(
            [
                [cx, y / h],  # head top
                [x / w, (y + bh * 0.25) / h],  # left shoulder
                [(x + bw) / w, (y + bh * 0.25) / h],  # right shoulder
                [cx, (y + bh * 0.5) / h],  # hip center
                [x / w, (y + bh * 0.75) / h],  # left knee
                [(x + bw) / w, (y + bh * 0.75) / h],  # right knee
                [x / w, (y + bh) / h],  # left ankle
                [(x + bw) / w, (y + bh) / h],  # right ankle
            ]
        )
        labels = [
            "head",
            "l_shoulder",
            "r_shoulder",
            "hip",
            "l_knee",
            "r_knee",
            "l_ankle",
            "r_ankle",
        ]
        confidences = [0.9] * 8

    elif object_class in ("car", "truck", "bus", "vehicle", "motorcycle", "bicycle"):
        # Vehicle: four corners + center
        points.extend(
            [
                [x / w, y / h],  # top-left
                [(x + bw) / w, y / h],  # top-right
                [x / w, (y + bh) / h],  # bottom-left
                [(x + bw) / w, (y + bh) / h],  # bottom-right
                [cx, cy],  # center
            ]
        )
        labels = ["tl", "tr", "bl", "br", "center"]
        confidences = [0.85] * 5

    elif object_class in ("dog", "cat", "animal", "horse", "sheep", "cow"):
        # Quadruped: head, neck, front legs, back legs, tail
        points.extend(
            [
                [x / w, (y + bh * 0.2) / h],  # head
                [x / w, (y + bh * 0.4) / h],  # front shoulder
                [(x + bw) / w, (y + bh * 0.4) / h],  # other front
                [x / w, (y + bh * 0.7) / h],  # rear hip
                [(x + bw) / w, (y + bh * 0.7) / h],  # other rear
                [cx, cy],  # body center
            ]
        )
        labels = ["head", "f_shoulder", "f_shoulder2", "r_hip", "r_hip2", "center"]
        confidences = [0.8] * 6

    else:
        # Generic: bounding box corners + center
        points.extend(
            [
                [x / w, y / h],
                [(x + bw) / w, y / h],
                [x / w, (y + bh) / h],
                [(x + bw) / w, (y + bh) / h],
                [cx, cy],
            ]
        )
        labels = ["tl", "tr", "bl", "br", "center"]
        confidences = [0.7] * 5

    pts_arr = np.array(points, dtype=np.float32)
    conf_arr = np.array(confidences, dtype=np.float32)

    return SemanticPoints(
        points=pts_arr,
        labels=labels,
        frame_idx=0,
        confidence=conf_arr,
    )


def propagate_points_flow(
    points: SemanticPoints,
    frames: list[NDArray[np.uint8]],
    forward: bool = True,
) -> list[SemanticPoints]:
    """Propagate semantic points across frames using optical flow.

    Uses source video motion (not generated) to track points temporally.
    """
    if len(frames) < 2:
        return [points]

    propagated = [points]
    current_points = points.points.copy()
    current_conf = points.confidence.copy()

    frame_range = range(1, len(frames)) if forward else range(len(frames) - 2, -1, -1)

    for i in frame_range:
        prev_idx = i - 1 if forward else i + 1
        flow = _flow_pair(
            cv2.cvtColor(frames[prev_idx], cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY),
        )

        h, w = frames[i].shape[:2]
        # Convert normalized points to pixel coordinates
        px = current_points[:, 0] * w
        py = current_points[:, 1] * h

        # Sample flow at point locations
        flow_x = cv2.remap(
            flow[..., 0],
            px.astype(np.float32),
            py.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        flow_y = cv2.remap(
            flow[..., 1],
            px.astype(np.float32),
            py.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Update point positions
        px += flow_x
        py += flow_y

        # Clamp to frame bounds
        px = np.clip(px, 0, w - 1)
        py = np.clip(py, 0, h - 1)

        # Normalize back
        current_points[:, 0] = px / w
        current_points[:, 1] = py / h

        # Confidence decays slightly with propagation
        current_conf *= 0.95

        propagated.append(
            SemanticPoints(
                points=current_points.copy(),
                labels=points.labels,
                frame_idx=i,
                confidence=current_conf.copy(),
            )
        )

    return propagated


def compute_point_displacement(
    source_points: SemanticPoints,
    target_points: SemanticPoints,
) -> NDArray[np.float32]:
    """Compute displacement vectors from source to target point configuration.

    This is the core VideoSwap operation: align target shape to source motion
    by computing how each semantic point should move.
    """
    # Match points by label
    label_to_idx_src = {label: i for i, label in enumerate(source_points.labels)}
    label_to_idx_tgt = {label: i for i, label in enumerate(target_points.labels)}

    common_labels = set(label_to_idx_src.keys()) & set(label_to_idx_tgt.keys())
    if not common_labels:
        return np.zeros((len(source_points.points), 2), dtype=np.float32)

    displacements = np.zeros((len(source_points.points), 2), dtype=np.float32)
    for label in common_labels:
        src_idx = label_to_idx_src[label]
        tgt_idx = label_to_idx_tgt[label]
        displacements[src_idx] = target_points.points[tgt_idx] - source_points.points[src_idx]

    return displacements


def apply_point_displacement(
    frame: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    source_points: SemanticPoints,
    displacements: NDArray[np.float32],
    *,
    influence_radius: float = 0.15,
) -> NDArray[np.uint8]:
    """Warp frame region using semantic point displacements (Thin Plate Spline).

    This implements the VideoSwap deformation: move pixels according to
    semantic point correspondences, allowing shape change while preserving
    motion trajectory.
    """
    h, w = frame.shape[:2]
    result = frame.copy()

    if not mask.any():
        return result

    # Get mask coordinates
    mask_coords = np.argwhere(mask)
    if len(mask_coords) == 0:
        return result

    # Source control points in pixel coordinates
    src_pts = source_points.points.copy()
    src_pts[:, 0] *= w
    src_pts[:, 1] *= h

    # Target control points = source + displacement
    dst_pts = src_pts + displacements * np.array([w, h], dtype=np.float32)

    # Thin Plate Spline warping
    try:
        tps = cv2.createThinPlateSplineShapeTransformer()
        src_shape = src_pts.reshape(1, -1, 2).astype(np.float32)
        dst_shape = dst_pts.reshape(1, -1, 2).astype(np.float32)
        matches = [cv2.DMatch(i, i, 0) for i in range(len(src_pts))]
        tps.estimateTransformation(dst_shape, src_shape, matches)

        # Warp only the masked region
        grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
        coords = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2).astype(np.float32)
        warped_coords = tps.applyTransformation(coords.reshape(1, -1, 2))[0]
        warped_coords = warped_coords.reshape(h, w, 2)

        warped = cv2.remap(
            frame,
            warped_coords[..., 0],
            warped_coords[..., 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # Apply only to mask region
        result[mask] = warped[mask]

    except cv2.error:
        # No per-point fallback: result keeps the unwarped frame.
        pass

    return result


def build_semantic_point_trajectories(
    frames: list[NDArray[np.uint8]],
    object_masks: NDArray[np.uint8],
    object_class: str,
) -> list[SemanticPoints]:
    """Build semantic point trajectories for all frames.

    Detects points on first frame, propagates forward and backward
    using optical flow for temporal consistency.
    """
    # Detect on first frame with mask
    first_idx = next((i for i, m in enumerate(object_masks) if (m > 0).any()), 0)
    first_mask = object_masks[first_idx] > 0

    base_points = detect_semantic_points(frames[first_idx], first_mask, object_class)
    if base_points is None:
        return []

    # Propagate forward
    forward = propagate_points_flow(base_points, frames[first_idx:], forward=True)

    # Propagate backward
    if first_idx > 0:
        backward = propagate_points_flow(base_points, frames[: first_idx + 1], forward=False)
        backward.reverse()
        # Merge (avoid duplicating first frame)
        all_points = backward[:-1] + forward
    else:
        all_points = forward

    return all_points


def videoswap_deform(
    frames: list[NDArray[np.uint8]],
    object_masks: NDArray[np.uint8],
    source_class: str,
    target_class: str,
    target_points: SemanticPoints | None = None,
) -> list[NDArray[np.uint8]]:
    """VideoSwap-style deformation: replace object with different shape.

    1. Detect semantic points on source object
    2. Propagate points through video
    3. Detect/define target object semantic points
    4. Compute displacement to morph source shape to target shape
    5. Apply TPS warping per frame

    This allows changing object identity (car -> truck, person -> dog)
    while preserving the original motion trajectory.
    """
    # Build source trajectories
    source_trajectories = build_semantic_point_trajectories(frames, object_masks, source_class)
    if not source_trajectories:
        return list(frames)

    # Build target points (if not provided, use canonical for class)
    if target_points is None:
        # Use first frame to get target points in target class configuration
        first_mask = object_masks[0] > 0
        target_points = detect_semantic_points(frames[0], first_mask, target_class)
        if target_points is None:
            return list(frames)

    # Compute displacements
    displacements = compute_point_displacement(source_trajectories[0], target_points)

    # Apply deformation per frame
    deformed = []
    for i, (frame, mask) in enumerate(zip(frames, object_masks, strict=True)):
        if not (mask > 0).any():
            deformed.append(frame)
            continue

        src_pts = source_trajectories[min(i, len(source_trajectories) - 1)]
        deformed_frame = apply_point_displacement(frame, mask > 0, src_pts, displacements)
        deformed.append(deformed_frame)

    return deformed
