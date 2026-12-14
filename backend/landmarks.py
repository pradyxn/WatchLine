"""BlazePose landmark validation and geometric feature extraction.

The browser runs BlazePose locally and sends only structured landmark data.
This module turns one landmark set into the numeric features used by the
temporal activity classifier. It contains no image processing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

LANDMARK_COUNT = 33
VISIBILITY_THRESHOLD = 0.5

NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

CORE_INDICES = (
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_HIP,
    RIGHT_HIP,
    LEFT_ANKLE,
    RIGHT_ANKLE,
)

# Posture labels produced from a single landmark set.
POSTURE_STANDING = "STANDING"
POSTURE_SITTING = "SITTING"
POSTURE_LYING = "LYING"
POSTURE_BENDING = "BENDING"
POSTURE_UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PoseFeatures:
    """Numeric description of one pose sample in normalized image space."""

    pose_detected: bool
    person_present: bool
    visible_count: int
    visible_core_count: int
    pose_quality: float
    posture: str
    shoulder_mid_x: Optional[float]
    shoulder_mid_y: Optional[float]
    hip_mid_x: Optional[float]
    hip_mid_y: Optional[float]
    knee_mid_y: Optional[float]
    ankle_mid_y: Optional[float]
    centroid_x: Optional[float]
    centroid_y: Optional[float]
    torso_angle_deg: Optional[float]
    bbox_x_min: Optional[float]
    bbox_y_min: Optional[float]
    bbox_x_max: Optional[float]
    bbox_y_max: Optional[float]
    bbox_aspect: Optional[float]
    shoulder_hip_distance: Optional[float]
    leg_extension: Optional[float]
    body_orientation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def normalize_landmarks(raw: Sequence[Any]) -> Optional[List[Dict[str, float]]]:
    """Validate and normalize a landmark list.

    Accepts dicts or objects with x/y/z/visibility/presence attributes.
    Returns None when the payload cannot describe a pose.
    """
    if raw is None:
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    if len(raw) != LANDMARK_COUNT:
        return None

    points: List[Dict[str, float]] = []
    for item in raw:
        if isinstance(item, dict):
            x = _finite(item.get("x"))
            y = _finite(item.get("y"))
            z = _finite(item.get("z", 0.0)) or 0.0
            visibility = _finite(item.get("visibility", 0.0)) or 0.0
            presence = _finite(item.get("presence", 0.0)) or 0.0
        else:
            x = _finite(getattr(item, "x", None))
            y = _finite(getattr(item, "y", None))
            z = _finite(getattr(item, "z", 0.0)) or 0.0
            visibility = _finite(getattr(item, "visibility", 0.0)) or 0.0
            presence = _finite(getattr(item, "presence", 0.0)) or 0.0
        if x is None or y is None:
            return None
        points.append(
            {
                "x": x,
                "y": y,
                "z": z,
                "visibility": max(0.0, min(1.0, visibility)),
                "presence": max(0.0, min(1.0, presence)),
            }
        )
    return points


def _midpoint(
    points: List[Dict[str, float]],
    left: int,
    right: int,
) -> Optional[tuple[float, float]]:
    a = points[left]
    b = points[right]
    if a["visibility"] < VISIBILITY_THRESHOLD or b["visibility"] < VISIBILITY_THRESHOLD:
        return None
    return ((a["x"] + b["x"]) / 2.0, (a["y"] + b["y"]) / 2.0)


def _visible(points: List[Dict[str, float]], index: int) -> bool:
    return points[index]["visibility"] >= VISIBILITY_THRESHOLD


def _empty_features() -> PoseFeatures:
    return PoseFeatures(
        pose_detected=False,
        person_present=False,
        visible_count=0,
        visible_core_count=0,
        pose_quality=0.0,
        posture=POSTURE_UNKNOWN,
        shoulder_mid_x=None,
        shoulder_mid_y=None,
        hip_mid_x=None,
        hip_mid_y=None,
        knee_mid_y=None,
        ankle_mid_y=None,
        centroid_x=None,
        centroid_y=None,
        torso_angle_deg=None,
        bbox_x_min=None,
        bbox_y_min=None,
        bbox_x_max=None,
        bbox_y_max=None,
        bbox_aspect=None,
        shoulder_hip_distance=None,
        leg_extension=None,
        body_orientation="UNKNOWN",
    )


def classify_posture(
    torso_angle_deg: Optional[float],
    bbox_aspect: Optional[float],
    hip_mid_y: Optional[float],
    knee_mid_y: Optional[float],
    ankle_mid_y: Optional[float],
) -> str:
    """Heuristic single-frame posture label.

    A horizontal torso alone is not a fall. This only names the posture; the
    temporal classifier decides what the posture change means.
    """
    horizontal = (torso_angle_deg is not None and torso_angle_deg >= 60.0) or (
        bbox_aspect is not None and bbox_aspect < 0.75
    )
    if horizontal:
        if hip_mid_y is not None and hip_mid_y > 0.55:
            return POSTURE_LYING
        if ankle_mid_y is not None and hip_mid_y is not None:
            if abs(hip_mid_y - ankle_mid_y) < 0.18 and hip_mid_y > 0.45:
                return POSTURE_LYING
        return POSTURE_BENDING

    if hip_mid_y is not None and hip_mid_y > 0.55:
        if knee_mid_y is not None and (knee_mid_y - hip_mid_y) < 0.16:
            return POSTURE_SITTING
        if knee_mid_y is None:
            return POSTURE_SITTING
    return POSTURE_STANDING


def extract_features(
    landmarks: Sequence[Any],
    world_landmarks: Optional[Sequence[Any]] = None,
) -> PoseFeatures:
    """Compute the numeric feature set for one landmark sample."""
    points = normalize_landmarks(landmarks)
    if not points:
        return _empty_features()

    visible_indices = [
        index
        for index, point in enumerate(points)
        if point["visibility"] >= VISIBILITY_THRESHOLD
    ]
    visible_count = len(visible_indices)
    visible_core_count = sum(
        1 for index in CORE_INDICES if _visible(points, index)
    )
    pose_detected = visible_count > 0
    # A cropped webcam view may show only the head and shoulders.
    person_present = visible_core_count >= 3 or visible_count >= 8

    if not pose_detected:
        return _empty_features()

    shoulder_mid = _midpoint(points, LEFT_SHOULDER, RIGHT_SHOULDER)
    hip_mid = _midpoint(points, LEFT_HIP, RIGHT_HIP)
    knee_mid = _midpoint(points, LEFT_KNEE, RIGHT_KNEE)
    ankle_mid = _midpoint(points, LEFT_ANKLE, RIGHT_ANKLE)

    torso_angle_deg: Optional[float] = None
    shoulder_hip_distance: Optional[float] = None
    if shoulder_mid and hip_mid:
        vx = hip_mid[0] - shoulder_mid[0]
        vy = hip_mid[1] - shoulder_mid[1]
        norm = math.hypot(vx, vy)
        shoulder_hip_distance = norm
        if norm > 1e-6:
            cos_theta = max(-1.0, min(1.0, vy / norm))
            torso_angle_deg = math.degrees(math.acos(cos_theta))

    # Bounding box over visible landmarks.
    xs = [points[index]["x"] for index in visible_indices]
    ys = [points[index]["y"] for index in visible_indices]
    bbox_x_min, bbox_x_max = min(xs), max(xs)
    bbox_y_min, bbox_y_max = min(ys), max(ys)
    bbox_width = max(bbox_x_max - bbox_x_min, 0.01)
    bbox_height = max(bbox_y_max - bbox_y_min, 0.01)
    bbox_aspect = bbox_height / bbox_width

    centroid_x = sum(xs) / len(xs)
    centroid_y = sum(ys) / len(ys)

    leg_extension: Optional[float] = None
    if hip_mid and ankle_mid:
        leg_extension = abs(ankle_mid[1] - hip_mid[1])

    posture = classify_posture(
        torso_angle_deg,
        bbox_aspect,
        hip_mid[1] if hip_mid else None,
        knee_mid[1] if knee_mid else None,
        ankle_mid[1] if ankle_mid else None,
    )

    if posture == POSTURE_LYING:
        body_orientation = "HORIZONTAL"
    elif posture == POSTURE_BENDING:
        body_orientation = "INCLINED"
    elif posture == POSTURE_UNKNOWN:
        body_orientation = "UNKNOWN"
    else:
        body_orientation = "UPRIGHT"

    # Pose quality: core coverage plus the availability of the torso vector.
    quality = visible_core_count / len(CORE_INDICES)
    if torso_angle_deg is None:
        quality *= 0.6
    if not person_present:
        quality *= 0.5
    pose_quality = round(max(0.0, min(1.0, quality)), 3)

    return PoseFeatures(
        pose_detected=pose_detected,
        person_present=person_present,
        visible_count=visible_count,
        visible_core_count=visible_core_count,
        pose_quality=pose_quality,
        posture=posture,
        shoulder_mid_x=shoulder_mid[0] if shoulder_mid else None,
        shoulder_mid_y=shoulder_mid[1] if shoulder_mid else None,
        hip_mid_x=hip_mid[0] if hip_mid else None,
        hip_mid_y=hip_mid[1] if hip_mid else None,
        knee_mid_y=knee_mid[1] if knee_mid else None,
        ankle_mid_y=ankle_mid[1] if ankle_mid else None,
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        torso_angle_deg=torso_angle_deg,
        bbox_x_min=bbox_x_min,
        bbox_y_min=bbox_y_min,
        bbox_x_max=bbox_x_max,
        bbox_y_max=bbox_y_max,
        bbox_aspect=bbox_aspect,
        shoulder_hip_distance=shoulder_hip_distance,
        leg_extension=leg_extension,
        body_orientation=body_orientation,
    )
