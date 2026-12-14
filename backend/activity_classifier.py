from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

from backend.pose_gate import PoseMetrics

SITTING = "SITTING"
STANDING = "STANDING"
WALKING = "WALKING"
USING_OBJECT = "USING AN OBJECT"
LYING = "LYING / RESTING"
POSSIBLE_FALL = "POSSIBLE FALL · REVIEW"
UNCLEAR = "UNCLEAR / OTHER"
NO_PERSON = "NO PERSON VISIBLE"

ACTIVITY_LABELS = (
    SITTING,
    STANDING,
    WALKING,
    USING_OBJECT,
    LYING,
    POSSIBLE_FALL,
    UNCLEAR,
    NO_PERSON,
)


@dataclass(frozen=True)
class ActivityClassification:
    scores: Dict[str, float]
    dominant_activity: str
    classifier_status: str
    pose_quality: float


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _result(
    label: str,
    confidence: float,
    status: str,
    pose_quality: float,
) -> ActivityClassification:
    scores = {name: 0.0 for name in ACTIVITY_LABELS}
    if label in (UNCLEAR, NO_PERSON):
        scores[label] = 100.0
    else:
        confidence = round(_clamp(confidence, 0.0, 100.0), 1)
        scores[label] = confidence
        scores[UNCLEAR] = round(100.0 - confidence, 1)
    return ActivityClassification(
        scores=scores,
        dominant_activity=label,
        classifier_status=status,
        pose_quality=round(_clamp(pose_quality, 0.0, 100.0), 1),
    )


def classify_activity(
    history: Sequence[Tuple[float, PoseMetrics]],
) -> ActivityClassification:
    """Conservative pose/motion heuristic; scores are not calibrated probabilities."""
    if not history:
        return _result(UNCLEAR, 100.0, "UNCLEAR", 0.0)

    now, current = history[-1]
    pose_quality = (current.visible_core_count / 7.0) * 100.0

    if not current.person_present:
        return _result(NO_PERSON, 100.0, "NO_PERSON", pose_quality)

    # Head/shoulder-only crops prove that a person is present, but cannot
    # distinguish sitting, standing, walking, or lying safely.
    if (
        not current.lower_body_visible
        or current.torso_angle_deg is None
        or current.hip_angle_deg is None
        or current.knee_angle_deg is None
        or current.bbox_aspect_ratio is None
    ):
        return _result(UNCLEAR, 100.0, "PARTIAL_POSE", pose_quality)

    recent = [
        (timestamp, metrics)
        for timestamp, metrics in history
        if now - timestamp <= 3.5 and metrics.person_present
    ]
    previous = [
        (timestamp, metrics)
        for timestamp, metrics in recent[:-1]
        if 0.08 <= now - timestamp <= 1.5
    ]

    # A fall candidate requires a rapid downward hip displacement together
    # with a meaningful torso rotation. A horizontal pose alone is not enough.
    fall_strength = 0.0
    if current.hip_mid_y is not None and current.torso_angle_deg >= 42.0:
        for previous_time, prior in previous:
            if prior.hip_mid_y is None or prior.torso_angle_deg is None:
                continue
            elapsed = now - previous_time
            hip_drop = current.hip_mid_y - prior.hip_mid_y
            torso_change = current.torso_angle_deg - prior.torso_angle_deg
            descent_rate = hip_drop / max(elapsed, 0.08)
            if hip_drop >= 0.08 and descent_rate >= 0.30 and torso_change >= 18.0:
                fall_strength = max(
                    fall_strength,
                    72.0
                    + min(14.0, (descent_rate - 0.30) * 18.0)
                    + min(8.0, (torso_change - 18.0) * 0.18),
                )

    upright = current.torso_angle_deg < 32.0 and current.hip_angle_deg > 135.0 and current.knee_angle_deg > 135.0
    if fall_strength and not upright:
        return _result(POSSIBLE_FALL, fall_strength, "CLASSIFIED", pose_quality)

    # Intentional lying is treated as posture, not a fall, unless the recent
    # temporal history also contains the rapid-descent evidence above.
    stable_horizontal = 0.0
    for timestamp, metrics in reversed(recent):
        if (
            metrics.torso_angle_deg is not None
            and metrics.torso_angle_deg >= 62.0
            and abs(metrics.hip_vy) < 0.18
            and metrics.bbox_aspect_ratio is not None
            and metrics.bbox_aspect_ratio < 1.25
        ):
            stable_horizontal = now - timestamp
        else:
            break
    if (
        current.torso_angle_deg >= 62.0
        and current.hip_angle_deg >= 135.0
        and current.bbox_aspect_ratio < 1.25
        and stable_horizontal >= 0.75
        and abs(current.hip_vy) < 0.18
    ):
        confidence = 78.0 + min(12.0, (current.torso_angle_deg - 62.0) * 0.35)
        return _result(LYING, confidence, "CLASSIFIED", pose_quality)

    # Walking requires measurable body-centroid travel plus a flexed knee.
    movement = 0.0
    for timestamp, metrics in recent:
        if (
            now - timestamp <= 1.25
            and metrics.centroid_x is not None
            and metrics.centroid_y is not None
            and current.centroid_x is not None
            and current.centroid_y is not None
        ):
            dx = current.centroid_x - metrics.centroid_x
            dy = current.centroid_y - metrics.centroid_y
            movement = max(movement, (dx * dx + dy * dy) ** 0.5)
    if (
        current.torso_angle_deg < 40.0
        and current.hip_angle_deg > 125.0
        and 95.0 <= current.knee_angle_deg <= 170.0
        and movement >= 0.085
    ):
        return _result(WALKING, 70.0 + min(18.0, movement * 100.0), "CLASSIFIED", pose_quality)

    if (
        current.torso_angle_deg < 45.0
        and 70.0 <= current.hip_angle_deg <= 128.0
        and 70.0 <= current.knee_angle_deg <= 145.0
        and abs(current.hip_vy) < 0.22
    ):
        closeness = abs(100.0 - current.hip_angle_deg) + abs(105.0 - current.knee_angle_deg)
        return _result(SITTING, 76.0 + min(14.0, max(0.0, 18.0 - closeness * 0.25)), "CLASSIFIED", pose_quality)

    if (
        current.torso_angle_deg < 28.0
        and current.hip_angle_deg >= 145.0
        and current.knee_angle_deg >= 145.0
        and abs(current.hip_vy) < 0.20
    ):
        confidence = 76.0 + min(14.0, (current.hip_angle_deg - 145.0) * 0.22 + (current.knee_angle_deg - 145.0) * 0.18)
        return _result(STANDING, confidence, "CLASSIFIED", pose_quality)

    # Pose landmarks alone cannot establish interaction with an object.
    return _result(UNCLEAR, 100.0, "UNCLEAR", pose_quality)
