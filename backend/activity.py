"""Temporal activity classification from BlazePose landmark history.

This is the single authoritative activity classifier. It uses a rolling
20-second window sampled at roughly 4 FPS and produces heuristic confidence
scores, not statistically calibrated probabilities.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.landmarks import (
    POSTURE_BENDING,
    POSTURE_LYING,
    POSTURE_SITTING,
    POSTURE_STANDING,
    PoseFeatures,
)

WINDOW_SEC = 20.0
MAX_SAMPLES = 120
MIN_TEMPORAL_SAMPLES = 4
DESCENT_WINDOW_SEC = 6.0
DESCENT_MAX_DURATION_SEC = 1.5
RAPID_DESCENT_SEC = 0.7
DESCENT_DELTA_THRESHOLD = 0.20

# (internal id, dashboard label) in the fixed dashboard order.
ACTIVITY_CLASSES: Tuple[Tuple[str, str], ...] = (
    ("sitting", "SITTING"),
    ("standing", "STANDING"),
    ("walking", "WALKING"),
    ("using_an_object", "USING AN OBJECT"),
    ("lying_resting", "LYING / RESTING"),
    ("possible_fall_review", "POSSIBLE FALL · REVIEW"),
    ("unclear_other", "UNCLEAR / OTHER"),
    ("no_person_visible", "NO PERSON VISIBLE"),
)

ACTIVITY_LABELS: Tuple[str, ...] = tuple(label for _, label in ACTIVITY_CLASSES)
CLASS_ID_BY_LABEL: Dict[str, str] = {label: key for key, label in ACTIVITY_CLASSES}

STATUS_OK = "OK"
STATUS_WARMING_UP = "WARMING_UP"
STATUS_NO_PERSON = "NO_PERSON"
STATUS_UNCERTAIN = "UNCERTAIN"
STATUS_INFERENCE_FAILED = "INFERENCE_FAILED"


@dataclass(frozen=True)
class TimedSample:
    t: float
    features: PoseFeatures


@dataclass
class ActivityResult:
    person_present: bool
    pose_detected: bool
    posture: str
    dominant_activity: str
    activity_scores: Dict[str, float]
    classifier_status: str
    diagnostics: Dict[str, object] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    @property
    def fall_score(self) -> float:
        return float(self.activity_scores.get("POSSIBLE FALL · REVIEW", 0.0))

    def to_ws_dict(self, is_simulated: bool = False) -> Dict[str, object]:
        return {
            "type": "activity_result",
            "person_present": self.person_present,
            "pose_detected": self.pose_detected,
            "posture": self.posture,
            "dominant_activity": self.dominant_activity,
            "activity_scores": self.activity_scores,
            "classifier_status": self.classifier_status,
            "timestamp": self.timestamp,
            "is_simulated": is_simulated,
            "diagnostics": self.diagnostics,
        }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_scores(raw: Dict[str, float]) -> Dict[str, float]:
    """Clamp to 0-100, normalize the sum to exactly 100.0, fix rounding drift."""
    values: List[float] = []
    for _, label in ACTIVITY_CLASSES:
        value = raw.get(label, 0.0)
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 0.0
        if not math.isfinite(number):
            number = 0.0
        values.append(_clamp(number, 0.0, 100.0))

    total = sum(values)
    if total <= 0.0:
        values = [0.0] * len(ACTIVITY_CLASSES)
        unclear_index = ACTIVITY_LABELS.index("UNCLEAR / OTHER")
        values[unclear_index] = 100.0
    else:
        values = [round((value / total) * 100.0, 1) for value in values]
        drift = round(100.0 - sum(values), 1)
        if drift != 0.0:
            largest = max(range(len(values)), key=lambda index: values[index])
            values[largest] = round(_clamp(values[largest] + drift, 0.0, 100.0), 1)

    return {
        label: values[index] for index, label in enumerate(ACTIVITY_LABELS)
    }


def _no_person_result(pose_detected: bool, sample_count: int) -> ActivityResult:
    scores = {label: 0.0 for label in ACTIVITY_LABELS}
    scores["NO PERSON VISIBLE"] = 100.0
    return ActivityResult(
        person_present=False,
        pose_detected=pose_detected,
        posture="UNKNOWN",
        dominant_activity="NO PERSON VISIBLE",
        activity_scores=scores,
        classifier_status=STATUS_NO_PERSON,
        diagnostics={
            "samples_in_window": sample_count,
            "window_seconds": WINDOW_SEC,
            "reason": "No pose landmarks with adequate visibility",
        },
    )


def _descent(
    samples: Sequence[TimedSample],
) -> Tuple[float, Optional[float]]:
    """Largest downward hip movement and the time it took, in seconds."""
    points = [
        (sample.t, sample.features.hip_mid_y)
        for sample in samples
        if sample.features.hip_mid_y is not None
    ]
    # Prefer the shortest interval that still covers a real descent. A 4 FPS
    # sample grid adds up to one plateau step, which must not inflate the
    # measured descent time.
    descent_duration: Optional[float] = None
    descent_delta = 0.0
    fallback_delta = 0.0
    fallback_duration: Optional[float] = None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            duration = points[j][0] - points[i][0]
            if duration <= 0 or duration > DESCENT_MAX_DURATION_SEC:
                continue
            delta = points[j][1] - points[i][1]
            if delta >= DESCENT_DELTA_THRESHOLD:
                if descent_duration is None or duration < descent_duration - 1e-9:
                    descent_duration = duration
                    descent_delta = delta
                elif abs(duration - descent_duration) <= 1e-9:
                    descent_delta = max(descent_delta, delta)
            elif delta > fallback_delta:
                fallback_delta = delta
                fallback_duration = duration
    if descent_duration is not None:
        return descent_delta, descent_duration
    return fallback_delta, fallback_duration


def _centroid_speed(samples: Sequence[TimedSample], span_sec: float) -> float:
    if len(samples) < 2:
        return 0.0
    latest = samples[-1]
    earlier = [s for s in samples if latest.t - s.t <= span_sec]
    if len(earlier) < 2:
        return 0.0
    first = earlier[0]
    if (
        first.features.centroid_x is None
        or first.features.centroid_y is None
        or latest.features.centroid_x is None
        or latest.features.centroid_y is None
    ):
        return 0.0
    dt = max(latest.t - first.t, 0.01)
    distance = math.hypot(
        latest.features.centroid_x - first.features.centroid_x,
        latest.features.centroid_y - first.features.centroid_y,
    )
    return distance / dt


def _horizontal_displacement(samples: Sequence[TimedSample], span_sec: float) -> float:
    if len(samples) < 2:
        return 0.0
    latest = samples[-1]
    earlier = [s for s in samples if latest.t - s.t <= span_sec]
    if len(earlier) < 2:
        return 0.0
    xs = [s.features.centroid_x for s in earlier if s.features.centroid_x is not None]
    if len(xs) < 2:
        return 0.0
    return max(xs) - min(xs)


def classify_window(
    samples: Sequence[TimedSample],
    now: Optional[float] = None,
) -> ActivityResult:
    """Classify activity from the landmark history.

    The newest sample decides presence and posture. The window decides motion,
    descent speed, time spent down and recovery.
    """
    if not samples:
        return _no_person_result(pose_detected=False, sample_count=0)

    latest = samples[-1]
    reference_t = now if now is not None else latest.t
    window = [s for s in samples if reference_t - s.t <= WINDOW_SEC]
    if not window:
        window = [latest]

    if not latest.features.person_present:
        return _no_person_result(
            pose_detected=latest.features.pose_detected,
            sample_count=len(window),
        )

    down_samples = [s for s in window if s.features.posture == POSTURE_LYING]
    currently_down = latest.features.posture == POSTURE_LYING
    recovered = bool(down_samples) and not currently_down and (
        latest.t - down_samples[-1].t >= 0.5
    )

    recent = [s for s in window if latest.t - s.t <= DESCENT_WINDOW_SEC]
    descent_delta, descent_duration = _descent(recent)
    speed = _centroid_speed(window, 2.0)
    stillness = 1.0 - _clamp(speed / 0.06, 0.0, 1.0)
    horizontal_travel = _horizontal_displacement(window, 3.0)
    walking = (
        latest.features.posture == POSTURE_STANDING
        and horizontal_travel >= 0.10
        and speed >= 0.02
    )

    time_down: Optional[float] = None
    if currently_down and down_samples:
        time_down = round(latest.t - down_samples[0].t, 2)

    quality = latest.features.pose_quality
    unclear_share = 6.0 if quality >= 0.5 else 14.0

    raw: Dict[str, float] = {label: 0.0 for label in ACTIVITY_LABELS}

    if currently_down:
        if descent_delta >= DESCENT_DELTA_THRESHOLD and descent_duration is not None:
            if descent_duration <= RAPID_DESCENT_SEC:
                fall = 70.0 + 20.0 * stillness
            elif descent_duration <= DESCENT_MAX_DURATION_SEC:
                fall = 48.0 + 15.0 * stillness
            else:  # pragma: no cover - guarded by _descent duration limit
                fall = 18.0 + 10.0 * stillness
        else:
            # Already on the floor when the window started: no descent evidence.
            fall = 12.0 + 8.0 * (1.0 - stillness)
        if time_down is not None and time_down >= 5.0 and fall >= 45.0:
            fall = max(fall, 60.0)
        fall = _clamp(fall, 0.0, 95.0)
        raw["POSSIBLE FALL · REVIEW"] = fall
        raw["UNCLEAR / OTHER"] = unclear_share
        raw["SITTING"] = 3.0
        raw["LYING / RESTING"] = max(
            0.0, 100.0 - fall - unclear_share - 3.0
        )
    elif recovered:
        raw["STANDING"] = 62.0
        raw["WALKING"] = 12.0
        raw["SITTING"] = 10.0
        raw["UNCLEAR / OTHER"] = 8.0
        raw["POSSIBLE FALL · REVIEW"] = 4.0
        raw["LYING / RESTING"] = 4.0
    elif latest.features.posture == POSTURE_SITTING:
        raw["SITTING"] = 68.0
        raw["STANDING"] = 10.0
        raw["WALKING"] = 4.0
        raw["USING AN OBJECT"] = 8.0
        raw["UNCLEAR / OTHER"] = 8.0
        raw["POSSIBLE FALL · REVIEW"] = 2.0
    elif walking:
        raw["WALKING"] = 68.0
        raw["STANDING"] = 14.0
        raw["SITTING"] = 4.0
        raw["USING AN OBJECT"] = 6.0
        raw["UNCLEAR / OTHER"] = 6.0
        raw["POSSIBLE FALL · REVIEW"] = 2.0
    elif latest.features.posture == POSTURE_BENDING:
        raw["UNCLEAR / OTHER"] = 38.0
        raw["STANDING"] = 26.0
        raw["SITTING"] = 14.0
        raw["USING AN OBJECT"] = 10.0
        raw["POSSIBLE FALL · REVIEW"] = 8.0
        raw["LYING / RESTING"] = 4.0
    else:
        raw["STANDING"] = 70.0
        raw["WALKING"] = 8.0
        raw["SITTING"] = 6.0
        raw["USING AN OBJECT"] = 6.0
        raw["UNCLEAR / OTHER"] = 8.0
        raw["POSSIBLE FALL · REVIEW"] = 2.0

    scores = normalize_scores(raw)
    dominant = max(ACTIVITY_LABELS, key=lambda label: scores[label])

    if len(window) < MIN_TEMPORAL_SAMPLES:
        status = STATUS_WARMING_UP
    elif dominant == "UNCLEAR / OTHER" or quality < 0.35:
        status = STATUS_UNCERTAIN
    else:
        status = STATUS_OK

    diagnostics = {
        "samples_in_window": len(window),
        "window_seconds": WINDOW_SEC,
        "pose_quality": quality,
        "visible_core_landmarks": latest.features.visible_core_count,
        "descent_delta": round(descent_delta, 3),
        "descent_duration_sec": (
            round(descent_duration, 2) if descent_duration is not None else None
        ),
        "stillness": round(stillness, 3),
        "motion_speed": round(speed, 4),
        "horizontal_travel": round(horizontal_travel, 3),
        "time_down_sec": time_down,
        "recovered": recovered,
        "walking_detected": walking,
        "torso_angle_deg": (
            round(latest.features.torso_angle_deg, 1)
            if latest.features.torso_angle_deg is not None
            else None
        ),
        "hip_y": (
            round(latest.features.hip_mid_y, 3)
            if latest.features.hip_mid_y is not None
            else None
        ),
    }

    return ActivityResult(
        person_present=True,
        pose_detected=latest.features.pose_detected,
        posture=latest.features.posture,
        dominant_activity=dominant,
        activity_scores=scores,
        classifier_status=status,
        diagnostics=diagnostics,
    )


class ActivityBuffer:
    """Bounded rolling buffer of landmark-derived samples."""

    def __init__(self, maxlen: int = MAX_SAMPLES) -> None:
        self._samples: Deque[TimedSample] = deque(maxlen=maxlen)

    def add(self, t: float, features: PoseFeatures) -> TimedSample:
        sample = TimedSample(t=t, features=features)
        self._samples.append(sample)
        return sample

    def reset(self) -> None:
        self._samples.clear()

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def latest(self) -> Optional[TimedSample]:
        return self._samples[-1] if self._samples else None

    def samples(self) -> List[TimedSample]:
        return list(self._samples)

    def window(self, now: Optional[float] = None) -> List[TimedSample]:
        if not self._samples:
            return []
        reference = now if now is not None else self._samples[-1].t
        return [s for s in self._samples if reference - s.t <= WINDOW_SEC]

    def classify(self, now: Optional[float] = None) -> ActivityResult:
        return classify_window(self.samples(), now=now)


def classify_features_sequence(
    sequence: Iterable[Tuple[float, PoseFeatures]],
) -> ActivityResult:
    """Convenience helper for tests and the deterministic fall simulation."""
    buffer = ActivityBuffer()
    for t, features in sequence:
        buffer.add(t, features)
    return buffer.classify()
