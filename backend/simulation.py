"""Deterministic synthetic landmark sequences for the SIMULATE FALL control.

The simulation feeds real landmark geometry through the real classifier, so the
dashboard shows genuine classifier output. It is always labelled as simulated
and it never produces a live pose result.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from backend.landmarks import LANDMARK_COUNT

Landmark = Dict[str, float]


def _blank() -> List[Landmark]:
    return [
        {"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.0, "presence": 0.0}
        for _ in range(LANDMARK_COUNT)
    ]


def _set(points: List[Landmark], index: int, x: float, y: float, visibility: float = 0.95) -> None:
    points[index] = {
        "x": x,
        "y": y,
        "z": 0.0,
        "visibility": visibility,
        "presence": visibility,
    }


def standing_landmarks() -> List[Landmark]:
    points = _blank()
    _set(points, 0, 0.50, 0.14)
    _set(points, 11, 0.42, 0.28)
    _set(points, 12, 0.58, 0.28)
    _set(points, 13, 0.40, 0.40)
    _set(points, 14, 0.60, 0.40)
    _set(points, 15, 0.39, 0.52)
    _set(points, 16, 0.61, 0.52)
    _set(points, 23, 0.45, 0.55)
    _set(points, 24, 0.55, 0.55)
    _set(points, 25, 0.45, 0.72)
    _set(points, 26, 0.55, 0.72)
    _set(points, 27, 0.45, 0.90)
    _set(points, 28, 0.55, 0.90)
    return points


def lying_landmarks() -> List[Landmark]:
    points = _blank()
    _set(points, 0, 0.18, 0.80)
    _set(points, 11, 0.30, 0.78)
    _set(points, 12, 0.30, 0.86)
    _set(points, 13, 0.24, 0.78)
    _set(points, 14, 0.24, 0.86)
    _set(points, 15, 0.18, 0.78)
    _set(points, 16, 0.18, 0.86)
    _set(points, 23, 0.62, 0.78)
    _set(points, 24, 0.62, 0.86)
    _set(points, 25, 0.76, 0.78)
    _set(points, 26, 0.76, 0.86)
    _set(points, 27, 0.90, 0.78)
    _set(points, 28, 0.90, 0.86)
    return points


def _blend(a: List[Landmark], b: List[Landmark], ratio: float) -> List[Landmark]:
    blended: List[Landmark] = []
    for first, second in zip(a, b):
        blended.append(
            {
                "x": first["x"] + (second["x"] - first["x"]) * ratio,
                "y": first["y"] + (second["y"] - first["y"]) * ratio,
                "z": 0.0,
                "visibility": max(first["visibility"], second["visibility"]),
                "presence": max(first["presence"], second["presence"]),
            }
        )
    return blended


def build_fall_sequence(
    start_t: float,
    descent_duration: float = 0.5,
    fps: float = 4.0,
) -> List[Tuple[float, List[Landmark]]]:
    """Standing, then a descent, then lying still. Times are relative seconds."""
    step = 1.0 / fps
    sequence: List[Tuple[float, List[Landmark]]] = []
    standing = standing_landmarks()
    lying = lying_landmarks()

    t = 0.0
    while t < 2.0:
        sequence.append((start_t + t, standing))
        t += step

    steps = max(1, int(round(descent_duration / step)))
    for index in range(1, steps + 1):
        ratio = index / steps
        sequence.append((start_t + t, _blend(standing, lying, ratio)))
        t += step

    for _ in range(8):
        sequence.append((start_t + t, lying))
        t += step

    return sequence
