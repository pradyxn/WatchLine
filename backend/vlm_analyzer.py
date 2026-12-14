"""Optional Stage 2 cloud analysis of landmark telemetry.

Gemini receives a compact time series of pose landmarks and derived motion
features. It never receives camera images, so its output is described as
landmark-based analysis, not direct visual scene analysis.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from backend.activity import ACTIVITY_LABELS, TimedSample, normalize_scores
from backend.config import Settings
from backend.landmarks import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
)

logger = logging.getLogger(__name__)

MAX_SERIES_POINTS = 8

KEYPOINT_NAMES: Tuple[Tuple[int, str], ...] = (
    (NOSE, "nose"),
    (LEFT_SHOULDER, "left_shoulder"),
    (RIGHT_SHOULDER, "right_shoulder"),
    (LEFT_HIP, "left_hip"),
    (RIGHT_HIP, "right_hip"),
    (LEFT_KNEE, "left_knee"),
    (RIGHT_KNEE, "right_knee"),
    (LEFT_ANKLE, "left_ankle"),
    (RIGHT_ANKLE, "right_ankle"),
)

VLM_SYSTEM_PROMPT = """You are a clinical fall-risk reasoning assistant.
You receive a time series of BlazePose landmark telemetry from a single person.
You do NOT receive camera images. Do not claim to see the scene, furniture,
objects, clothing or the floor. Reason only from the numeric landmark data.

Each sample contains: relative time in seconds, posture label, torso angle in
degrees (0 = upright, 90 = horizontal), hip height (0 = top, 1 = bottom of the
frame), centroid, bounding-box aspect ratio and visible core keypoints.

Rules:
1. Track posture transitions across the series.
2. If hip height increases quickly, measure the descent duration and label it
   CONTROLLED_GRADUAL (>1.5s), CONTROLLED_RAPID (0.7-1.5s) or
   UNCONTROLLED_COLLAPSE (<0.7s).
3. A horizontal posture alone is not a fall. A rapid uncontrolled descent that
   ends horizontal is the strongest fall signal available from landmarks.
4. If the person was down and is now upright, say "GOT BACK UP AFTER BEING
   DOWN; NOW UPRIGHT" and keep possible_fall_review below 10.
5. Set body_support_context to "UNKNOWN" unless the landmarks prove otherwise.
6. Write narrative_summary in concise clinical ALL-CAPS, under 220 characters.
7. Assign percentages across all 8 classes. They must sum to 100.
8. Set evidence_needs_review to true when the landmark evidence is ambiguous.
"""


class ClassScores(BaseModel):
    sitting: float
    standing: float
    walking: float
    using_an_object: float
    lying_resting: float
    possible_fall_review: float
    unclear_other: float
    no_person_visible: float


class VLMAnalysisResult(BaseModel):
    narrative_summary: str
    lowering_speed_category: str
    lowering_duration_sec: float
    body_support_context: str
    scores: ClassScores
    evidence_needs_review: bool = False


@dataclass
class VLMCallOutput:
    narrative: str
    scores_ui: Dict[str, float]
    raw_scores: ClassScores
    evidence_needs_review: bool
    lowering_speed_category: str
    lowering_duration_sec: float
    body_support_context: str
    call_cost_usd: float
    cost_uncertain: bool
    request_duration_ms: int
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    thinking_tokens: Optional[int]


class GeminiAnalysisError(RuntimeError):
    """Gemini failure with a stable code for the UI."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def estimate_usage_cost(
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    thinking_tokens: Optional[int],
    settings: Settings,
) -> Tuple[float, bool]:
    """Estimate USD cost; mark unknown thinking-token usage as uncertain."""
    if input_tokens is None or output_tokens is None:
        return 0.0, True
    billable_output_tokens = output_tokens + (thinking_tokens or 0)
    cost = (
        input_tokens * settings.gemini_input_cost_per_1m
        + billable_output_tokens * settings.gemini_output_cost_per_1m
    ) / 1_000_000.0
    return cost, thinking_tokens is None


def scores_to_labels(scores: ClassScores) -> Dict[str, float]:
    """Map the Gemini schema onto the shared dashboard labels."""
    return {
        "SITTING": float(scores.sitting),
        "STANDING": float(scores.standing),
        "WALKING": float(scores.walking),
        "USING AN OBJECT": float(scores.using_an_object),
        "LYING / RESTING": float(scores.lying_resting),
        "POSSIBLE FALL · REVIEW": float(scores.possible_fall_review),
        "UNCLEAR / OTHER": float(scores.unclear_other),
        "NO PERSON VISIBLE": float(scores.no_person_visible),
    }


def build_landmark_series(
    samples: Sequence[TimedSample],
    max_points: int = MAX_SERIES_POINTS,
) -> List[Dict[str, object]]:
    """Sample the window into a compact, image-free landmark series."""
    if not samples:
        return []
    count = min(max_points, len(samples))
    if count == 1:
        chosen = [samples[-1]]
    else:
        indices = np.rint(np.linspace(0, len(samples) - 1, count)).astype(int).tolist()
        chosen = [samples[index] for index in indices]

    newest_t = samples[-1].t
    series: List[Dict[str, object]] = []
    for sample in chosen:
        features = sample.features
        entry: Dict[str, object] = {
            "t_rel_sec": round(sample.t - newest_t, 1),
            "posture": features.posture,
            "person_present": features.person_present,
            "torso_angle_deg": (
                round(features.torso_angle_deg, 1)
                if features.torso_angle_deg is not None
                else None
            ),
            "hip_y": (
                round(features.hip_mid_y, 3)
                if features.hip_mid_y is not None
                else None
            ),
            "centroid": [
                round(features.centroid_x, 3) if features.centroid_x is not None else None,
                round(features.centroid_y, 3) if features.centroid_y is not None else None,
            ],
            "bbox_aspect": (
                round(features.bbox_aspect, 3)
                if features.bbox_aspect is not None
                else None
            ),
            "visible_core": features.visible_core_count,
            "pose_quality": features.pose_quality,
        }
        series.append(entry)
    return series


def _is_transient(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    markers = ("429", "rate limit", "resource_exhausted", "503", "unavailable", "timeout", "deadline")
    return any(marker in text for marker in markers)


def _error_code(exc: BaseException) -> str:
    text = f"{type(exc).__name__} {exc}".lower()
    if "timeout" in text or "deadline" in text:
        return "TIMEOUT"
    if "429" in text or "rate limit" in text or "resource_exhausted" in text:
        return "RATE_LIMIT"
    if "503" in text or "unavailable" in text or "overloaded" in text:
        return "SERVICE_UNAVAILABLE"
    if "api key" in text or "permission" in text or "unauthenticated" in text or "401" in text or "403" in text:
        return "INVALID_API_KEY"
    if "404" in text or "not found" in text or "model" in text and "not" in text:
        return "MODEL_UNAVAILABLE"
    return "REQUEST_FAILED"


class VLMAnalyzer:
    """Stage 2 landmark analysis using the configured Gemini model."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client: Optional[genai.Client] = None
        if settings.gemini_ready:
            self.client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=int(settings.gemini_timeout_sec * 1000)
                ),
            )

    async def close(self) -> None:
        """Release the client. The SDK holds no long-lived connection."""
        self.client = None

    async def analyze_landmarks(
        self,
        samples: Sequence[TimedSample],
        trigger_label: str,
    ) -> VLMCallOutput:
        if self.client is None:
            if not self.settings.gemini_enabled:
                raise GeminiAnalysisError("DISABLED", "Gemini analysis is disabled")
            raise GeminiAnalysisError("UNCONFIGURED", "GEMINI_API_KEY is not configured")

        series = build_landmark_series(samples)
        if not series:
            raise GeminiAnalysisError(
                "INVALID_RESPONSE", "No landmark samples are available for analysis"
            )

        payload = {
            "trigger": trigger_label,
            "sample_count": len(series),
            "window_seconds": 20,
            "samples": series,
        }
        contents = [
            types.Part.from_text(
                text=(
                    "POSE LANDMARK TELEMETRY (no images):\n"
                    + json.dumps(payload, separators=(",", ":"))
                    + "\nReturn the structured JSON analysis."
                )
            )
        ]
        config = types.GenerateContentConfig(
            system_instruction=VLM_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=VLMAnalysisResult,
        )

        attempts = max(1, int(self.settings.gemini_max_retries) + 1)
        last_error: Optional[BaseException] = None
        request_started = time.perf_counter()
        response = None

        for attempt in range(attempts):
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.client.models.generate_content,
                        model=self.settings.gemini_model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self.settings.gemini_timeout_sec,
                )
                last_error = None
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - mapped to a stable code
                last_error = exc
                if attempt + 1 < attempts and _is_transient(exc):
                    logger.warning(
                        "Gemini transient failure (%s); retrying once", type(exc).__name__
                    )
                    await asyncio.sleep(0.5)
                    continue
                break

        request_duration_ms = max(1, int((time.perf_counter() - request_started) * 1000))

        if last_error is not None or response is None:
            code = _error_code(last_error) if last_error is not None else "REQUEST_FAILED"
            logger.error(
                "Gemini request failed: model=%s code=%s duration_ms=%d error_type=%s",
                self.settings.gemini_model,
                code,
                request_duration_ms,
                type(last_error).__name__ if last_error else "None",
            )
            raise GeminiAnalysisError(code, f"Gemini request failed ({code})")

        try:
            parsed: Optional[VLMAnalysisResult] = getattr(response, "parsed", None)
            if parsed is None:
                parsed = VLMAnalysisResult.model_validate_json(response.text)
        except Exception as exc:  # noqa: BLE001
            logger.error("Gemini structured response parsing failed (%s)", type(exc).__name__)
            raise GeminiAnalysisError(
                "INVALID_RESPONSE", "Gemini returned an invalid structured response"
            ) from exc

        narrative = parsed.narrative_summary.strip().upper()[:220]
        scores_ui = normalize_scores(scores_to_labels(parsed.scores))

        usage = getattr(response, "usage_metadata", None)
        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        thinking_tokens: Optional[int] = None
        if usage is not None:
            prompt_count = getattr(usage, "prompt_token_count", None)
            output_count = getattr(usage, "candidates_token_count", None)
            thinking_count = getattr(usage, "thoughts_token_count", None)
            if prompt_count is not None:
                input_tokens = int(prompt_count)
            if output_count is not None:
                output_tokens = int(output_count)
            if thinking_count is not None:
                thinking_tokens = int(thinking_count)

        call_cost, cost_uncertain = estimate_usage_cost(
            input_tokens, output_tokens, thinking_tokens, self.settings
        )

        logger.info(
            "Gemini landmark analysis parsed: input_tokens=%s output_tokens=%s scores=%s",
            input_tokens,
            output_tokens,
            scores_ui,
        )

        return VLMCallOutput(
            narrative=narrative,
            scores_ui=scores_ui,
            raw_scores=parsed.scores,
            evidence_needs_review=bool(parsed.evidence_needs_review),
            lowering_speed_category=parsed.lowering_speed_category,
            lowering_duration_sec=float(parsed.lowering_duration_sec),
            body_support_context=parsed.body_support_context,
            call_cost_usd=call_cost,
            cost_uncertain=cost_uncertain,
            request_duration_ms=request_duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
        )


__all__ = [
    "ACTIVITY_LABELS",
    "ClassScores",
    "GeminiAnalysisError",
    "VLMAnalysisResult",
    "VLMAnalyzer",
    "VLMCallOutput",
    "build_landmark_series",
    "estimate_usage_cost",
    "scores_to_labels",
]
