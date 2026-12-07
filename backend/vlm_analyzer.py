from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from backend.config import Settings
from backend.pose_gate import BufferedFrame

logger = logging.getLogger(__name__)

# Non-uniform buffer offsets from newest (0)
TEMPORAL_OFFSETS: Tuple[int, ...] = (-59, -48, -38, -28, -19, -11, -5, 0)

UI_CLASS_LABELS: Tuple[Tuple[str, str], ...] = (
    ("sitting", "SITTING"),
    ("standing", "STANDING"),
    ("walking", "WALKING"),
    ("using_an_object", "USING AN OBJECT"),
    ("lying_resting", "LYING / RESTING"),
    ("possible_fall_review", "POSSIBLE FALL · REVIEW"),
    ("unclear_other", "UNCLEAR / OTHER"),
    ("no_person_visible", "NO PERSON VISIBLE"),
)

VLM_SYSTEM_PROMPT = """You are a clinical computer-vision fall detection and activity telemetry analyzer.
You receive 8 sequential video frames spanning up to 15 seconds, each stamped in the top-left with its actual relative time in seconds.

Analyze the temporal progression across all frames:
1. Track posture transitions (sitting, standing, walking, bending, reaching/using objects, lying down, or collapsing).
2. If downward movement occurs, measure descent duration between frame timestamps and classify as CONTROLLED_GRADUAL (>1.5s), CONTROLLED_RAPID (0.7s–1.5s), or UNCONTROLLED_COLLAPSE (<0.7s or loss of balance).
3. Inspect the resting surface (CHAIR/SOFA, BED/MATTRESS, FLOOR; CUSHIONING NEARBY ONLY, or BARE FLOOR). Any rapid or unexpected descent onto the floor or floor cushions without clear intentional exercise/sleep setup MUST elevate `possible_fall_review` (>65.0).
4. If a person previously on the floor rises back to an upright posture, explicitly state "GOT BACK UP AFTER BEING DOWN; NOW UPRIGHT" in `narrative_summary` and drop `possible_fall_review` below 10.0.
5. Write `narrative_summary` in concise, clinical ALL-CAPS (under 220 characters) citing key relative timestamps (e.g., "STANDING THEN WALKING; RAPID LOWERING TO FLOOR BETWEEN -2.8S AND -1.2S. CURRENT: LYING MOTIONLESS ON FLOOR; CUSHIONING NEARBY ONLY.").
6. Assign probability percentages across all 8 activity classes summing to 100.0."""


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
    evidence_needs_review: bool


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


def normalize_scores(scores: ClassScores) -> Dict[str, float]:
    """Clamp to [0, 100], normalize sum to 100.0, round to 1 decimal, fix drift on largest class."""
    raw_values: List[float] = []
    for field_name, _ in UI_CLASS_LABELS:
        val = float(getattr(scores, field_name, 0.0))
        if not np.isfinite(val):
            val = 0.0
        raw_values.append(max(0.0, min(100.0, val)))

    total = sum(raw_values)
    if total <= 0.0:
        # Fallback to UNCLEAR / OTHER = 100.0
        normalized = [0.0] * len(UI_CLASS_LABELS)
        unclear_idx = next(
            idx for idx, (key, _) in enumerate(UI_CLASS_LABELS) if key == "unclear_other"
        )
        normalized[unclear_idx] = 100.0
    else:
        scaled = [(v / total) * 100.0 for v in raw_values]
        normalized = [round(v, 1) for v in scaled]
        drift = round(100.0 - sum(normalized), 1)
        if drift != 0.0:
            max_idx = max(range(len(normalized)), key=lambda i: normalized[i])
            normalized[max_idx] = round(max(0.0, min(100.0, normalized[max_idx] + drift)), 1)

    return {
        ui_label: normalized[idx]
        for idx, (_, ui_label) in enumerate(UI_CLASS_LABELS)
    }


def burn_timestamp_label(bgr_image: np.ndarray, label_text: str) -> bytes:
    """Copy frame, burn crisp black-backed white monospace label in top-left, encode as JPEG."""
    stamped = bgr_image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
    pad_x, pad_y = 6, 5
    cv2.rectangle(
        stamped,
        (6, 6),
        (6 + text_w + pad_x * 2, 6 + text_h + baseline + pad_y * 2),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.putText(
        stamped,
        label_text,
        (6 + pad_x, 6 + pad_y + text_h),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".jpg", stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("Failed to encode stamped JPEG frame")
    return encoded.tobytes()


def sample_temporal_frames(buffer_frames: List[BufferedFrame]) -> List[Tuple[str, bytes]]:
    """Sample 8 unique frames, using fixed offsets once the full 60-frame window exists."""
    if not buffer_frames:
        return []

    n = len(buffer_frames)
    if n < len(TEMPORAL_OFFSETS):
        return []

    newest = buffer_frames[-1]
    newest_t = newest.t_mono

    sampled: List[Tuple[str, bytes]] = []
    if n >= 60:
        indices = [(n - 1) + offset for offset in TEMPORAL_OFFSETS]
    else:
        indices = np.rint(np.linspace(0, n - 1, len(TEMPORAL_OFFSETS))).astype(int).tolist()

    for idx in indices:
        bf = buffer_frames[idx]
        rel_sec = bf.t_mono - newest_t
        if abs(rel_sec) < 0.05:
            label = "0.0S"
        else:
            label = f"{rel_sec:.1f}S"
        stamped_jpeg = burn_timestamp_label(bf.bgr_image, label)
        sampled.append((label, stamped_jpeg))
    return sampled


class VLMAnalyzer:
    """Stage 2 multimodal temporal analysis using the configured Gemini model."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client: Optional[genai.Client] = None
        if settings.gemini_ready:
            self.client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=45_000),
            )

    async def analyze_buffer(
        self,
        buffer_frames: List[BufferedFrame],
        trigger_label: str,
    ) -> VLMCallOutput:
        sampled = await asyncio.to_thread(sample_temporal_frames, buffer_frames)
        if not sampled:
            raise ValueError("Cannot analyze empty frame buffer")

        if self.client is None:
            if not self.settings.gemini_enabled:
                raise RuntimeError("Gemini analysis is disabled by GEMINI_ENABLED")
            raise RuntimeError("GEMINI_API_KEY is not configured")

        parts: List[types.Part] = []
        for _, jpeg_bytes in sampled:
            parts.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))
        parts.append(
            types.Part.from_text(
                text=f"STAGE 1 TRIGGER: {trigger_label}. Analyze these 8 frames and return the structured JSON."
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=VLM_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=VLMAnalysisResult,
        )

        request_started = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self.client.models.generate_content,
                    model=self.settings.gemini_model,
                    contents=parts,
                    config=config,
                ),
                timeout=50.0,
            )
        except Exception as exc:
            logger.error(
                "Gemini API request failed for model %s (%s)",
                self.settings.gemini_model,
                type(exc).__name__,
            )
            raise
        request_duration_ms = max(
            1, int((time.perf_counter() - request_started) * 1000)
        )
        logger.info(
            "Gemini response received: model=%s duration_ms=%d",
            self.settings.gemini_model,
            request_duration_ms,
        )

        try:
            parsed: Optional[VLMAnalysisResult] = getattr(response, "parsed", None)
            if parsed is None:
                parsed = VLMAnalysisResult.model_validate_json(response.text)
        except Exception as exc:
            logger.error("Gemini structured response parsing failed (%s)", type(exc).__name__)
            raise

        narrative = parsed.narrative_summary.strip().upper()[:220]
        scores_ui = normalize_scores(parsed.scores)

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
            input_tokens,
            output_tokens,
            thinking_tokens,
            self.settings,
        )

        logger.info(
            "Gemini analysis parsed: input_tokens=%s output_tokens=%s thinking_tokens=%s scores=%s",
            input_tokens,
            output_tokens,
            thinking_tokens,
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
