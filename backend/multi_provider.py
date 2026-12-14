"""Free-tier-only vision provider router for landmark analysis.

Order: Groq -> Cloudflare Workers AI -> Gemini. Every provider receives the
same structured landmark series. No camera image is ever sent, so the router is
safe in both privacy modes; CLOUD_ASSISTED only decides whether it runs at all.

Provider flags are operator confirmations, not a guarantee that a vendor will
not bill. Keep every provider account on its free plan.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import httpx

from backend.activity import TimedSample
from backend.config import Settings, is_real_gemini_key
from backend.vlm_analyzer import (
    VLM_SYSTEM_PROMPT,
    GeminiAnalysisError,
    VLMAnalyzer,
    VLMAnalysisResult,
    VLMCallOutput,
    build_landmark_series,
    scores_to_labels,
)
from backend.activity import normalize_scores

logger = logging.getLogger(__name__)

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
CLOUDFLARE_ENDPOINT = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
PROVIDER_COOLDOWNS: Dict[str, float] = {}

JSON_INSTRUCTION = (
    "Return exactly one JSON object with keys: narrative_summary (string), "
    "lowering_speed_category (string), lowering_duration_sec (number), "
    "body_support_context (string), scores (object with numeric sitting, standing, "
    "walking, using_an_object, lying_resting, possible_fall_review, unclear_other, "
    "no_person_visible), and evidence_needs_review (boolean). All eight scores must "
    "sum to 100. Do not add markdown or other text."
)


class ProviderRouterError(RuntimeError):
    """No free provider produced a valid result."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class ProviderAnalysis:
    output: VLMCallOutput
    provider: str
    model: str


def _http_status(exc: BaseException) -> Optional[int]:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _cooldown_seconds(provider: str, status: Optional[int]) -> float:
    if status == 429:
        return 6 * 60 * 60 if provider in {"GEMINI", "CLOUDFLARE"} else 5 * 60
    if status in (401, 403):
        return 24 * 60 * 60
    return 90.0


def _parse_json_object(text: str) -> VLMAnalysisResult:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("provider returned an empty response")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    return VLMAnalysisResult.model_validate_json(cleaned)


def _to_output(parsed: VLMAnalysisResult, provider: str, duration_ms: int) -> VLMCallOutput:
    return VLMCallOutput(
        narrative=parsed.narrative_summary.strip().upper()[:220],
        scores_ui=normalize_scores(scores_to_labels(parsed.scores)),
        raw_scores=parsed.scores,
        evidence_needs_review=bool(parsed.evidence_needs_review),
        lowering_speed_category=parsed.lowering_speed_category,
        lowering_duration_sec=float(parsed.lowering_duration_sec),
        body_support_context=parsed.body_support_context,
        # Free-tier providers are reported as zero spend; the flag is an
        # operator confirmation, not a billing guarantee.
        call_cost_usd=0.0,
        cost_uncertain=False,
        request_duration_ms=max(1, duration_ms),
        input_tokens=None,
        output_tokens=None,
        thinking_tokens=None,
    )


def _landmark_prompt(trigger_label: str, series: List[Dict[str, object]]) -> str:
    payload = {
        "trigger": trigger_label,
        "sample_count": len(series),
        "window_seconds": 20,
        "samples": series,
    }
    return (
        VLM_SYSTEM_PROMPT
        + "\nPOSE LANDMARK TELEMETRY (no images):\n"
        + json.dumps(payload, separators=(",", ":"))
        + "\n"
        + JSON_INSTRUCTION
    )


class ProviderRouter:
    """Sequential failover across the configured free-tier providers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.gemini = VLMAnalyzer(settings)
        self.cooldowns = PROVIDER_COOLDOWNS
        self.last_provider = "NONE"
        self.last_model = "NONE"
        self.last_error: Optional[str] = None

    def available_providers(self) -> List[str]:
        configured: List[str] = []
        if self.settings.groq_free_tier_only and self.settings.groq_api_key.strip():
            configured.append("GROQ")
        if (
            self.settings.cloudflare_free_tier_only
            and self.settings.cloudflare_account_id.strip()
            and self.settings.cloudflare_api_token.strip()
        ):
            configured.append("CLOUDFLARE")
        if (
            self.settings.gemini_enabled
            and self.settings.gemini_free_tier_only
            and is_real_gemini_key(self.settings.gemini_api_key)
        ):
            configured.append("GEMINI")
        order = [
            item.strip().upper()
            for item in self.settings.ai_provider_order.split(",")
            if item.strip()
        ]
        return [provider for provider in order if provider in configured]

    def status(self) -> Dict[str, object]:
        return {
            "available": self.available_providers(),
            "last_provider": self.last_provider,
            "last_model": self.last_model,
            "last_error": self.last_error,
        }

    async def close(self) -> None:
        await self.gemini.close()

    async def analyze_landmarks(
        self,
        samples: Sequence[TimedSample],
        trigger_label: str,
    ) -> ProviderAnalysis:
        series = build_landmark_series(samples)
        if not series:
            raise ProviderRouterError(
                "NO_LANDMARKS", "No landmark samples are available for analysis"
            )

        failures: List[str] = []
        for provider in self.available_providers():
            if time.monotonic() < self.cooldowns.get(provider, 0.0):
                failures.append(f"{provider}:COOLDOWN")
                continue
            try:
                if provider == "GROQ":
                    output = await self._call_groq(series, trigger_label)
                    model = self.settings.groq_model
                elif provider == "CLOUDFLARE":
                    output = await self._call_cloudflare(series, trigger_label)
                    model = self.settings.cloudflare_model
                else:
                    output = await self.gemini.analyze_landmarks(samples, trigger_label)
                    model = self.settings.gemini_model
                self.last_provider = provider
                self.last_model = model
                self.last_error = None
                self.cooldowns.pop(provider, None)
                logger.info(
                    "Landmark provider succeeded: provider=%s model=%s", provider, model
                )
                return ProviderAnalysis(output=output, provider=provider, model=model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - failover to the next provider
                status = _http_status(exc)
                self.cooldowns[provider] = time.monotonic() + _cooldown_seconds(
                    provider, status
                )
                reason = f"{provider}:{status or type(exc).__name__}"
                failures.append(reason)
                self.last_error = reason
                logger.warning(
                    "Landmark provider failed; trying next: provider=%s status=%s error=%s",
                    provider,
                    status,
                    type(exc).__name__,
                )

        self.last_provider = "NONE"
        self.last_model = "NONE"
        raise ProviderRouterError(
            "NO_FREE_VISION_PROVIDER_AVAILABLE",
            "No free vision provider produced a result"
            + (": " + ", ".join(failures) if failures else ""),
        )

    async def _call_groq(
        self, series: List[Dict[str, object]], trigger_label: str
    ) -> VLMCallOutput:
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                GROQ_ENDPOINT,
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                json={
                    "model": self.settings.groq_model,
                    "messages": [
                        {"role": "user", "content": _landmark_prompt(trigger_label, series)}
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.1,
                    "max_completion_tokens": 500,
                },
            )
            response.raise_for_status()
            data = response.json()
        text = data["choices"][0]["message"]["content"]
        parsed = _parse_json_object(text)
        return _to_output(
            parsed, "GROQ", int((time.perf_counter() - started) * 1000)
        )

    async def _call_cloudflare(
        self, series: List[Dict[str, object]], trigger_label: str
    ) -> VLMCallOutput:
        started = time.perf_counter()
        url = CLOUDFLARE_ENDPOINT.format(
            account=self.settings.cloudflare_account_id,
            model=self.settings.cloudflare_model,
        )
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {self.settings.cloudflare_api_token}"},
                json={
                    "messages": [
                        {"role": "user", "content": _landmark_prompt(trigger_label, series)}
                    ],
                    "max_tokens": 500,
                    "temperature": 0.1,
                },
            )
            response.raise_for_status()
            data = response.json()
        result = data.get("result") if isinstance(data, dict) else None
        text = result.get("response") if isinstance(result, dict) else None
        if not isinstance(text, str):
            raise ValueError("Cloudflare returned no text response")
        parsed = _parse_json_object(text)
        return _to_output(
            parsed, "CLOUDFLARE", int((time.perf_counter() - started) * 1000)
        )


__all__ = [
    "ProviderAnalysis",
    "ProviderRouter",
    "ProviderRouterError",
    "GeminiAnalysisError",
]
