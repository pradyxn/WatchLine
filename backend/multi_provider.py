from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional

import httpx

from backend.config import Settings, is_real_gemini_key
from backend.pose_gate import BufferedFrame
from backend.vlm_analyzer import (
    VLMAnalysisResult,
    VLMCallOutput,
    VLMAnalyzer as GeminiAnalyzer,
    VLM_SYSTEM_PROMPT,
    normalize_scores,
    sample_temporal_frames,
)

logger = logging.getLogger(__name__)

# Providers are tried in this order. No paid provider is included.
GROQ_MODEL = "qwen/qwen3.8-27b"
CLOUDFLARE_MODEL = "@cf/meta/llama-4-scout-17b-16e-instruct"
GROQ_MAX_IMAGES = 3
_PROVIDER_COOLDOWNS: Dict[str, float] = {}


class MultiProviderVLMAnalyzer:
    """Free-tier-only vision provider router with sequential failover."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.gemini = GeminiAnalyzer(settings)
        self.provider_cooldowns = _PROVIDER_COOLDOWNS
        self.last_provider = "NONE"
        self.last_model = "NONE"
        self.last_provider_error: Optional[str] = None

    @property
    def available_providers(self) -> List[str]:
        providers: List[str] = []
        if settings_flag(self.settings.groq_free_tier_only) and self.settings.groq_api_key.strip():
            providers.append("GROQ")
        if (
            settings_flag(self.settings.cloudflare_free_tier_only)
            and self.settings.cloudflare_account_id.strip()
            and self.settings.cloudflare_api_token.strip()
        ):
            providers.append("CLOUDFLARE")
        if (
            self.settings.gemini_enabled
            and self.settings.gemini_free_tier_only
            and is_real_gemini_key(self.settings.gemini_api_key)
        ):
            providers.append("GEMINI")
        configured_order = [
            item.strip().upper()
            for item in self.settings.ai_provider_order.split(",")
            if item.strip()
        ]
        return [provider for provider in configured_order if provider in providers]

    async def close(self) -> None:
        await self.gemini.close()

    async def analyze_buffer(
        self,
        buffer_frames: List[BufferedFrame],
        trigger_label: str,
    ) -> VLMCallOutput:
        sampled = await asyncio.to_thread(sample_temporal_frames, buffer_frames)
        if not sampled:
            raise ValueError("Cannot analyze empty frame buffer")

        failures: List[str] = []
        for provider in self.available_providers:
            now = time.monotonic()
            if now < self.provider_cooldowns.get(provider, 0.0):
                continue
            try:
                if provider == "GROQ":
                    result = await self._call_groq(sampled, trigger_label)
                    model = GROQ_MODEL
                elif provider == "CLOUDFLARE":
                    result = await self._call_cloudflare(sampled, trigger_label)
                    model = CLOUDFLARE_MODEL
                else:
                    result = await self.gemini.analyze_buffer(buffer_frames, trigger_label)
                    result = replace(result, call_cost_usd=0.0, cost_uncertain=False)
                    model = self.settings.gemini_model

                self.last_provider = provider
                self.last_model = model
                self.last_provider_error = None
                self.provider_cooldowns.pop(provider, None)
                logger.info("Vision provider succeeded: provider=%s model=%s", provider, model)
                return result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                status = _http_status(exc)
                cooldown = _cooldown_seconds(provider, status, exc)
                self.provider_cooldowns[provider] = time.monotonic() + cooldown
                reason = f"{provider}:{status or type(exc).__name__}"
                failures.append(reason)
                self.last_provider_error = reason
                logger.warning(
                    "Vision provider failed; trying next configured provider: provider=%s status=%s cooldown_sec=%d error=%s",
                    provider,
                    status,
                    int(cooldown),
                    type(exc).__name__,
                )

        self.last_provider = "NONE"
        self.last_model = "NONE"
        raise RuntimeError(
            "NO_FREE_VISION_PROVIDER_AVAILABLE"
            + (": " + ", ".join(failures) if failures else "")
        )

    async def _call_groq(self, sampled, trigger_label: str) -> VLMCallOutput:
        # Groq Qwen Vision accepts at most three images per request. Preserve
        # temporal coverage by selecting the beginning, midpoint, and newest frame.
        selected = [sampled[0], sampled[len(sampled) // 2], sampled[-1]]
        prompt = _provider_prompt(trigger_label)
        content: List[dict] = [{"type": "text", "text": prompt}]
        for label, jpeg in selected:
            encoded = base64.b64encode(jpeg).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
            })
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [{"role": "user", "content": content}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.1,
                    "max_completion_tokens": 900,
                },
            )
            response.raise_for_status()
            data = response.json()
        text = data["choices"][0]["message"]["content"]
        return _to_result(text, data.get("usage"), "GROQ", int((time.perf_counter() - started) * 1000))

    async def _call_cloudflare(self, sampled, trigger_label: str) -> VLMCallOutput:
        selected = [sampled[0], sampled[len(sampled) // 2], sampled[-1]]
        content: List[dict] = [{"type": "text", "text": _provider_prompt(trigger_label)}]
        for label, jpeg in selected:
            encoded = base64.b64encode(jpeg).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
            })
        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{self.settings.cloudflare_account_id}/ai/v1/chat/completions"
        )
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {self.settings.cloudflare_api_token}"},
                json={
                    "model": CLOUDFLARE_MODEL,
                    "messages": [{"role": "user", "content": content}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.1,
                    "max_tokens": 900,
                },
            )
            response.raise_for_status()
            data = response.json()
        text = data["choices"][0]["message"]["content"]
        return _to_result(text, data.get("usage"), "CLOUDFLARE", int((time.perf_counter() - started) * 1000))


def settings_flag(value: bool) -> bool:
    return value is True


def _http_status(exc: Exception) -> Optional[int]:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _cooldown_seconds(provider: str, status: Optional[int], exc: Exception) -> float:
    if status == 429:
        response = getattr(exc, "response", None)
        retry_after = getattr(response, "headers", {}).get("retry-after")
        try:
            if retry_after:
                return max(30.0, min(float(retry_after), 86400.0))
        except (TypeError, ValueError):
            pass
        # Gemini free-tier exhaustion is commonly a daily quota; avoid hammering it.
        return 6 * 60 * 60 if provider in {"GEMINI", "CLOUDFLARE"} else 5 * 60
    if status in (401, 403):
        return 24 * 60 * 60
    return 90.0


def _provider_prompt(trigger_label: str) -> str:
    prompt = VLM_SYSTEM_PROMPT.replace(
        "You receive 8 sequential video frames spanning up to 15 seconds",
        "You receive 3 chronologically spaced video frames sampled from a buffer spanning up to 15 seconds",
    )
    return (prompt + f"\nSTAGE 1 TRIGGER: {trigger_label}. "
        "Return exactly one JSON object with keys: narrative_summary (string), "
        "lowering_speed_category (string), lowering_duration_sec (number), "
        "body_support_context (string), scores (object containing numeric sitting, standing, "
        "walking, using_an_object, lying_resting, possible_fall_review, unclear_other, "
        "no_person_visible), and evidence_needs_review (boolean). "
        "All eight scores must sum to 100. Do not add markdown or other text.")


def _to_result(text: str, usage: Optional[dict], provider: str, duration_ms: int) -> VLMCallOutput:
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{provider} returned an empty response")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    parsed = VLMAnalysisResult.model_validate_json(cleaned)
    scores_ui = normalize_scores(parsed.scores)
    input_tokens = output_tokens = None
    if isinstance(usage, dict):
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
    return VLMCallOutput(
        narrative=parsed.narrative_summary.strip().upper()[:220],
        scores_ui=scores_ui,
        raw_scores=parsed.scores,
        evidence_needs_review=bool(parsed.evidence_needs_review),
        lowering_speed_category=parsed.lowering_speed_category,
        lowering_duration_sec=float(parsed.lowering_duration_sec),
        body_support_context=parsed.body_support_context,
        # These providers are activated only in explicitly confirmed free-tier mode.
        call_cost_usd=0.0,
        cost_uncertain=False,
        request_duration_ms=max(1, duration_ms),
        input_tokens=int(input_tokens) if input_tokens is not None else None,
        output_tokens=int(output_tokens) if output_tokens is not None else None,
    )
