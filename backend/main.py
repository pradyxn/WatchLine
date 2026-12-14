from __future__ import annotations

import base64
import asyncio
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import cv2
import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response
from starlette.websockets import WebSocketState

from backend.config import get_settings, is_real_gemini_key
from backend.activity_classifier import classify_activity
from backend.escalation import EscalationEvent, EscalationManager
from backend.pose_gate import (
    TRIGGER_NO_CHANGE,
    TRIGGER_PRIORITY,
    PoseGate,
    ensure_pose_model,
)
from backend.vlm_analyzer import UI_CLASS_LABELS
from backend.multi_provider import MultiProviderVLMAnalyzer
from backend.frame_utils import decode_jpeg_base64, letterbox_bgr_frame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

pose_model_path: Optional[Path] = None
pose_runtime_ready = False
pose_runtime_error: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pose_model_path, pose_runtime_ready, pose_runtime_error
    settings = get_settings()
    models_dir = settings.models_dir
    if not models_dir.is_absolute():
        models_dir = BASE_DIR / models_dir
    try:
        pose_model_path = await asyncio.to_thread(
            ensure_pose_model,
            models_dir,
            settings.pose_model_filename,
            settings.pose_model_url,
        )
        probe = await asyncio.to_thread(PoseGate, model_path=pose_model_path)
        pose_runtime_ready = probe.initialized
        probe.close()
        if not pose_runtime_ready:
            raise RuntimeError("MediaPipe PoseLandmarker did not initialize.")
        pose_runtime_error = None
        logger.info("MediaPipe PoseLandmarker initialized successfully.")
    except Exception as exc:
        logger.error("MediaPipe readiness check failed (%s)", type(exc).__name__)
        pose_model_path = None
        pose_runtime_ready = False
        pose_runtime_error = type(exc).__name__
    try:
        yield
    finally:
        pose_runtime_ready = False


app = FastAPI(title="Hybrid AI Fall Detection & Activity Monitor", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def disable_frontend_asset_caching(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


MAX_VOICE_AUDIO_BYTES = 4 * 1024 * 1024
CLOUDFLARE_WHISPER_MODEL = "@cf/openai/whisper-large-v3-turbo"
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"


@app.post("/api/transcribe")
async def transcribe_voice_checkin(file: UploadFile = File(...)) -> dict:
    """Transcribe a short, consented voice check-in using configured free-tier providers."""
    settings = get_settings()
    cloudflare_ready = bool(
        settings.cloudflare_free_tier_only
        and settings.cloudflare_account_id.strip()
        and settings.cloudflare_api_token.strip()
    )
    groq_ready = bool(settings.groq_free_tier_only and settings.groq_api_key.strip())
    providers = (["CLOUDFLARE"] if cloudflare_ready else []) + (["GROQ"] if groq_ready else [])
    if not providers:
        raise HTTPException(
            status_code=503,
            detail="No speech transcription provider is configured with free-tier-only confirmation.",
        )

    allowed_types = {
        "audio/webm", "audio/ogg", "audio/wav", "audio/x-wav",
        "audio/mpeg", "audio/mp4", "audio/m4a", "audio/flac",
    }
    content_type = (file.content_type or "").split(";", 1)[0].lower()
    if content_type not in allowed_types:
        await file.close()
        raise HTTPException(status_code=415, detail="Unsupported audio format.")

    audio_bytes = await file.read(MAX_VOICE_AUDIO_BYTES + 1)
    if not audio_bytes or len(audio_bytes) > MAX_VOICE_AUDIO_BYTES:
        await file.close()
        raise HTTPException(status_code=413, detail="Audio must be between 1 byte and 4 MB.")

    last_status: Optional[int] = None
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            for provider in providers:
                try:
                    if provider == "CLOUDFLARE":
                        encoded_audio = base64.b64encode(audio_bytes).decode("ascii")
                        url = (
                            "https://api.cloudflare.com/client/v4/accounts/"
                            f"{settings.cloudflare_account_id}/ai/run/{CLOUDFLARE_WHISPER_MODEL}"
                        )
                        response = await client.post(
                            url,
                            headers={"Authorization": f"Bearer {settings.cloudflare_api_token}"},
                            json={
                                "audio": encoded_audio,
                                "task": "transcribe",
                                "language": "en",
                                "initial_prompt": (
                                    "WatchLine safety check-in. Phrases may include: I'm okay, "
                                    "I'm good, I'm fine, I'm not okay, I fell, I need help, "
                                    "help me, alert my family, or call emergency services."
                                ),
                            },
                        )
                    else:
                        response = await client.post(
                            "https://api.groq.com/openai/v1/audio/transcriptions",
                            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                            data={
                                "model": GROQ_WHISPER_MODEL,
                                "language": "en",
                                "response_format": "json",
                                "temperature": "0",
                                "prompt": (
                                    "WatchLine fall safety check-in. Common phrases: I am okay, "
                                    "I am good, I am fine, I am alright, I am not okay, I am hurt, "
                                    "I fell, I need help, help me, call my family, alert my "
                                    "emergency contact, call emergency services."
                                ),
                            },
                            files={
                                "file": (
                                    file.filename or "voice-checkin.webm",
                                    audio_bytes,
                                    content_type,
                                )
                            },
                        )

                    response.raise_for_status()
                    payload = response.json()
                    result = payload.get("result", payload) if isinstance(payload, dict) else {}
                    transcription_info = (
                        result.get("transcription_info")
                        if isinstance(result, dict)
                        else None
                    )
                    transcription_info = (
                        transcription_info if isinstance(transcription_info, dict) else {}
                    )
                    transcript = str(
                        (result.get("text") if isinstance(result, dict) else None)
                        or transcription_info.get("text")
                        or (payload.get("text") if isinstance(payload, dict) else None)
                        or ""
                    ).strip()
                    if transcript:
                        return {
                            "transcript": transcript,
                            "provider": provider,
                            "model": (
                                CLOUDFLARE_WHISPER_MODEL
                                if provider == "CLOUDFLARE"
                                else GROQ_WHISPER_MODEL
                            ),
                        }
                    logger.warning("Voice transcription provider returned no transcript: provider=%s", provider)
                except httpx.HTTPStatusError as exc:
                    last_status = exc.response.status_code
                    logger.warning(
                        "Voice transcription provider failed: provider=%s status=%s",
                        provider,
                        last_status,
                    )
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    logger.warning(
                        "Voice transcription provider failed: provider=%s error=%s",
                        provider,
                        type(exc).__name__,
                    )
    finally:
        await file.close()

    if last_status == 429:
        raise HTTPException(
            status_code=429,
            detail="Configured free-tier speech transcription providers are rate-limited. Use the response buttons.",
        )
    raise HTTPException(
        status_code=502,
        detail="Speech transcription is temporarily unavailable. Use the response buttons.",
    )

@app.get("/health")
async def health() -> dict:
    settings = get_settings()
    gemini_configured = (
        settings.gemini_enabled
        and settings.gemini_free_tier_only
        and is_real_gemini_key(settings.gemini_api_key)
    )
    configured_providers = []
    if settings.groq_free_tier_only and settings.groq_api_key.strip():
        configured_providers.append("GROQ")
    if (
        settings.cloudflare_free_tier_only
        and settings.cloudflare_account_id.strip()
        and settings.cloudflare_api_token.strip()
    ):
        configured_providers.append("CLOUDFLARE")
    if gemini_configured:
        configured_providers.append("GEMINI")
    return {
        "status": "ready" if pose_runtime_ready else "degraded",
        "mediapipe_status": "ready" if pose_runtime_ready else "unavailable",
        "mediapipe_error": pose_runtime_error,
        "model_ready": pose_runtime_ready,
        "gemini_status": (
            "CONFIGURED_NOT_TESTED" if gemini_configured
            else "DISABLED" if not settings.gemini_enabled
            else "UNCONFIGURED"
        ),
        "ai_provider_status": (
            "PROVIDERS_CONFIGURED" if configured_providers
            else "NO_FREE_PROVIDER_CONFIGURED"
        ),
        "gemini_configured": gemini_configured,
        "gemini_model": settings.gemini_model,
        "ai_provider_order": settings.ai_provider_order,
        "free_vision_providers_configured": configured_providers,
        "groq_free_tier_only": settings.groq_free_tier_only,
        "cloudflare_free_tier_only": settings.cloudflare_free_tier_only,
        "gemini_free_tier_only": settings.gemini_free_tier_only,
        "alert_webhook_configured": bool(settings.alert_webhook_url),
        "twilio_configured": all((
            settings.twilio_account_sid,
            settings.twilio_auth_token,
            settings.twilio_from_number,
            settings.twilio_to_number,
        )),
    }


class MonitorSession:
    """Manages a single WebSocket monitoring session with single-flight VLM locking."""

    def __init__(self, websocket: WebSocket) -> None:
        if websocket.application_state is not WebSocketState.CONNECTED:
            raise RuntimeError("A monitoring session requires an accepted WebSocket")
        self.ws = websocket
        self.settings = get_settings()
        try:
            self.pose_gate = PoseGate(model_path=pose_model_path)
        except Exception as exc:
            logger.error("Session MediaPipe initialization failed (%s)", type(exc).__name__)
            self.pose_gate = PoseGate()
        self.vlm_analyzer = MultiProviderVLMAnalyzer(self.settings)

        self.session_start_mono = time.monotonic()
        self.total_cost_usd: float = 0.0
        self.cost_uncertain: bool = False

        self.vlm_in_flight: bool = False
        self.last_vlm_t_mono: Optional[float] = None
        self.last_pose_trigger_mono: Optional[float] = None
        self.queued_trigger: Optional[str] = None
        self.last_footer_text: str = "INITIALIZING / 0 MS"
        self.last_evidence_needs_review: bool = False
        self.frames_received: int = 0
        self.last_pose_metrics = None
        self.last_client_diagnostics: dict = {}
        self.gemini_last_success_at: Optional[str] = None
        self.gemini_last_error: Optional[str] = None
        self.gemini_last_duration_ms: Optional[int] = None
        self.gemini_input_tokens: Optional[int] = None
        self.gemini_output_tokens: Optional[int] = None
        self._gemini_retry_after_mono: float = 0.0
        self.gemini_status = (
            "IDLE" if self.vlm_analyzer.available_providers
            else "DISABLED" if not self.settings.gemini_enabled
            else "UNCONFIGURED" if not is_real_gemini_key(self.settings.gemini_api_key)
            else "NO_FREE_PROVIDER_CONFIGURED"
        )

        self._ws_lock = asyncio.Lock()
        self._vlm_task: Optional[asyncio.Task] = None
        self._capture_task: Optional[asyncio.Task] = None
        self._closed = False

        self.escalation = EscalationManager(
            settings=self.settings,
            emit_callback=self._emit_escalation,
            request_vlm_callback=self._trigger_vlm_from_escalation,
            snapshot_provider=self.pose_gate.get_latest_jpeg,
        )

    async def send_json(self, payload: dict) -> None:
        if self._closed:
            return
        async with self._ws_lock:
            if self._closed:
                return
            if self.ws.application_state is not WebSocketState.CONNECTED:
                if self.ws.application_state is WebSocketState.CONNECTING:
                    raise RuntimeError("Cannot send before the WebSocket is accepted")
                self._closed = True
                return
            if self.ws.client_state is not WebSocketState.CONNECTED:
                self._closed = True
                return
            try:
                await self.ws.send_json(payload)
            except (WebSocketDisconnect, OSError):
                self._closed = True
            except RuntimeError:
                if self.ws.application_state is WebSocketState.DISCONNECTED:
                    self._closed = True
                    return
                raise

    def _format_footer(self, base_footer: Optional[str] = None) -> str:
        text = base_footer or self.last_footer_text
        if self.last_evidence_needs_review and "EVIDENCE NEEDS REVIEW" not in text:
            text = f"{text} · EVIDENCE NEEDS REVIEW"
        if self.escalation.countdown_sec is not None:
            text = f"{text} · ESCALATING IN {self.escalation.countdown_sec}S"
        return text

    async def _emit_escalation(self, event: EscalationEvent) -> None:
        await self.send_json(event.to_ws_dict())
        await self._send_telemetry_tick()

    async def _send_telemetry_tick(self) -> None:
        elapsed_sec = int(time.monotonic() - self.session_start_mono)
        metrics = self.last_pose_metrics
        await self.send_json(
            {
                "type": "telemetry_tick",
                "elapsed_sec": elapsed_sec,
                "frames": self.pose_gate.total_frames,
                "cost_usd": round(self.total_cost_usd, 6),
                "cost_uncertain": self.cost_uncertain,
                "footer_text": self._format_footer(),
                "diagnostics": {
                    "vision": {
                        "frames_received": self.frames_received,
                        "frames_decoded": self.pose_gate.total_frames,
                        "model_initialized": self.pose_gate.initialized,
                        "poses_detected": metrics.pose_count if metrics else 0,
                        "person_present": metrics.person_present if metrics else False,
                        "visible_core_landmarks": metrics.visible_core_count if metrics else 0,
                        "frame_width": metrics.frame_width if metrics else 0,
                        "frame_height": metrics.frame_height if metrics else 0,
                        "stage1_ms": self.last_footer_text.rsplit("/", 1)[-1].strip(),
                    },
                    "gemini": {
                        "status": self.gemini_status,
                        "model": self.vlm_analyzer.last_model if self.vlm_analyzer.last_model != "NONE" else "AUTO",
                "provider": self.vlm_analyzer.last_provider,
                        "available_providers": self.vlm_analyzer.available_providers,
                        "last_success_at": self.gemini_last_success_at,
                        "duration_ms": self.gemini_last_duration_ms,
                        "input_tokens": self.gemini_input_tokens,
                        "output_tokens": self.gemini_output_tokens,
                        "error": self.gemini_last_error,
                    },
                    "voice": {
                        key: value
                        for key, value in self.last_client_diagnostics.items()
                        if key in {
                            "browser", "speech_recognition_supported",
                            "speech_synthesis_supported", "microphone_permission",
                            "tts_status", "stt_status", "stt_start_delay_ms",
                        }
                    },
                    "camera": {
                        key: value
                        for key, value in self.last_client_diagnostics.items()
                        if key in {
                            "camera_width", "camera_height", "outgoing_width",
                            "outgoing_height", "content_width", "content_height",
                            "preview_framing", "preview_mirrored", "selected_camera_label",
                        }
                    },
                },
            }
        )

    async def _trigger_vlm_from_escalation(self, trigger_label: str) -> None:
        await self._maybe_start_vlm(trigger_label, bypass_cooldown=True)

    async def _maybe_start_vlm(self, trigger_label: str, bypass_cooldown: bool = False) -> None:
        if self._closed:
            return

        if not self.vlm_analyzer.available_providers:
            self.gemini_status = (
                "DISABLED" if not self.settings.gemini_enabled
                else "UNCONFIGURED" if not is_real_gemini_key(self.settings.gemini_api_key)
                else "NO_FREE_PROVIDER_CONFIGURED"
            )
            return

        if not self.pose_gate.buffer:
            return

        if len(self.pose_gate.buffer) < 8:
            return

        now_mono = time.monotonic()
        if now_mono < self._gemini_retry_after_mono:
            return

        if self.vlm_in_flight:
            cur_prio = TRIGGER_PRIORITY.get(self.queued_trigger or "", -1)
            new_prio = TRIGGER_PRIORITY.get(trigger_label, 1)
            if new_prio >= cur_prio:
                self.queued_trigger = trigger_label
            return

        # Keep image-analysis traffic conservative for free-tier token and daily quotas.
        # Safety-triggered requests use the same budget; local MediaPipe remains active.
        if self.last_vlm_t_mono is not None:
            if (now_mono - self.last_vlm_t_mono) < 60.0:
                return

        self.vlm_in_flight = True
        self.last_vlm_t_mono = now_mono
        self.gemini_status = "IN_FLIGHT"
        self.gemini_last_error = None
        await self.send_json(
            {
                "type": "vlm_status",
                "in_flight": True,
                "model": self.vlm_analyzer.last_model if self.vlm_analyzer.last_model != "NONE" else "AUTO",
                "provider": self.vlm_analyzer.last_provider,
                "available_providers": self.vlm_analyzer.available_providers,
            }
        )
        self._vlm_task = asyncio.create_task(self._run_vlm(trigger_label))

    async def _run_vlm(self, trigger_label: str) -> None:
        started = time.perf_counter()
        try:
            snapshot = self.pose_gate.get_buffer_snapshot()
            logger.info(
                "Vision analysis started: providers=%s trigger=%s buffered_frames=%d",
                self.vlm_analyzer.available_providers,
                trigger_label,
                len(snapshot),
            )
            result = await self.vlm_analyzer.analyze_buffer(snapshot, trigger_label)
            self.total_cost_usd += result.call_cost_usd
            if result.cost_uncertain:
                self.cost_uncertain = True
            self.last_evidence_needs_review = result.evidence_needs_review
            self.gemini_status = "SUCCESS"
            self.gemini_last_success_at = datetime.now(timezone.utc).isoformat()
            self.gemini_last_duration_ms = result.request_duration_ms
            self.gemini_input_tokens = result.input_tokens
            self.gemini_output_tokens = result.output_tokens
            self.gemini_last_error = None
            logger.info(
                "Vision request completed: provider=%s model=%s duration_ms=%d input_tokens=%s output_tokens=%s scores=%s",
                self.vlm_analyzer.last_provider,
                self.vlm_analyzer.last_model,
                result.request_duration_ms,
                result.input_tokens,
                result.output_tokens,
                result.scores_ui,
            )

            await self.send_json(
                {
                    "type": "vlm_result",
                    "narrative": result.narrative,
                    "scores": result.scores_ui,
                    "classification_source": self.vlm_analyzer.last_provider,
                    "provider": self.vlm_analyzer.last_provider,
                    "model": self.vlm_analyzer.last_model,
                    "is_simulated": False,
                    "evidence_needs_review": result.evidence_needs_review,
                    "cost_usd": round(self.total_cost_usd, 6),
                    "cost_uncertain": self.cost_uncertain,
                    "footer_text": self._format_footer(),
                }
            )
            # Cloud vision enriches the narrative; deterministic fall decisions use pose heuristics.
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.gemini_last_duration_ms = int(
                (time.perf_counter() - started) * 1000
            )
            response = getattr(exc, "response", None)
            status_code = (
                getattr(exc, "code", None)
                or getattr(exc, "status_code", None)
                or getattr(response, "status_code", None)
            )
            try:
                status_code = int(status_code) if status_code is not None else None
            except (TypeError, ValueError):
                status_code = None

            if status_code == 429:
                retry_delay = 60.0
                self.gemini_status = "PROVIDERS_RATE_LIMITED"
                self.gemini_last_error = (
                    "ALL_CONFIGURED_FREE_PROVIDERS_RATE_LIMITED; RETRYING AFTER PROVIDER COOLDOWNS"
                )
            else:
                retry_delay = 15.0
                self.gemini_status = "PROVIDERS_FAILED"
                self.gemini_last_error = str(exc)[:180] or (f"API_ERROR_{status_code}" if status_code else type(exc).__name__)

            self._gemini_retry_after_mono = time.monotonic() + retry_delay
            self.queued_trigger = None
            logger.error(
                "Vision provider chain failed: providers=%s duration_ms=%d http_status=%s retry_after_sec=%d error=%s",
                self.vlm_analyzer.available_providers,
                self.gemini_last_duration_ms,
                status_code,
                int(retry_delay),
                self.gemini_last_error,
            )
        finally:
            self.vlm_in_flight = False
            current_task = asyncio.current_task()
            cancelled = current_task is not None and current_task.cancelling() > 0
            if not cancelled and not self._closed:
                await self.send_json(
                    {
                        "type": "vlm_status",
                        "in_flight": False,
                        "model": self.vlm_analyzer.last_model if self.vlm_analyzer.last_model != "NONE" else "AUTO",
                        "provider": self.vlm_analyzer.last_provider,
                        "available_providers": self.vlm_analyzer.available_providers,
                        "status": self.gemini_status,
                        "error": self.gemini_last_error,
                        "last_success_at": self.gemini_last_success_at,
                        "duration_ms": self.gemini_last_duration_ms,
                    }
                )
                if self.queued_trigger:
                    next_trigger = self.queued_trigger
                    self.queued_trigger = None
                    await self._maybe_start_vlm(next_trigger, bypass_cooldown=False)
            if self._vlm_task is current_task:
                self._vlm_task = None

    async def handle_frame_bytes(self, jpeg_bytes: bytes) -> None:
        if self._closed:
            return
        stage1 = await asyncio.to_thread(
            self.pose_gate.process_frame,
            jpeg_bytes,
            self.last_pose_trigger_mono,
            self.escalation.is_review_or_escalation,
        )
        if self._closed:
            return
        self.last_pose_metrics = stage1.metrics
        frame_index = self.pose_gate.total_frames
        if frame_index == 1 or frame_index % 20 == 0:
            logger.info(
                "Frame processed: received=%d decoded=%d jpeg_bytes=%d dimensions=%dx%d dtype=uint8 poses=%d visible_core=%d person_present=%s stage1_ms=%d",
                self.frames_received,
                frame_index,
                len(jpeg_bytes),
                stage1.metrics.frame_width,
                stage1.metrics.frame_height,
                stage1.metrics.pose_count,
                stage1.metrics.visible_core_count,
                stage1.metrics.person_present,
                stage1.stage1_ms,
            )
        self.last_footer_text = f"{stage1.trigger_label} / {stage1.stage1_ms} MS"
        # Record each pose-trigger attempt independently from successful Gemini
        # requests. Otherwise an unconfigured Gemini key causes heartbeat checks
        # to be emitted on every frame.
        if stage1.trigger_label != TRIGGER_NO_CHANGE:
            self.last_pose_trigger_mono = time.monotonic()
        await self._send_telemetry_tick()

        pose_history = [
            (frame.t_mono, frame.metrics)
            for frame in self.pose_gate.get_buffer_snapshot()
        ]
        activity = classify_activity(pose_history)
        await self.send_json(
            {
                "type": "activity_result",
                "person_present": stage1.metrics.person_present,
                "pose_detected": stage1.metrics.pose_count > 0,
                "posture": activity.dominant_activity,
                "dominant_activity": activity.dominant_activity,
                "activity_scores": activity.scores,
                "classifier_status": activity.classifier_status,
                "classification_source": "POSE_HEURISTIC",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "diagnostics": {
                    "pose_quality": activity.pose_quality,
                    "visible_core_count": stage1.metrics.visible_core_count,
                    "lower_body_visible": stage1.metrics.lower_body_visible,
                    "torso_angle_deg": stage1.metrics.torso_angle_deg,
                    "hip_angle_deg": stage1.metrics.hip_angle_deg,
                    "knee_angle_deg": stage1.metrics.knee_angle_deg,
                    "hip_velocity": stage1.metrics.hip_vy,
                    "frame_width": stage1.metrics.frame_width,
                    "frame_height": stage1.metrics.frame_height,
                },
            }
        )
        if activity.classifier_status == "CLASSIFIED":
            await self.escalation.on_vlm_result(
                activity.scores,
                f"POSE HEURISTIC: {activity.dominant_activity}",
            )

        if stage1.should_call_vlm and stage1.trigger_label != TRIGGER_NO_CHANGE:
            await self._maybe_start_vlm(
                stage1.trigger_label,
                bypass_cooldown=stage1.bypass_cooldown,
            )
        elif self.escalation.is_review_or_escalation:
            await self._maybe_start_vlm("ACTIVE REVIEW CHECK", bypass_cooldown=False)

    async def handle_simulate_fall(self) -> None:
        synthetic_scores = {label: 0.0 for _, label in UI_CLASS_LABELS}
        synthetic_scores["POSSIBLE FALL · REVIEW"] = 86.7
        synthetic_scores["LYING / RESTING"] = 9.8
        synthetic_scores["UNCLEAR / OTHER"] = 3.5

        narrative = (
            "SIMULATED FALL EVENT; RAPID LOWERING TO FLOOR BETWEEN -2.8S AND -1.2S. "
            "CURRENT: LYING MOTIONLESS ON BARE FLOOR."
        )
        self.last_footer_text = "MOVEMENT / POSTURE CHANGE / 180 MS"
        self.last_evidence_needs_review = False

        await self.send_json(
            {
                "type": "vlm_result",
                "narrative": narrative,
                "scores": synthetic_scores,
                "classification_source": "SIMULATED",
                "is_simulated": True,
                "evidence_needs_review": False,
                "cost_usd": round(self.total_cost_usd, 6),
                "cost_uncertain": self.cost_uncertain,
                "footer_text": self._format_footer(),
            }
        )
        await self.escalation.on_vlm_result(
            synthetic_scores,
            narrative,
            simulated=True,
        )

    async def handle_reset(self) -> None:
        vlm_task = self._vlm_task
        if vlm_task is not None and not vlm_task.done():
            vlm_task.cancel()
            await asyncio.gather(vlm_task, return_exceptions=True)
        self._vlm_task = None
        self.vlm_in_flight = False
        self.queued_trigger = None

        capture_task = self._capture_task
        self._capture_task = None
        if capture_task is not None and not capture_task.done():
            capture_task.cancel()
            await asyncio.gather(capture_task, return_exceptions=True)

        self.last_vlm_t_mono = None
        self.last_pose_trigger_mono = None
        self.session_start_mono = time.monotonic()
        self.total_cost_usd = 0.0
        self.cost_uncertain = False
        self.last_footer_text = "SYSTEM RESET / 0 MS"
        self.last_evidence_needs_review = False
        self.gemini_status = (
            "IDLE" if self.vlm_analyzer.available_providers
            else "DISABLED" if not self.settings.gemini_enabled
            else "UNCONFIGURED" if not is_real_gemini_key(self.settings.gemini_api_key)
            else "NO_FREE_PROVIDER_CONFIGURED"
        )
        self.gemini_last_error = None
        self.gemini_last_duration_ms = None
        self.gemini_input_tokens = None
        self.gemini_output_tokens = None
        self._gemini_retry_after_mono = 0.0
        self.last_pose_metrics = None
        self.frames_received = 0
        self.last_client_diagnostics = {}
        self.pose_gate.reset()
        await self.escalation.reset()

        if not self._closed:
            await self.start_backend_video_if_configured()

    def handle_client_diagnostics(self, diagnostics: dict) -> None:
        self.last_client_diagnostics = {
            key: diagnostics.get(key)
            for key in (
                "browser",
                "speech_recognition_supported",
                "speech_synthesis_supported",
                "microphone_permission",
                "tts_status",
                "stt_status",
                "tts_finished_at_ms",
                "stt_started_at_ms",
                "stt_start_delay_ms",
                "last_transcript",
                "last_recognition_error",
                "camera_width", "camera_height", "outgoing_width",
                "outgoing_height", "content_width", "content_height",
                "preview_framing", "preview_mirrored", "selected_camera_label",
            )
        }
        logger.info(
            "Browser diagnostics: browser=%s recognition=%s synthesis=%s microphone=%s "
            "tts=%s stt=%s tts_to_stt_ms=%s transcript_received=%s",
            self.last_client_diagnostics["browser"],
            self.last_client_diagnostics["speech_recognition_supported"],
            self.last_client_diagnostics["speech_synthesis_supported"],
            self.last_client_diagnostics["microphone_permission"],
            self.last_client_diagnostics["tts_status"],
            self.last_client_diagnostics["stt_status"],
            self.last_client_diagnostics["stt_start_delay_ms"],
            bool(self.last_client_diagnostics["last_transcript"]),
        )

    async def start_backend_video_if_configured(self) -> None:
        src = self.settings.video_source.strip()
        if src.lower() == "browser":
            return

        source_arg: object = int(src) if src.isdigit() else src

        async def _capture_loop() -> None:
            cap = cv2.VideoCapture(source_arg)
            if not cap.isOpened():
                logger.error("Failed to open VIDEO_SOURCE=%s", src)
                return
            try:
                while not self._closed:
                    ok, frame = await asyncio.to_thread(cap.read)
                    if not ok:
                        await asyncio.sleep(0.25)
                        continue
                    resized = letterbox_bgr_frame(frame, 640, 360)
                    ok_enc, buf = cv2.imencode(
                        ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75]
                    )
                    if ok_enc:
                        await self.handle_frame_bytes(buf.tobytes())
                    await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                pass
            finally:
                cap.release()

        self._capture_task = asyncio.create_task(_capture_loop())

    async def close(self) -> None:
        self._closed = True
        tasks = [self._capture_task, self._vlm_task]
        for task in tasks:
            if task and not task.done():
                task.cancel()
        if any(task is not None for task in tasks):
            await asyncio.gather(
                *(task for task in tasks if task is not None),
                return_exceptions=True,
            )
        await self.escalation.close()
        await self.vlm_analyzer.close()
        self.pose_gate.close()


def websocket_origin_allowed(origin: Optional[str], scheme: str, netloc: str) -> bool:
    if not origin:
        return True
    try:
        parsed = urlsplit(origin)
        return (
            parsed.scheme.lower() == scheme.lower()
            and parsed.netloc.lower() == netloc.lower()
            and parsed.path in ("", "/")
            and not parsed.username
            and not parsed.password
        )
    except ValueError:
        return False


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    session: Optional[MonitorSession] = None
    try:
        expected_scheme = "https" if websocket.url.scheme == "wss" else "http"
        if not websocket_origin_allowed(
            websocket.headers.get("origin"),
            expected_scheme,
            websocket.url.netloc,
        ):
            await websocket.close(code=1008, reason="WebSocket origin not allowed.")
            return
        await websocket.accept()
        session = MonitorSession(websocket)
        await session.start_backend_video_if_configured()
        while not session._closed:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                await session.send_json({
                    "type": "diagnostic_error",
                    "area": "protocol",
                    "error": "WebSocket message must be a JSON object.",
                })
                continue
            msg_type = data.get("type")

            if msg_type == "frame":
                session.frames_received += 1
                try:
                    jpeg_bytes = decode_jpeg_base64(data.get("jpeg_b64"))
                except ValueError as exc:
                    logger.warning(
                        "Rejected camera frame: received=%d reason=%s",
                        session.frames_received,
                        str(exc),
                    )
                    await session.send_json(
                        {
                            "type": "diagnostic_error",
                            "area": "vision",
                            "error": str(exc)[:200],
                        }
                    )
                    continue

                if session.frames_received == 1 or session.frames_received % 20 == 0:
                    logger.info(
                        "Frame received: count=%d received_at=%s encoded_chars=%d jpeg_bytes=%d client_ts=%s",
                        session.frames_received,
                        datetime.now(timezone.utc).isoformat(),
                        (len(jpeg_bytes) * 4 + 2) // 3,
                        len(jpeg_bytes),
                        data.get("client_ts"),
                    )
                try:
                    await session.handle_frame_bytes(jpeg_bytes)
                except Exception as exc:
                    logger.exception(
                        "Frame processing failed: received=%d jpeg_bytes=%d error=%s",
                        session.frames_received,
                        len(jpeg_bytes),
                        exc,
                    )
                    await session.send_json(
                        {
                            "type": "diagnostic_error",
                            "area": "vision",
                            "error": str(exc)[:300],
                        }
                    )

            elif msg_type == "client_diagnostics":
                session.handle_client_diagnostics(data)

            elif msg_type == "voice_result":
                transcript = data.get("transcript", "")
                if not isinstance(transcript, str):
                    transcript = ""
                is_final = bool(data.get("is_final", True))
                voice_result = await session.escalation.on_voice_result(
                    transcript,
                    is_final=is_final,
                )
                await session.send_json(
                    {
                        "type": "action_ack",
                        "action": "voice_result",
                        "request_id": data.get("request_id"),
                        "ok": True,
                        "result": voice_result,
                        "state": session.escalation.state,
                        "simulated": session.escalation.simulation_mode,
                    }
                )

            elif msg_type == "voice_timeout":
                await session.escalation.on_voice_timeout()
                await session.send_json(
                    {
                        "type": "action_ack",
                        "action": "voice_timeout",
                        "request_id": data.get("request_id"),
                        "ok": True,
                        "state": session.escalation.state,
                        "simulated": session.escalation.simulation_mode,
                    }
                )

            elif msg_type == "simulate_fall":
                await session.handle_simulate_fall()
                await session.send_json(
                    {
                        "type": "action_ack",
                        "action": "simulate_fall",
                        "request_id": data.get("request_id"),
                        "ok": True,
                        "state": session.escalation.state,
                        "simulated": True,
                    }
                )

            elif msg_type == "reset":
                await session.handle_reset()
                await session.send_json(
                    {
                        "type": "action_ack",
                        "action": "reset",
                        "request_id": data.get("request_id"),
                        "ok": True,
                        "state": session.escalation.state,
                        "simulated": False,
                    }
                )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except RuntimeError as exc:
        if (
            websocket.application_state is WebSocketState.DISCONNECTED
            and str(exc).startswith("WebSocket is not connected.")
        ):
            logger.info("WebSocket closed while the server was receiving")
        else:
            logger.exception(
                "WebSocket runtime error: application_state=%s client_state=%s",
                websocket.application_state,
                websocket.client_state,
            )
    except Exception:
        logger.exception(
            "WebSocket session failed: application_state=%s client_state=%s",
            websocket.application_state,
            websocket.client_state,
        )
    finally:
        if session is not None:
            await session.close()
