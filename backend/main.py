from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
from starlette.websockets import WebSocketState

from backend.activity import (
    STATUS_INFERENCE_FAILED,
    ActivityBuffer,
    ActivityResult,
    TimedSample,
    classify_window,
)
from backend.config import get_settings
from backend.escalation import EscalationEvent, EscalationManager
from backend.landmarks import PoseFeatures, extract_features
from backend.pose_gate import ensure_pose_model, preflight_pose_model
from backend.multi_provider import ProviderRouter, ProviderRouterError
from backend.schemas import (
    ClientDiagnosticsMessage,
    ManualResponseMessage,
    PoseFrameMessage,
    PrivacyModeMessage,
    SessionResumeMessage,
    SessionStartMessage,
    VoiceResultMessage,
)
from backend.session_state import validate_snapshot
from backend.simulation import build_fall_sequence
from backend.vlm_analyzer import GeminiAnalysisError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"

pose_model_path: Optional[Path] = None
pose_model_preflight_ok: bool = False
pose_model_error: Optional[str] = None

VLM_TRIGGER_PRIORITY = {
    "FALL REVIEW CONFIRMATION": 3,
    "POSSIBLE FALL": 2,
    "ACTIVITY CHANGE": 1,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pose_model_path, pose_model_preflight_ok, pose_model_error
    settings = get_settings()
    pose_model_preflight_ok = False
    pose_model_error = None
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
        await asyncio.to_thread(preflight_pose_model, pose_model_path)
        pose_model_preflight_ok = True
        logger.info("MediaPipe PoseLandmarker model preflight succeeded")
    except Exception as exc:  # noqa: BLE001 - reported through /health
        pose_model_error = type(exc).__name__
        logger.error("MediaPipe PoseLandmarker preflight failed (%s)", pose_model_error)
        pose_model_path = None
    yield


app = FastAPI(title="WatchLine — Fall Detection & Activity Monitor", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")


class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith(("/static/", "/models/")):
            response.headers["Cache-Control"] = "no-cache"
        return response


app.add_middleware(NoCacheStaticMiddleware)


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


def _gemini_status(settings) -> str:
    if not settings.gemini_enabled:
        return "DISABLED"
    if not settings.gemini_key_configured:
        return "UNCONFIGURED"
    return "CONFIGURED_NOT_YET_VERIFIED"


def _alert_delivery_configured(settings) -> bool:
    return bool(
        settings.alert_webhook_url
        or (
            settings.twilio_account_sid
            and settings.twilio_auth_token
            and settings.twilio_from_number
            and settings.twilio_to_number
        )
    )


@app.get("/health")
async def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok" if pose_model_preflight_ok else "degraded",
        "model_ready": pose_model_preflight_ok,
        "model_file_ready": pose_model_path is not None,
        "model_error": pose_model_error,
        "gemini_configured": settings.gemini_ready,
        "gemini_status": _gemini_status(settings),
        "gemini_model": settings.gemini_model,
        "privacy_mode": settings.privacy_mode,
        "privacy_modes": ["LOCAL_ONLY", "CLOUD_ASSISTED"],
        "alert_delivery_configured": _alert_delivery_configured(settings),
        "vision_runtime": "browser_blazepose",
        "raw_frames_accepted": False,
        "cloud_payload": "landmarks_only",
        "providers": {
            "order": settings.ai_provider_order,
            "groq_configured": bool(
                settings.groq_free_tier_only and settings.groq_api_key.strip()
            ),
            "cloudflare_configured": bool(
                settings.cloudflare_free_tier_only
                and settings.cloudflare_account_id.strip()
                and settings.cloudflare_api_token.strip()
            ),
            "gemini_configured": settings.gemini_ready,
        },
    }


class MonitorSession:
    """One WebSocket monitoring session with isolated state."""

    def __init__(self, websocket: WebSocket, session_id: Optional[str] = None) -> None:
        if websocket.application_state is not WebSocketState.CONNECTED:
            raise RuntimeError("A monitoring session requires an accepted WebSocket")
        self.ws = websocket
        self.settings = get_settings()
        self.buffer = ActivityBuffer()
        self.router = ProviderRouter(self.settings)
        self.session_id: str = session_id or ""
        self.seq: int = 0
        self.last_client_seq: int = 0
        self._processed_actions: Dict[str, Dict[str, Any]] = {}
        self._action_order: list[str] = []

        self.privacy_mode: str = self.settings.privacy_mode
        self.active: bool = False
        self.session_start_mono = time.monotonic()
        self.total_cost_usd: float = 0.0
        self.cost_uncertain: bool = False
        self.samples_received: int = 0
        self.last_result: Optional[ActivityResult] = None
        self.last_features: Optional[PoseFeatures] = None
        self.last_inference_ms: Optional[float] = None
        self.last_classify_ms: Optional[float] = None
        self.last_client_diagnostics: Dict[str, Any] = {}
        self.last_footer_text = "AWAITING POSE DATA / 0 MS"

        self.vlm_in_flight: bool = False
        self.queued_trigger: Optional[str] = None
        self.last_vlm_t_mono: Optional[float] = None
        self._gemini_retry_after_mono: float = 0.0
        self.gemini_status: str = (
            "LOCAL_ONLY"
            if self.privacy_mode == "LOCAL_ONLY"
            else _gemini_status(self.settings)
        )
        self.gemini_last_error: Optional[str] = None
        self.gemini_error_code: Optional[str] = None
        self.gemini_last_success_at: Optional[str] = None
        self.gemini_last_duration_ms: Optional[int] = None
        self.gemini_input_tokens: Optional[int] = None
        self.gemini_output_tokens: Optional[int] = None
        self.gemini_thinking_tokens: Optional[int] = None

        self._ws_lock = asyncio.Lock()
        self._vlm_task: Optional[asyncio.Task] = None
        self._closed = False

        self.escalation = EscalationManager(
            settings=self.settings,
            emit_callback=self._emit_escalation,
            request_vlm_callback=self._trigger_vlm_from_escalation,
        )

    # ------------------------------------------------------------------ send
    async def send_json(self, payload: dict) -> None:
        if self._closed:
            return
        async with self._ws_lock:
            if self._closed:
                return
            if self.ws.application_state is WebSocketState.CONNECTING:
                raise RuntimeError("Cannot send before the WebSocket is accepted")
            if (
                self.ws.application_state is WebSocketState.DISCONNECTED
                or self.ws.client_state is WebSocketState.DISCONNECTED
            ):
                self._closed = True
                return
            self.seq += 1
            payload = {**payload, "seq": self.seq}
            try:
                await self.ws.send_json(payload)
            except (WebSocketDisconnect, OSError):
                self._closed = True
            except RuntimeError:
                if self.ws.application_state is WebSocketState.DISCONNECTED:
                    self._closed = True
                    return
                raise

    async def _emit_escalation(self, event: EscalationEvent) -> None:
        payload = event.to_ws_dict()
        payload["snapshot"] = self.snapshot()
        await self.send_json(payload)
        if event.speak_text:
            await self.send_json(
                {
                    "type": "voice_prompt",
                    "text": event.speak_text,
                    "listen_sec": event.listen_sec,
                    "state": event.state,
                }
            )
        await self._send_telemetry_tick()

    def snapshot(self) -> Dict[str, Any]:
        """Bounded state the browser holds so a reconnect can resume."""
        state = self.escalation.export_state()
        return {
            "session_id": self.session_id,
            "last_seq": self.seq,
            "privacy_mode": self.privacy_mode,
            "samples_received": self.samples_received,
            "elapsed_sec": int(time.monotonic() - self.session_start_mono),
            "saved_at": time.time(),
            **state,
        }

    async def _send_session_status(self) -> None:
        await self.send_json(
            {
                "type": "session_status",
                "session_id": self.session_id,
                "active": self.active,
                "privacy_mode": self.privacy_mode,
                "gemini_status": self.gemini_status,
                "gemini_model": self.settings.gemini_model,
                "providers": self.router.status(),
                "model_ready": pose_model_preflight_ok,
                "alert_delivery_configured": _alert_delivery_configured(self.settings),
                "simulation_mode": self.escalation.simulation_mode,
                "escalation_state": self.escalation.state,
                "snapshot": self.snapshot(),
            }
        )

    async def _send_telemetry_tick(self) -> None:
        elapsed_sec = int(time.monotonic() - self.session_start_mono)
        result = self.last_result
        features = self.last_features
        await self.send_json(
            {
                "type": "telemetry_tick",
                "elapsed_sec": elapsed_sec,
                "frames": self.samples_received,
                "cost_usd": round(self.total_cost_usd, 6),
                "cost_uncertain": self.cost_uncertain,
                "footer_text": self.last_footer_text,
                "diagnostics": {
                    "vision": {
                        "pose_model_ready": pose_model_preflight_ok,
                        "samples_received": self.samples_received,
                        "samples_in_window": len(self.buffer),
                        "person_present": result.person_present if result else False,
                        "pose_detected": result.pose_detected if result else False,
                        "posture": result.posture if result else "UNKNOWN",
                        "classifier_status": (
                            result.classifier_status if result else "WAITING"
                        ),
                        "visible_core_landmarks": (
                            features.visible_core_count if features else 0
                        ),
                        "pose_quality": features.pose_quality if features else 0.0,
                        "inference_ms": self.last_inference_ms,
                        "classify_ms": self.last_classify_ms,
                        "camera_width": self.last_client_diagnostics.get("camera_width"),
                        "camera_height": self.last_client_diagnostics.get("camera_height"),
                        "pose_delegate": self.last_client_diagnostics.get("pose_delegate"),
                        "inference_fps": self.last_client_diagnostics.get("inference_fps"),
                    },
                    "gemini": {
                        "status": self.gemini_status,
                        "model": self.settings.gemini_model,
                        "error": self.gemini_last_error,
                        "error_code": self.gemini_error_code,
                        "last_success_at": self.gemini_last_success_at,
                        "duration_ms": self.gemini_last_duration_ms,
                        "input_tokens": self.gemini_input_tokens,
                        "output_tokens": self.gemini_output_tokens,
                        "thinking_tokens": self.gemini_thinking_tokens,
                    },
                    "voice": self.last_client_diagnostics,
                    "connection": {
                        "active": self.active,
                        "privacy_mode": self.privacy_mode,
                        "escalation_state": self.escalation.state,
                    },
                },
            }
        )

    # ------------------------------------------------------------------ vlm
    async def _trigger_vlm_from_escalation(self, trigger_label: str) -> None:
        await self._maybe_start_vlm(trigger_label, bypass_cooldown=True)

    async def _maybe_start_vlm(
        self, trigger_label: str, bypass_cooldown: bool = False
    ) -> None:
        if self._closed:
            return
        if self.privacy_mode == "LOCAL_ONLY":
            self.gemini_status = "LOCAL_ONLY"
            return
        if not self.settings.gemini_enabled:
            self.gemini_status = "DISABLED"
            return
        if not self.settings.gemini_key_configured:
            self.gemini_status = "UNCONFIGURED"
            return
        if len(self.buffer) < 4:
            return

        now_mono = time.monotonic()
        if now_mono < self._gemini_retry_after_mono:
            return

        if self.vlm_in_flight:
            current_priority = VLM_TRIGGER_PRIORITY.get(self.queued_trigger or "", -1)
            new_priority = VLM_TRIGGER_PRIORITY.get(trigger_label, 1)
            if new_priority >= current_priority:
                self.queued_trigger = trigger_label
            return

        if not bypass_cooldown and self.last_vlm_t_mono is not None:
            if (now_mono - self.last_vlm_t_mono) < 5.0:
                return

        self.vlm_in_flight = True
        self.last_vlm_t_mono = now_mono
        self.gemini_status = "IN_FLIGHT"
        self.gemini_last_error = None
        self.gemini_error_code = None
        await self.send_json(
            {
                "type": "vlm_status",
                "in_flight": True,
                "model": self.settings.gemini_model,
                "status": self.gemini_status,
            }
        )
        self._vlm_task = asyncio.create_task(self._run_vlm(trigger_label))

    async def _run_vlm(self, trigger_label: str) -> None:
        try:
            samples = self.buffer.samples()
            analysis = await self.router.analyze_landmarks(samples, trigger_label)
            result = analysis.output
            self.total_cost_usd += result.call_cost_usd
            if result.cost_uncertain:
                self.cost_uncertain = True
            self.gemini_status = "SUCCESS"
            self.gemini_last_success_at = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            )
            self.gemini_last_duration_ms = result.request_duration_ms
            self.gemini_input_tokens = result.input_tokens
            self.gemini_output_tokens = result.output_tokens
            self.gemini_thinking_tokens = result.thinking_tokens
            self.gemini_last_error = None
            self.gemini_error_code = None

            await self.send_json(
                {
                    "type": "vlm_result",
                    "narrative": result.narrative,
                    "scores": result.scores_ui,
                    "classification_source": "CLOUD_LANDMARKS",
                    "provider": analysis.provider,
                    "provider_model": analysis.model,
                    "is_simulated": False,
                    "evidence_needs_review": result.evidence_needs_review,
                    "cost_usd": round(self.total_cost_usd, 6),
                    "cost_uncertain": self.cost_uncertain,
                    "footer_text": self.last_footer_text,
                }
            )
            await self.escalation.on_vlm_result(result.scores_ui, result.narrative)
        except asyncio.CancelledError:
            raise
        except (GeminiAnalysisError, ProviderRouterError) as exc:
            self.gemini_status = "ERROR"
            self.gemini_error_code = exc.code
            self.gemini_last_error = str(exc)
            self._gemini_retry_after_mono = time.monotonic() + 10.0
            logger.error("Cloud landmark analysis failed: code=%s", exc.code)
        except Exception as exc:  # noqa: BLE001
            self.gemini_status = "ERROR"
            self.gemini_error_code = "REQUEST_FAILED"
            self.gemini_last_error = f"{type(exc).__name__}: analysis failed"
            self._gemini_retry_after_mono = time.monotonic() + 10.0
            logger.error("Gemini analysis failed (%s)", type(exc).__name__)
        finally:
            self.vlm_in_flight = False
            await self.send_json(
                {
                    "type": "vlm_status",
                    "in_flight": False,
                    "model": self.settings.gemini_model,
                    "status": self.gemini_status,
                    "error": self.gemini_last_error,
                    "error_code": self.gemini_error_code,
                    "last_success_at": self.gemini_last_success_at,
                    "duration_ms": self.gemini_last_duration_ms,
                }
            )
            if self.queued_trigger and not self._closed:
                next_trigger = self.queued_trigger
                self.queued_trigger = None
                await self._maybe_start_vlm(next_trigger, bypass_cooldown=False)

    # --------------------------------------------------------------- vision
    def _narrative_for(self, result: ActivityResult) -> str:
        fall = result.activity_scores.get("POSSIBLE FALL · REVIEW", 0.0)
        parts = [
            f"{result.dominant_activity}",
            f"POSTURE {result.posture}",
            f"FALL {fall:.1f}%",
        ]
        diagnostics = result.diagnostics
        if diagnostics.get("descent_duration_sec") is not None:
            parts.append(f"DESCENT {diagnostics['descent_duration_sec']}S")
        if diagnostics.get("recovered"):
            parts.append("RECOVERED TO UPRIGHT")
        if result.classifier_status == "WARMING_UP":
            parts.append("WARMING UP")
        return " · ".join(parts)

    async def handle_pose_frame(self, message: PoseFrameMessage) -> None:
        if not self.active:
            self.active = True
            self.session_start_mono = time.monotonic()
            await self._send_session_status()

        started = time.perf_counter()
        features = extract_features(message.landmarks, message.world_landmarks)
        self.samples_received += 1
        self.last_features = features
        self.last_inference_ms = message.inference_ms
        self.buffer.add(time.monotonic(), features)
        result = self.buffer.classify()
        self.last_result = result
        self.last_classify_ms = max(1, int((time.perf_counter() - started) * 1000))
        self.last_footer_text = f"{result.dominant_activity} / {self.last_classify_ms} MS"

        await self.send_json(result.to_ws_dict())
        await self._send_telemetry_tick()
        await self.escalation.on_activity_result(
            result.activity_scores, self._narrative_for(result)
        )

        if result.fall_score >= 45.0:
            await self._maybe_start_vlm("POSSIBLE FALL", bypass_cooldown=False)

    async def handle_inference_error(self, message: str) -> None:
        self.last_result = ActivityResult(
            person_present=False,
            pose_detected=False,
            posture="UNKNOWN",
            dominant_activity="NO PERSON VISIBLE",
            activity_scores={
                "SITTING": 0.0,
                "STANDING": 0.0,
                "WALKING": 0.0,
                "USING AN OBJECT": 0.0,
                "LYING / RESTING": 0.0,
                "POSSIBLE FALL · REVIEW": 0.0,
                "UNCLEAR / OTHER": 0.0,
                "NO PERSON VISIBLE": 100.0,
            },
            classifier_status=STATUS_INFERENCE_FAILED,
            diagnostics={"reason": message[:200]},
        )
        await self.send_json(
            {
                "type": "diagnostic_error",
                "area": "vision",
                "error": message[:300],
            }
        )
        await self.send_json(self.last_result.to_ws_dict())

    async def handle_simulate_fall(self) -> None:
        start_t = time.monotonic()
        sequence = build_fall_sequence(start_t, descent_duration=0.5)
        samples = [
            TimedSample(t=t, features=extract_features(landmarks))
            for t, landmarks in sequence
        ]
        result = classify_window(samples)

        self.escalation.simulation_mode = True
        self.last_result = result
        self.last_footer_text = f"SIMULATED FALL / {result.fall_score:.1f}%"
        await self.send_json(result.to_ws_dict(is_simulated=True))
        await self._send_session_status()
        await self.escalation.on_activity_result(
            result.activity_scores,
            "SIMULATED FALL EVENT · " + self._narrative_for(result),
        )

    async def handle_reset(self) -> None:
        task = self._vlm_task
        self._vlm_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.vlm_in_flight = False
        self.queued_trigger = None
        self.last_vlm_t_mono = None
        self.session_start_mono = time.monotonic()
        self.total_cost_usd = 0.0
        self.cost_uncertain = False
        self.samples_received = 0
        self.last_result = None
        self.last_features = None
        self.last_inference_ms = None
        self.last_classify_ms = None
        self.last_footer_text = "SYSTEM RESET / 0 MS"
        self.gemini_status = (
            "LOCAL_ONLY"
            if self.privacy_mode == "LOCAL_ONLY"
            else _gemini_status(self.settings)
        )
        self.gemini_last_error = None
        self.gemini_error_code = None
        self.gemini_last_duration_ms = None
        self.gemini_input_tokens = None
        self.gemini_output_tokens = None
        self.gemini_thinking_tokens = None
        self._gemini_retry_after_mono = 0.0
        self.buffer.reset()
        await self.escalation.reset()
        await self._send_session_status()
        await self._send_telemetry_tick()

    async def handle_stop(self) -> None:
        self.active = False
        task = self._vlm_task
        self._vlm_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.vlm_in_flight = False
        self.queued_trigger = None
        self.buffer.reset()
        self.last_result = None
        self.last_features = None
        self.last_footer_text = "MONITORING STOPPED / 0 MS"
        await self.escalation.reset()
        await self._send_session_status()
        await self._send_telemetry_tick()

    async def _ack(self, action_id: Optional[str], status: str, action: str, detail: Optional[str] = None) -> None:
        payload: Dict[str, Any] = {
            "type": "action_ack",
            "action_id": action_id,
            "action": action,
            "status": status,
        }
        if detail:
            payload["detail"] = detail
        if action_id:
            self._processed_actions[action_id] = payload
            self._action_order.append(action_id)
            while len(self._action_order) > 100:
                self._processed_actions.pop(self._action_order.pop(0), None)
        await self.send_json(payload)

    async def run_action(self, action_id: Optional[str], action: str, handler) -> None:
        """Run an action once and acknowledge it. Duplicate ids are idempotent."""
        if action_id and action_id in self._processed_actions:
            await self.send_json(self._processed_actions[action_id])
            return
        try:
            await handler()
        except Exception as exc:  # noqa: BLE001 - reported to the client
            logger.exception("Action failed: %s", action)
            await self._ack(action_id, "FAILED", action, type(exc).__name__)
            return
        await self._ack(action_id, "SUCCESS", action)

    async def handle_resume(self, message: SessionResumeMessage) -> bool:
        """Restore a validated browser-held snapshot after a reconnect."""
        self.session_id = message.session_id
        if message.snapshot is None:
            await self.send_json(
                {"type": "session_expired", "reason": "NO_SNAPSHOT", "session_id": self.session_id}
            )
            return False
        try:
            snapshot = validate_snapshot(
                message.snapshot, self.settings.session_snapshot_max_age_sec
            )
        except Exception:  # noqa: BLE001 - untrusted input
            await self.send_json(
                {"type": "session_expired", "reason": "INVALID_SNAPSHOT", "session_id": self.session_id}
            )
            return False
        if snapshot.session_id != self.session_id:
            await self.send_json(
                {"type": "session_expired", "reason": "SESSION_MISMATCH", "session_id": self.session_id}
            )
            return False

        self.privacy_mode = snapshot.privacy_mode
        self.samples_received = snapshot.samples_received
        self.session_start_mono = time.monotonic() - snapshot.elapsed_sec
        self.active = True
        self.last_client_seq = max(snapshot.last_seq, message.last_seq)
        # Continue the server sequence above the last one the client saw so the
        # client can drop stale or duplicated messages.
        self.seq = self.last_client_seq
        self.gemini_status = (
            "LOCAL_ONLY"
            if self.privacy_mode == "LOCAL_ONLY"
            else _gemini_status(self.settings)
        )
        await self.escalation.restore_state(snapshot.model_dump())
        await self.send_json(
            {
                "type": "session_resumed",
                "resumed": True,
                "session_id": self.session_id,
                "last_seq": self.seq,
                "snapshot": self.snapshot(),
            }
        )
        await self._send_session_status()
        return True

    async def handle_privacy_mode(self, mode: str) -> None:
        self.privacy_mode = mode
        if mode == "LOCAL_ONLY":
            task = self._vlm_task
            self._vlm_task = None
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self.vlm_in_flight = False
            self.queued_trigger = None
            self.gemini_status = "LOCAL_ONLY"
            self.gemini_last_error = None
            self.gemini_error_code = None
        else:
            self.gemini_status = _gemini_status(self.settings)
        await self._send_session_status()

    def handle_client_diagnostics(self, diagnostics: ClientDiagnosticsMessage) -> None:
        self.last_client_diagnostics = {
            key: value
            for key, value in diagnostics.model_dump(exclude={"type"}).items()
            if value is not None
        }

    async def close(self) -> None:
        self._closed = True
        task = self._vlm_task
        self._vlm_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self.escalation.close()
        await self.router.close()


async def _send_protocol_error(session: MonitorSession, message: str) -> None:
    await session.send_json(
        {"type": "diagnostic_error", "area": "protocol", "error": message}
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    session: Optional[MonitorSession] = None
    try:
        await websocket.accept()
        session = MonitorSession(websocket)
        await session._send_session_status()
        await session._send_telemetry_tick()

        while not session._closed:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                await _send_protocol_error(session, "Expected a JSON object")
                continue
            msg_type = data.get("type")

            try:
                if msg_type == "session_start":
                    message = SessionStartMessage.model_validate(data)
                    if message.session_id:
                        session.session_id = message.session_id
                    session.active = True
                    session.session_start_mono = time.monotonic()
                    await session._send_session_status()
                elif msg_type == "session_resume":
                    message = SessionResumeMessage.model_validate(data)
                    await session.handle_resume(message)
                elif msg_type == "session_stop":
                    action_id = data.get("action_id")
                    await session.run_action(
                        action_id, "session_stop", session.handle_stop
                    )
                elif msg_type == "pose_frame":
                    try:
                        message = PoseFrameMessage.model_validate(data)
                    except ValidationError as exc:
                        await _send_protocol_error(
                            session, f"Invalid pose_frame: {exc.errors()[0]['msg']}"
                        )
                        continue
                    await session.handle_pose_frame(message)
                elif msg_type == "inference_error":
                    await session.handle_inference_error(
                        str(data.get("error", "BlazePose inference failed"))
                    )
                elif msg_type == "voice_result":
                    message = VoiceResultMessage.model_validate(data)
                    await session.escalation.on_voice_result(
                        message.transcript, is_final=message.is_final
                    )
                elif msg_type == "manual_response":
                    message = ManualResponseMessage.model_validate(data)
                    await session.escalation.on_voice_result(
                        message.transcript, is_final=True
                    )
                elif msg_type == "voice_timeout":
                    await session.escalation.on_voice_timeout()
                elif msg_type == "simulate_fall":
                    action_id = data.get("action_id")
                    await session.run_action(
                        action_id, "simulate_fall", session.handle_simulate_fall
                    )
                elif msg_type == "reset":
                    action_id = data.get("action_id")
                    await session.run_action(action_id, "reset", session.handle_reset)
                elif msg_type == "set_privacy_mode":
                    message = PrivacyModeMessage.model_validate(data)
                    await session.run_action(
                        message.action_id,
                        "set_privacy_mode",
                        lambda: session.handle_privacy_mode(message.mode),
                    )
                elif msg_type == "client_diagnostics":
                    session.handle_client_diagnostics(
                        ClientDiagnosticsMessage.model_validate(data)
                    )
                elif msg_type == "frame":
                    await session.send_json(
                        {
                            "type": "diagnostic_error",
                            "area": "privacy",
                            "error": (
                                "Raw camera frames are not accepted. BlazePose runs "
                                "in the browser and only landmark data is sent."
                            ),
                        }
                    )
                else:
                    await _send_protocol_error(
                        session, f"Unknown message type: {msg_type!r}"
                    )
            except ValidationError as exc:
                await _send_protocol_error(
                    session, f"Invalid {msg_type} message: {exc.errors()[0]['msg']}"
                )
            except Exception as exc:  # noqa: BLE001 - keep the session alive
                logger.exception("Message handling failed for type=%s", msg_type)
                await session.send_json(
                    {
                        "type": "diagnostic_error",
                        "area": "backend",
                        "error": f"{type(exc).__name__}: message handling failed",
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
    except Exception:  # noqa: BLE001
        logger.exception(
            "WebSocket session failed: application_state=%s client_state=%s",
            websocket.application_state,
            websocket.client_state,
        )
    finally:
        if session is not None:
            await session.close()
