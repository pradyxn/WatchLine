from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response
from starlette.websockets import WebSocketState

from backend.config import get_settings
from backend.escalation import EscalationEvent, EscalationManager
from backend.pose_gate import (
    TRIGGER_NO_CHANGE,
    TRIGGER_PRIORITY,
    PoseGate,
    ensure_pose_model,
    fit_frame_letterbox,
)
from backend.vlm_analyzer import UI_CLASS_LABELS, VLMAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

pose_model_path: Optional[Path] = None
pose_model_preflight_ok: bool = False
pose_model_error: Optional[str] = None
MAX_FRAME_BYTES = 3 * 1024 * 1024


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
        # Verify the actual Tasks model initializes at startup; each session
        # still receives its own PoseGate/landmarker instance.
        probe = await asyncio.to_thread(PoseGate, model_path=pose_model_path)
        await asyncio.to_thread(probe.close)
        pose_model_preflight_ok = True
        logger.info("MediaPipe PoseLandmarker startup preflight succeeded")
    except Exception as exc:
        pose_model_error = type(exc).__name__
        logger.error("MediaPipe PoseLandmarker startup preflight failed (%s)", pose_model_error)
        pose_model_path = None
    yield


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


@app.get("/health")
async def health() -> dict:
    settings = get_settings()
    webhook_configured = bool(settings.alert_webhook_url)
    twilio_configured = bool(
        settings.twilio_account_sid
        and settings.twilio_auth_token
        and settings.twilio_from_number
        and settings.twilio_to_number
    )
    if not settings.gemini_enabled:
        gemini_status = "DISABLED"
    elif not settings.gemini_key_configured:
        gemini_status = "UNCONFIGURED"
    else:
        gemini_status = "CONFIGURED_NOT_YET_VERIFIED"
    return {
        "status": "ok" if pose_model_preflight_ok else "degraded",
        "model_ready": pose_model_preflight_ok,
        "model_file_ready": pose_model_path is not None,
        "model_error": pose_model_error,
        "gemini_configured": settings.gemini_ready,
        "gemini_status": gemini_status,
        "gemini_model": settings.gemini_model,
        "alert_webhook_configured": webhook_configured,
        "twilio_configured": twilio_configured,
        "alert_delivery_configured": webhook_configured or twilio_configured,
        "video_processing": "local_by_default",
    }


class MonitorSession:
    """Manages a single WebSocket monitoring session with single-flight VLM locking."""

    def __init__(self, websocket: WebSocket) -> None:
        if websocket.application_state is not WebSocketState.CONNECTED:
            raise RuntimeError("A monitoring session requires an accepted WebSocket")
        self.ws = websocket
        self.settings = get_settings()
        self.pose_gate = PoseGate(model_path=pose_model_path)
        self.vlm_analyzer = VLMAnalyzer(self.settings)

        self.session_start_mono = time.monotonic()
        self.total_cost_usd: float = 0.0
        self.cost_uncertain: bool = False

        self.vlm_in_flight: bool = False
        self.last_vlm_t_mono: Optional[float] = None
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
        self.gemini_thinking_tokens: Optional[int] = None
        self._gemini_retry_after_mono: float = 0.0
        self.gemini_status = (
            "DISABLED" if not self.settings.gemini_enabled
            else "UNCONFIGURED" if not self.settings.gemini_key_configured
            else "IDLE"
        )
        self._gemini_successful = False
        self._last_local_fallback_person_state: Optional[bool] = None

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
            if self.ws.application_state is WebSocketState.CONNECTING:
                raise RuntimeError("Cannot send before the WebSocket is accepted")
            if (
                self.ws.application_state is WebSocketState.DISCONNECTED
                or self.ws.client_state is WebSocketState.DISCONNECTED
            ):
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
                        "camera_width": self.last_client_diagnostics.get("camera_width"),
                        "camera_height": self.last_client_diagnostics.get("camera_height"),
                        "outgoing_width": self.last_client_diagnostics.get("outgoing_width"),
                        "outgoing_height": self.last_client_diagnostics.get("outgoing_height"),
                        "frame_fit_mode": self.last_client_diagnostics.get("frame_fit_mode"),
                        "preview_mirrored": self.last_client_diagnostics.get("preview_mirrored"),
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
                        "model": self.settings.gemini_model,
                        "last_success_at": self.gemini_last_success_at,
                        "duration_ms": self.gemini_last_duration_ms,
                        "input_tokens": self.gemini_input_tokens,
                        "output_tokens": self.gemini_output_tokens,
                        "thinking_tokens": self.gemini_thinking_tokens,
                        "error": self.gemini_last_error,
                    },
                    "voice": self.last_client_diagnostics,
                },
            }
        )

    async def _trigger_vlm_from_escalation(self, trigger_label: str) -> None:
        await self._maybe_start_vlm(trigger_label, bypass_cooldown=True)

    async def _maybe_start_vlm(self, trigger_label: str, bypass_cooldown: bool = False) -> None:
        if self._closed:
            return

        if not self.settings.gemini_enabled:
            self.gemini_status = "DISABLED"
            return
        if not self.settings.gemini_key_configured:
            self.gemini_status = "UNCONFIGURED"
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

        if not bypass_cooldown and self.last_vlm_t_mono is not None:
            if (now_mono - self.last_vlm_t_mono) < 1.5:
                return

        self.vlm_in_flight = True
        self.last_vlm_t_mono = now_mono
        self.gemini_status = "IN_FLIGHT"
        self.gemini_last_error = None
        await self.send_json(
            {
                "type": "vlm_status",
                "in_flight": True,
                "model": self.settings.gemini_model,
            }
        )
        self._vlm_task = asyncio.create_task(self._run_vlm(trigger_label))

    async def _run_vlm(self, trigger_label: str) -> None:
        started = time.perf_counter()
        try:
            snapshot = self.pose_gate.get_buffer_snapshot()
            logger.info(
                "Gemini request started: model=%s trigger=%s buffered_frames=%d",
                self.settings.gemini_model,
                trigger_label,
                len(snapshot),
            )
            result = await self.vlm_analyzer.analyze_buffer(snapshot, trigger_label)
            self.total_cost_usd += result.call_cost_usd
            if result.cost_uncertain:
                self.cost_uncertain = True
            self.last_evidence_needs_review = result.evidence_needs_review
            self.gemini_status = "SUCCESS"
            self._gemini_successful = True
            self.gemini_last_success_at = datetime.now(timezone.utc).isoformat()
            self.gemini_last_duration_ms = result.request_duration_ms
            self.gemini_input_tokens = result.input_tokens
            self.gemini_output_tokens = result.output_tokens
            self.gemini_thinking_tokens = result.thinking_tokens
            self.gemini_last_error = None
            logger.info(
                "Gemini request completed: model=%s duration_ms=%d input_tokens=%s output_tokens=%s scores=%s",
                self.settings.gemini_model,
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
                    "evidence_needs_review": result.evidence_needs_review,
                    "cost_usd": round(self.total_cost_usd, 6),
                    "cost_uncertain": self.cost_uncertain,
                    "footer_text": self._format_footer(),
                }
            )
            await self.escalation.on_vlm_result(result.scores_ui, result.narrative)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.gemini_status = "ERROR"
            self.gemini_last_duration_ms = int(
                (time.perf_counter() - started) * 1000
            )
            self.gemini_last_error = (
                f"{type(exc).__name__}: Gemini request failed. Check server logs for details."
            )
            self._gemini_retry_after_mono = time.monotonic() + 5.0
            self.queued_trigger = None
            logger.error(
                "Gemini request failed: model=%s duration_ms=%d error_type=%s",
                self.settings.gemini_model,
                self.gemini_last_duration_ms,
                type(exc).__name__,
            )
            if not self._gemini_successful and self.last_pose_metrics is not None:
                await self._send_local_pose_fallback(self.last_pose_metrics.person_present)
        finally:
            self.vlm_in_flight = False
            await self.send_json(
                {
                    "type": "vlm_status",
                    "in_flight": False,
                    "model": self.settings.gemini_model,
                    "status": self.gemini_status,
                    "error": self.gemini_last_error,
                    "last_success_at": self.gemini_last_success_at,
                    "duration_ms": self.gemini_last_duration_ms,
                }
            )
            if self.queued_trigger and not self._closed:
                next_trigger = self.queued_trigger
                self.queued_trigger = None
                await self._maybe_start_vlm(next_trigger, bypass_cooldown=False)

    async def _send_local_pose_fallback(self, person_present: bool) -> None:
        """Display a truthful local-only presence result when Gemini is unavailable."""
        category = "UNCLEAR / OTHER" if person_present else "NO PERSON VISIBLE"
        scores = {label: 0.0 for _, label in UI_CLASS_LABELS}
        scores[category] = 100.0
        narrative = (
            "LOCAL POSE ONLY: PERSON VISIBLE; ACTIVITY CLASSIFICATION REQUIRES GEMINI."
            if person_present
            else "LOCAL POSE ONLY: NO PERSON VISIBLE IN THE CURRENT CAMERA FRAME."
        )
        await self.send_json(
            {
                "type": "vlm_result",
                "narrative": narrative,
                "scores": scores,
                "classification_source": "LOCAL_POSE_ONLY",
                "is_simulated": False,
                "cost_usd": round(self.total_cost_usd, 6),
                "cost_uncertain": self.cost_uncertain,
                "footer_text": "LOCAL POSE ONLY / GEMINI UNAVAILABLE",
            }
        )

    async def handle_frame_bytes(self, jpeg_bytes: bytes) -> None:
        if not jpeg_bytes:
            raise ValueError("JPEG frame is empty")
        if len(jpeg_bytes) > MAX_FRAME_BYTES:
            raise ValueError("JPEG frame exceeds the 3 MiB limit")
        stage1 = await asyncio.to_thread(
            self.pose_gate.process_frame,
            jpeg_bytes,
            self.last_vlm_t_mono,
            self.escalation.is_review_or_escalation,
        )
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
        await self._send_telemetry_tick()

        gemini_unavailable = (
            not self.settings.gemini_ready
            or (self.gemini_status == "ERROR" and not self._gemini_successful)
        )
        if gemini_unavailable:
            person_state = bool(stage1.metrics.person_present)
            if (
                frame_index == 1
                or frame_index % 20 == 0
                or person_state != self._last_local_fallback_person_state
            ):
                self._last_local_fallback_person_state = person_state
                await self._send_local_pose_fallback(person_state)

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

        self.escalation.simulation_mode = True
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
        await self.escalation.on_vlm_result(synthetic_scores, narrative)

    async def handle_reset(self) -> None:
        task = self._vlm_task
        self._vlm_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.vlm_in_flight = False
        self._gemini_successful = False
        self._last_local_fallback_person_state = None
        self.queued_trigger = None
        self.last_vlm_t_mono = None
        self.session_start_mono = time.monotonic()
        self.total_cost_usd = 0.0
        self.cost_uncertain = False
        self.last_footer_text = "SYSTEM RESET / 0 MS"
        self.last_evidence_needs_review = False
        self.gemini_status = (
            "DISABLED" if not self.settings.gemini_enabled
            else "UNCONFIGURED" if not self.settings.gemini_key_configured
            else "IDLE"
        )
        self.gemini_last_error = None
        self.gemini_last_duration_ms = None
        self.gemini_input_tokens = None
        self.gemini_output_tokens = None
        self.gemini_thinking_tokens = None
        self._gemini_retry_after_mono = 0.0
        self.last_pose_metrics = None
        self.frames_received = 0
        self.pose_gate.reset()
        await self.escalation.reset()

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
                "camera_width",
                "camera_height",
                "outgoing_width",
                "outgoing_height",
                "frame_fit_mode",
                "preview_mirrored",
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
                    resized = fit_frame_letterbox(frame, 640, 360)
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
        self.pose_gate.close()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    session: Optional[MonitorSession] = None
    try:
        await websocket.accept()
        session = MonitorSession(websocket)
        await session.start_backend_video_if_configured()
        await session.send_json(
            {
                "type": "runtime_status",
                "model_initialized": session.pose_gate.initialized,
                "gemini_status": session.gemini_status,
                "gemini_model": session.settings.gemini_model,
                "alert_delivery_configured": bool(
                    session.settings.alert_webhook_url
                    or (
                        session.settings.twilio_account_sid
                        and session.settings.twilio_auth_token
                        and session.settings.twilio_from_number
                        and session.settings.twilio_to_number
                    )
                ),
                "video_processing": "local_by_default",
            }
        )
        await session._send_telemetry_tick()
        while not session._closed:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                await session.send_json(
                    {"type": "diagnostic_error", "area": "websocket", "error": "Expected a JSON object"}
                )
                continue
            msg_type = data.get("type")

            if msg_type == "frame":
                session.frames_received += 1
                b64 = data.get("jpeg_b64", "")
                if b64 and not isinstance(b64, str):
                    await session.send_json(
                        {
                            "type": "diagnostic_error",
                            "area": "vision",
                            "error": "JPEG frame payload must be a Base64 string",
                        }
                    )
                    continue
                if b64:
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    if len(b64) > ((MAX_FRAME_BYTES + 2) // 3) * 4:
                        await session.send_json(
                            {
                                "type": "diagnostic_error",
                                "area": "vision",
                                "error": "Encoded frame exceeds the 3 MiB limit",
                            }
                        )
                        continue
                    try:
                        jpeg_bytes = base64.b64decode(b64, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        logger.warning(
                            "Invalid base64 frame: received=%d encoded_chars=%d error=%s",
                            session.frames_received,
                            len(b64),
                            exc,
                        )
                        await session.send_json(
                            {
                                "type": "diagnostic_error",
                                "area": "vision",
                                "error": "Invalid base64 JPEG frame",
                            }
                        )
                        continue
                    if session.frames_received == 1 or session.frames_received % 20 == 0:
                        logger.info(
                            "Frame received: count=%d received_at=%s encoded_chars=%d jpeg_bytes=%d client_ts=%s",
                            session.frames_received,
                            datetime.now(timezone.utc).isoformat(),
                            len(b64),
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
                is_final = bool(data.get("is_final", True))
                await session.escalation.on_voice_result(transcript, is_final=is_final)

            elif msg_type == "voice_timeout":
                await session.escalation.on_voice_timeout()

            elif msg_type == "simulate_fall":
                await session.handle_simulate_fall()

            elif msg_type == "reset":
                await session.handle_reset()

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
