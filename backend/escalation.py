from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable, Dict, Optional

import httpx

from backend.config import Settings

logger = logging.getLogger(__name__)

# Escalation states
STATE_MONITORING = "MONITORING"
STATE_FALL_REVIEW = "FALL_REVIEW"
STATE_VOICE_CHECK_1 = "VOICE_CHECK_1"
STATE_VOICE_ESCALATION = "VOICE_ESCALATION"
STATE_DISPATCHED = "DISPATCHED"
STATE_RECOVERED = "RECOVERED"

TARGET_EMERGENCY = "emergency"
TARGET_FAMILY = "family"

AFFIRMATIVE_RE = re.compile(
    r"\b(i'?m\s+(okay|ok|fine|good|alright)|i\s+am\s+(okay|ok|fine|good|alright)|"
    r"false\s+alarm|all\s+good|no\s+help|stand\s+down|i'?m\s+all\s+right)\b",
    re.IGNORECASE,
)

CANCEL_RE = re.compile(
    r"\b(cancel|stop|never\s+mind|don'?t\s+(send|call|alert)|do\s+not\s+(send|call|alert))\b",
    re.IGNORECASE,
)

EMERGENCY_RE = re.compile(
    r"\b(help|emergency|call\s+911|911|ambulance|hurt|injured|in\s+pain|i\s+fell)\b",
    re.IGNORECASE,
)

FAMILY_RE = re.compile(
    r"\b(family|my\s+(son|daughter|wife|husband|carer|caregiver|neighbour|neighbor)|"
    r"caregiver|next\s+of\s+kin|contact\s+my)\b",
    re.IGNORECASE,
)


@dataclass
class EscalationEvent:
    state: str
    alert_active: bool
    countdown_sec: Optional[int] = None
    speak_text: Optional[str] = None
    listen_sec: Optional[int] = None
    dispatch_status: Optional[str] = None
    dispatch_target: Optional[str] = None

    def to_ws_dict(self) -> dict:
        return {
            "type": "escalation_update",
            "state": self.state,
            "alert_active": self.alert_active,
            "countdown_sec": self.countdown_sec,
            "speak_text": self.speak_text,
            "listen_sec": self.listen_sec,
            "dispatch_status": self.dispatch_status,
            "dispatch_target": self.dispatch_target,
        }


class EscalationManager:
    """Stage 3 fall escalation state machine and half-duplex voice intents."""

    def __init__(
        self,
        settings: Settings,
        emit_callback: Callable[[EscalationEvent], Awaitable[None]],
        request_vlm_callback: Callable[[str], Awaitable[None]],
        snapshot_provider: Optional[Callable[[], Optional[bytes]]] = None,
    ) -> None:
        self.settings = settings
        self._emit = emit_callback
        self._request_vlm = request_vlm_callback
        self._snapshot_provider = snapshot_provider

        self.state: str = STATE_MONITORING
        self.consecutive_fall_count: int = 0
        self.dismissed_cooldown_until: float = 0.0
        self.countdown_sec: Optional[int] = None

        self.latest_scores: Dict[str, float] = {}
        self.latest_narrative: str = ""

        self._review_task: Optional[asyncio.Task] = None
        self._escalation_task: Optional[asyncio.Task] = None
        self._dispatch_task: Optional[asyncio.Task] = None
        self._recovery_task: Optional[asyncio.Task] = None
        self.simulation_mode: bool = False
        self.last_dispatch_status: str = "NOT_ATTEMPTED"
        self.last_dispatch_target: Optional[str] = None

    @property
    def is_alert_active(self) -> bool:
        return self.state != STATE_MONITORING

    @property
    def is_review_or_escalation(self) -> bool:
        return self.state in (
            STATE_FALL_REVIEW,
            STATE_VOICE_CHECK_1,
            STATE_VOICE_ESCALATION,
        )

    async def _cancel_timers(self) -> None:
        # A countdown task may itself transition to DISPATCHED. Never cancel
        # the task currently executing the transition; await every other task.
        current = asyncio.current_task()
        tasks = (
            self._review_task,
            self._escalation_task,
            self._dispatch_task,
            self._recovery_task,
        )
        self._review_task = None
        self._escalation_task = None
        self._dispatch_task = None
        self._recovery_task = None
        self.countdown_sec = None
        pending = [task for task in tasks if task is not None and task is not current]
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def close(self) -> None:
        await self._cancel_timers()

    def export_state(self) -> dict:
        """Return the bounded state the browser may hold for a reconnect."""
        return {
            "escalation_state": self.state,
            "consecutive_fall_count": self.consecutive_fall_count,
            "countdown_remaining": self.countdown_sec,
            "simulation_mode": self.simulation_mode,
            "latest_scores": dict(self.latest_scores),
            "latest_narrative": self.latest_narrative[:500],
            "dismissed_cooldown_remaining": max(
                0.0, self.dismissed_cooldown_until - time.monotonic()
            ),
            "dispatch_status": self.last_dispatch_status,
            "dispatch_target": self.last_dispatch_target,
        }

    async def restore_state(self, snapshot: dict) -> None:
        """Restore a validated snapshot after a WebSocket reconnect.

        Timers are re-armed from the remaining time. A dispatch that was in
        flight is not repeated; it is reported as interrupted so no duplicate
        emergency message can be sent.
        """
        await self._cancel_timers()
        self.state = str(snapshot.get("escalation_state", STATE_MONITORING))
        self.consecutive_fall_count = int(snapshot.get("consecutive_fall_count", 0))
        self.simulation_mode = bool(snapshot.get("simulation_mode", False))
        self.latest_scores = dict(snapshot.get("latest_scores") or {})
        self.latest_narrative = str(snapshot.get("latest_narrative") or "")[:500]
        self.dismissed_cooldown_until = time.monotonic() + float(
            snapshot.get("dismissed_cooldown_remaining") or 0.0
        )
        self.last_dispatch_status = str(
            snapshot.get("dispatch_status") or "NOT_ATTEMPTED"
        )
        target = snapshot.get("dispatch_target")
        self.last_dispatch_target = target if target in (TARGET_EMERGENCY, TARGET_FAMILY) else None

        if self.state == STATE_VOICE_ESCALATION:
            remaining = int(snapshot.get("countdown_remaining") or 15)
            self.countdown_sec = max(1, min(15, remaining))
            self._start_countdown(self.countdown_sec)
        elif self.state == STATE_FALL_REVIEW:
            self._start_review_confirmation()
        elif self.state == STATE_DISPATCHED:
            # Never repeat a dispatch after a reconnect.
            self.last_dispatch_status = "INTERRUPTED_BY_RECONNECT"

        await self._emit(
            EscalationEvent(
                state=self.state,
                alert_active=self.is_alert_active,
                countdown_sec=self.countdown_sec,
                speak_text=None,
                listen_sec=None,
                dispatch_status=self.last_dispatch_status,
                dispatch_target=self.last_dispatch_target,
            )
        )

    async def reset(self) -> None:
        await self._cancel_timers()
        self.state = STATE_MONITORING
        self.consecutive_fall_count = 0
        self.dismissed_cooldown_until = 0.0
        self.latest_scores = {}
        self.latest_narrative = ""
        self.simulation_mode = False
        self.last_dispatch_status = "NOT_ATTEMPTED"
        self.last_dispatch_target = None
        await self._emit(
            EscalationEvent(
                state=STATE_MONITORING,
                alert_active=False,
                countdown_sec=None,
                speak_text=None,
                listen_sec=None,
            )
        )

    async def on_vlm_result(
        self,
        scores_ui: Dict[str, float],
        narrative: str,
        now_mono: Optional[float] = None,
    ) -> None:
        now = now_mono if now_mono is not None else time.monotonic()
        self.latest_scores = scores_ui
        self.latest_narrative = narrative

        possible_fall = float(scores_ui.get("POSSIBLE FALL · REVIEW", 0.0))
        upright_sum = (
            float(scores_ui.get("STANDING", 0.0))
            + float(scores_ui.get("WALKING", 0.0))
            + float(scores_ui.get("SITTING", 0.0))
        )

        # Global RECOVERED interrupt.
        if self.state in (
            STATE_FALL_REVIEW,
            STATE_VOICE_CHECK_1,
            STATE_VOICE_ESCALATION,
            STATE_DISPATCHED,
        ):
            if upright_sum >= 65.0 and possible_fall < 20.0:
                await self._enter_recovered()
                return

        if possible_fall >= 45.0:
            self.consecutive_fall_count += 1
        else:
            self.consecutive_fall_count = 0

        if self.state in (STATE_RECOVERED, STATE_DISPATCHED):
            return

        if self.state == STATE_MONITORING:
            if now < self.dismissed_cooldown_until:
                return

            if possible_fall >= 75.0 or (
                possible_fall >= 45.0 and self.consecutive_fall_count >= 2
            ):
                await self._enter_voice_check_1()
            elif 45.0 <= possible_fall < 75.0:
                await self._enter_fall_review()

        elif self.state == STATE_FALL_REVIEW:
            if possible_fall >= 45.0:
                await self._enter_voice_check_1()
            else:
                await self._cancel_timers()
                self.state = STATE_MONITORING
                self.consecutive_fall_count = 0
                await self._emit(
                    EscalationEvent(
                        state=STATE_MONITORING,
                        alert_active=False,
                        countdown_sec=None,
                        speak_text=None,
                        listen_sec=None,
                    )
                )

    async def on_activity_result(
        self,
        scores_ui: Dict[str, float],
        narrative: str,
        now_mono: Optional[float] = None,
    ) -> None:
        await self.on_vlm_result(scores_ui, narrative, now_mono=now_mono)

    async def on_voice_result(
        self,
        transcript: str,
        is_final: bool = True,
        now_mono: Optional[float] = None,
    ) -> None:
        if not is_final or self.state not in (
            STATE_VOICE_CHECK_1,
            STATE_VOICE_ESCALATION,
        ):
            return
        if not transcript or not transcript.strip():
            return

        now = now_mono if now_mono is not None else time.monotonic()
        text = transcript.strip()

        if AFFIRMATIVE_RE.search(text) or (
            self.state == STATE_VOICE_ESCALATION and CANCEL_RE.search(text)
        ):
            await self._cancel_timers()
            self.state = STATE_MONITORING
            self.consecutive_fall_count = 0
            self.dismissed_cooldown_until = now + 12.0
            await self._emit(
                EscalationEvent(
                    state=STATE_MONITORING,
                    alert_active=False,
                    countdown_sec=None,
                    speak_text="Understood. Standing down.",
                    listen_sec=None,
                )
            )
            return

        if EMERGENCY_RE.search(text):
            await self._enter_dispatched(TARGET_EMERGENCY)
            return

        if self.state == STATE_VOICE_ESCALATION and FAMILY_RE.search(text):
            # A family request is not permission to contact emergency services.
            await self._enter_dispatched(TARGET_FAMILY)

    async def on_voice_timeout(self) -> None:
        if self.state != STATE_VOICE_CHECK_1:
            return

        possible_fall = float(self.latest_scores.get("POSSIBLE FALL · REVIEW", 0.0))
        lying_resting = float(self.latest_scores.get("LYING / RESTING", 0.0))

        if possible_fall >= 45.0 or lying_resting >= 50.0:
            await self._enter_voice_escalation()
        else:
            await self._cancel_timers()
            self.state = STATE_MONITORING
            self.consecutive_fall_count = 0
            await self._emit(
                EscalationEvent(
                    state=STATE_MONITORING,
                    alert_active=False,
                    countdown_sec=None,
                    speak_text=None,
                    listen_sec=None,
                )
            )

    async def _enter_recovered(self) -> None:
        await self._cancel_timers()
        self.state = STATE_RECOVERED
        self.consecutive_fall_count = 0
        self.dismissed_cooldown_until = time.monotonic() + 8.0
        await self._emit(
            EscalationEvent(
                state=STATE_RECOVERED,
                alert_active=False,
                countdown_sec=None,
                speak_text="Glad to see you're back up. Resuming normal monitoring.",
                listen_sec=None,
            )
        )

        async def _return_to_monitoring() -> None:
            try:
                await asyncio.sleep(3.0)
                if self.state == STATE_RECOVERED:
                    self.state = STATE_MONITORING
                    await self._emit(
                        EscalationEvent(
                            state=STATE_MONITORING,
                            alert_active=False,
                            countdown_sec=None,
                            speak_text=None,
                            listen_sec=None,
                        )
                    )
            except asyncio.CancelledError:
                pass

        self._recovery_task = asyncio.create_task(_return_to_monitoring())

    async def _enter_fall_review(self) -> None:
        await self._cancel_timers()
        self.state = STATE_FALL_REVIEW
        await self._emit(
            EscalationEvent(
                state=STATE_FALL_REVIEW,
                alert_active=True,
                countdown_sec=None,
                speak_text=None,
                listen_sec=None,
            )
        )

        self._start_review_confirmation()

    def _start_review_confirmation(self) -> None:
        async def _delayed_confirm() -> None:
            try:
                await asyncio.sleep(1.0)
                if self.state == STATE_FALL_REVIEW:
                    await self._request_vlm("FALL REVIEW CONFIRMATION")
            except asyncio.CancelledError:
                pass

        self._review_task = asyncio.create_task(_delayed_confirm())

    async def _enter_voice_check_1(self) -> None:
        await self._cancel_timers()
        self.state = STATE_VOICE_CHECK_1
        await self._emit(
            EscalationEvent(
                state=STATE_VOICE_CHECK_1,
                alert_active=True,
                countdown_sec=None,
                speak_text="Are you okay?",
                listen_sec=8,
            )
        )

    async def _enter_voice_escalation(self) -> None:
        await self._cancel_timers()
        self.state = STATE_VOICE_ESCALATION
        self.countdown_sec = 15
        await self._emit(
            EscalationEvent(
                state=STATE_VOICE_ESCALATION,
                alert_active=True,
                countdown_sec=15,
                speak_text=(
                    "I detected a possible fall and haven't heard back from you. "
                    "Tell me whether you want me to alert your family or contact emergency services."
                ),
                listen_sec=15,
            )
        )

        self._start_countdown(15)

    def _start_countdown(self, seconds: int) -> None:
        async def _countdown_loop() -> None:
            try:
                for remaining in range(max(0, seconds - 1), -1, -1):
                    await asyncio.sleep(1.0)
                    if self.state != STATE_VOICE_ESCALATION:
                        return
                    self.countdown_sec = remaining
                    if remaining == 0:
                        await self._enter_dispatched(TARGET_EMERGENCY)
                        return
                    await self._emit(
                        EscalationEvent(
                            state=STATE_VOICE_ESCALATION,
                            alert_active=True,
                            countdown_sec=remaining,
                            speak_text=None,
                            listen_sec=None,
                        )
                    )
            except asyncio.CancelledError:
                pass

        self._escalation_task = asyncio.create_task(_countdown_loop())

    def _providers_configured(self) -> bool:
        return bool(
            self.settings.alert_webhook_url
            or (
                self.settings.twilio_account_sid
                and self.settings.twilio_auth_token
                and self.settings.twilio_from_number
                and self.settings.twilio_to_number
            )
        )

    async def _enter_dispatched(self, target: str = TARGET_EMERGENCY) -> None:
        await self._cancel_timers()
        self.state = STATE_DISPATCHED
        self.last_dispatch_target = target
        if self.simulation_mode:
            speak_text = "Simulation only. No real emergency message will be sent."
        elif not self._providers_configured():
            speak_text = "No emergency alert destination is configured. No message can be sent."
        elif target == TARGET_FAMILY:
            speak_text = "I am attempting to alert your family contact now."
        else:
            speak_text = "I am attempting to send the configured emergency alert now."
        await self._emit(
            EscalationEvent(
                state=STATE_DISPATCHED,
                alert_active=True,
                countdown_sec=None,
                speak_text=speak_text,
                listen_sec=None,
                dispatch_status="SIMULATION" if self.simulation_mode else "PENDING",
                dispatch_target=target,
            )
        )
        self._dispatch_task = asyncio.create_task(self._dispatch_emergency_alerts())

    async def _dispatch_emergency_alerts(self) -> None:
        target = self.last_dispatch_target or TARGET_EMERGENCY
        if self.simulation_mode:
            # A simulated event must never call a webhook or Twilio, even when
            # real destinations are configured in the local environment.
            self.last_dispatch_status = "SIMULATION_SUPPRESSED"
            await self._emit(
                EscalationEvent(
                    state=STATE_DISPATCHED,
                    alert_active=True,
                    dispatch_status=self.last_dispatch_status,
                    dispatch_target=target,
                )
            )
            logger.info("Simulation dispatch suppressed; no external alert sent")
            return

        confidence = float(self.latest_scores.get("POSSIBLE FALL · REVIEW", 0.0))
        # Privacy: the payload carries structured state only, never a snapshot.
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "narrative_summary": self.latest_narrative,
            "confidence": confidence,
            "target": target,
            "source": "watchline",
        }

        configured: list[str] = []
        succeeded: list[str] = []

        if self.settings.alert_webhook_url:
            configured.append("webhook")
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(self.settings.alert_webhook_url, json=payload)
                    resp.raise_for_status()
                succeeded.append("webhook")
                logger.info("Emergency alert webhook delivery succeeded (target=%s)", target)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Emergency alert webhook delivery failed (%s)", type(exc).__name__
                )

        twilio_configured = bool(
            self.settings.twilio_account_sid
            and self.settings.twilio_auth_token
            and self.settings.twilio_from_number
            and self.settings.twilio_to_number
        )
        if twilio_configured:
            configured.append("twilio")
            try:
                twilio_url = (
                    f"https://api.twilio.com/2010-04-01/Accounts/"
                    f"{self.settings.twilio_account_sid}/Messages.json"
                )
                label = "FAMILY ALERT" if target == TARGET_FAMILY else "FALL ALERT"
                body = (
                    f"{label} ({confidence:.1f}%): "
                    f"{self.latest_narrative or 'Possible fall detected.'}"
                )
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        twilio_url,
                        auth=(
                            self.settings.twilio_account_sid,
                            self.settings.twilio_auth_token,
                        ),
                        data={
                            "From": self.settings.twilio_from_number,
                            "To": self.settings.twilio_to_number,
                            "Body": body,
                        },
                    )
                    resp.raise_for_status()
                succeeded.append("twilio")
                logger.info("Emergency SMS provider accepted the alert (target=%s)", target)
            except Exception as exc:  # noqa: BLE001
                logger.error("Emergency SMS delivery failed (%s)", type(exc).__name__)

        if not configured:
            status = "NOT_CONFIGURED"
            logger.warning("No external emergency alert provider is configured; no alert sent")
        elif len(succeeded) == len(configured):
            status = "ACCEPTED_BY_PROVIDER"
        elif succeeded:
            status = "PARTIAL_ACCEPTANCE"
        else:
            status = "FAILED"

        self.last_dispatch_status = status
        await self._emit(
            EscalationEvent(
                state=STATE_DISPATCHED,
                alert_active=True,
                dispatch_status=status,
                dispatch_target=target,
            )
        )
