from __future__ import annotations

import asyncio
import base64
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

AFFIRMATIVE_RE = re.compile(
    r"\b(i'?m\s+(okay|ok|fine|good|alright)|i\s+am\s+(okay|ok|fine|good|alright)|"
    r"false\s+alarm|cancel|no\s+help|all\s+good)\b",
    re.IGNORECASE,
)

HELP_NEEDED_RE = re.compile(
    r"\b(i'?m\s+not\s+(?:okay|ok|fine|alright)|"
    r"i\s+am\s+not\s+(?:okay|ok|fine|alright)|"
    r"not\s+(?:okay|ok|fine|alright)|"
    r"i\s+fell|i\s+need\s+help|need\s+help|help\s+me|"
    r"i'?m\s+(?:hurt|injured)|i\s+am\s+(?:hurt|injured)|"
    r"need\s+assistance|help)\b",
    re.IGNORECASE,
)

DIRECT_DISPATCH_RE = re.compile(
    r"\b(911|112|emergency|call\s+(?:an?\s+)?ambulance|"
    r"call\s+(?:emergency\s+services|my\s+family)|"
    r"(?:alert|notify|contact)\s+(?:my\s+)?(?:family|emergency\s+contact|emergency\s+services)|"
    r"send\s+(?:an?\s+)?(?:emergency\s+)?alert)\b",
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
    simulated: bool = False

    def to_ws_dict(self) -> dict:
        return {
            "type": "escalation_update",
            "state": self.state,
            "alert_active": self.alert_active,
            "countdown_sec": self.countdown_sec,
            "speak_text": self.speak_text,
            "listen_sec": self.listen_sec,
            "dispatch_status": self.dispatch_status,
            "simulated": self.simulated,
        }


class EscalationManager:
    """Stage 3 Fall Escalation State Machine & Half-Duplex Voice Intent Handler."""

    def __init__(
        self,
        settings: Settings,
        emit_callback: Callable[[EscalationEvent], Awaitable[None]],
        request_vlm_callback: Callable[[str], Awaitable[None]],
        snapshot_provider: Callable[[], Optional[bytes]],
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
        self.simulation_mode: bool = False

        self._review_task: Optional[asyncio.Task] = None
        self._escalation_task: Optional[asyncio.Task] = None
        self._dispatch_task: Optional[asyncio.Task] = None

    async def _emit_event(self, event: EscalationEvent) -> None:
        event.simulated = event.simulated or self.simulation_mode
        await self._emit(event)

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
        current = asyncio.current_task()
        tasks = (self._review_task, self._escalation_task, self._dispatch_task)
        self._review_task = None
        self._escalation_task = None
        self._dispatch_task = None
        self.countdown_sec = None
        pending = [task for task in tasks if task is not None and task is not current]
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def close(self) -> None:
        tasks = (
            self._review_task,
            self._escalation_task,
            self._dispatch_task,
        )
        self._review_task = None
        self._escalation_task = None
        self._dispatch_task = None
        self.countdown_sec = None

        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
        if any(task is not None for task in tasks):
            await asyncio.gather(
                *(task for task in tasks if task is not None),
                return_exceptions=True,
            )

    async def reset(self) -> None:
        await self._cancel_timers()
        self.state = STATE_MONITORING
        self.consecutive_fall_count = 0
        self.dismissed_cooldown_until = 0.0
        self.latest_scores = {}
        self.latest_narrative = ""
        self.simulation_mode = False
        await self._emit_event(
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
        simulated: bool = False,
    ) -> None:
        self.simulation_mode = self.simulation_mode or bool(simulated)
        now = now_mono if now_mono is not None else time.monotonic()
        self.latest_scores = scores_ui
        self.latest_narrative = narrative

        possible_fall = scores_ui.get("POSSIBLE FALL · REVIEW", 0.0)
        upright_sum = (
            scores_ui.get("STANDING", 0.0)
            + scores_ui.get("WALKING", 0.0)
            + scores_ui.get("SITTING", 0.0)
        )

        # Global RECOVERED Interrupt
        if self.state in (
            STATE_FALL_REVIEW,
            STATE_VOICE_CHECK_1,
            STATE_VOICE_ESCALATION,
            STATE_DISPATCHED,
        ):
            if upright_sum >= 65.0 and possible_fall < 20.0:
                await self._cancel_timers()
                self.state = STATE_MONITORING
                self.consecutive_fall_count = 0
                await self._emit_event(
                    EscalationEvent(
                        state=STATE_MONITORING,
                        alert_active=False,
                        countdown_sec=None,
                        speak_text="Glad to see you're back up. Resuming normal monitoring.",
                        listen_sec=None,
                    )
                )
                return

        if possible_fall >= 45.0:
            self.consecutive_fall_count += 1
        else:
            self.consecutive_fall_count = 0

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
                await self._emit_event(
                    EscalationEvent(
                        state=STATE_MONITORING,
                        alert_active=False,
                        countdown_sec=None,
                        speak_text=None,
                        listen_sec=None,
                    )
                )

    async def on_voice_result(
        self,
        transcript: str,
        is_final: bool = True,
        now_mono: Optional[float] = None,
    ) -> str:
        if not is_final:
            return "IGNORED_INTERIM"
        if self.state not in (STATE_VOICE_CHECK_1, STATE_VOICE_ESCALATION):
            return "IGNORED_STATE"
        if not transcript or not transcript.strip():
            return "EMPTY"

        now = now_mono if now_mono is not None else time.monotonic()
        text = transcript.strip()

        # Affirmative language wins before help/dispatch matching.
        if AFFIRMATIVE_RE.search(text):
            await self._cancel_timers()
            self.state = STATE_MONITORING
            self.consecutive_fall_count = 0
            self.dismissed_cooldown_until = now + 12.0
            await self._emit_event(
                EscalationEvent(
                    state=STATE_MONITORING,
                    alert_active=False,
                    countdown_sec=None,
                    speak_text="Understood. Standing down.",
                    listen_sec=None,
                )
            )
            return "AFFIRMATIVE"

        # An explicit request to contact someone is the only spoken intent
        # that dispatches immediately. Generic distress moves to confirmation.
        if DIRECT_DISPATCH_RE.search(text):
            await self._enter_dispatched()
            return "DIRECT_DISPATCH"

        if HELP_NEEDED_RE.search(text) or re.search(r"\\bhelp\\b", text, re.IGNORECASE):
            if self.state == STATE_VOICE_CHECK_1:
                await self._enter_voice_escalation()
                return "HELP_CONFIRMATION"
            await self._emit_event(
                EscalationEvent(
                    state=STATE_VOICE_ESCALATION,
                    alert_active=True,
                    countdown_sec=self.countdown_sec,
                    speak_text=(
                        "I understand you need help. Do you want me to alert your family "
                        "or contact emergency services? Say alert my family or call "
                        "emergency services."
                    ),
                    listen_sec=8,
                )
            )
            return "HELP_CONFIRMATION_REQUIRED"

        return "UNRECOGNIZED"

    async def on_voice_timeout(self) -> None:
        if self.state != STATE_VOICE_CHECK_1:
            return

        possible_fall = self.latest_scores.get("POSSIBLE FALL · REVIEW", 0.0)
        lying_resting = self.latest_scores.get("LYING / RESTING", 0.0)

        if possible_fall >= 45.0 or lying_resting >= 50.0:
            await self._enter_voice_escalation()
        else:
            await self._cancel_timers()
            self.state = STATE_MONITORING
            self.consecutive_fall_count = 0
            await self._emit_event(
                EscalationEvent(
                    state=STATE_MONITORING,
                    alert_active=False,
                    countdown_sec=None,
                    speak_text=None,
                    listen_sec=None,
                )
            )

    async def _enter_fall_review(self) -> None:
        await self._cancel_timers()
        self.state = STATE_FALL_REVIEW
        await self._emit_event(
            EscalationEvent(
                state=STATE_FALL_REVIEW,
                alert_active=True,
                countdown_sec=None,
                speak_text=None,
                listen_sec=None,
            )
        )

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
        await self._emit_event(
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
        await self._emit_event(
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

        async def _countdown_loop() -> None:
            try:
                for remaining in range(14, -1, -1):
                    await asyncio.sleep(1.0)
                    if self.state != STATE_VOICE_ESCALATION:
                        return
                    self.countdown_sec = remaining
                    if remaining == 0:
                        await self._enter_dispatched()
                        return
                    await self._emit_event(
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

    async def _enter_dispatched(self) -> None:
        await self._cancel_timers()
        self.state = STATE_DISPATCHED
        webhook_configured = bool(self.settings.alert_webhook_url)
        twilio_configured = all((
            self.settings.twilio_account_sid,
            self.settings.twilio_auth_token,
            self.settings.twilio_from_number,
            self.settings.twilio_to_number,
        ))
        providers_configured = webhook_configured or twilio_configured

        if self.simulation_mode:
            speak_text = "This is a simulated fall. No external alert will be sent."
            dispatch_status = "SIMULATION_SUPPRESSED"
        elif not providers_configured:
            speak_text = "No external alert provider is configured. No notification has been sent."
            dispatch_status = "NOT_CONFIGURED"
        else:
            speak_text = "Attempting configured alert delivery. Provider acceptance is not yet confirmed."
            dispatch_status = "ATTEMPTING"

        await self._emit_event(
            EscalationEvent(
                state=STATE_DISPATCHED,
                alert_active=True,
                speak_text=speak_text,
                dispatch_status=dispatch_status,
                simulated=self.simulation_mode,
            )
        )
        self._dispatch_task = asyncio.create_task(self._dispatch_emergency_alerts())

    async def _dispatch_emergency_alerts(self) -> None:
        if self.simulation_mode:
            await self._emit_event(
                EscalationEvent(
                    state=STATE_DISPATCHED,
                    alert_active=True,
                    dispatch_status="SIMULATION_SUPPRESSED",
                    simulated=True,
                )
            )
            return

        webhook_configured = bool(self.settings.alert_webhook_url)
        twilio_configured = all((
            self.settings.twilio_account_sid,
            self.settings.twilio_auth_token,
            self.settings.twilio_from_number,
            self.settings.twilio_to_number,
        ))
        if not webhook_configured and not twilio_configured:
            await self._emit_event(
                EscalationEvent(
                    state=STATE_DISPATCHED,
                    alert_active=True,
                    dispatch_status="NOT_CONFIGURED",
                )
            )
            return

        snapshot_bytes = self._snapshot_provider()
        snapshot_b64 = (
            base64.b64encode(snapshot_bytes).decode("ascii") if snapshot_bytes else ""
        )
        confidence = self.latest_scores.get("POSSIBLE FALL · REVIEW", 0.0)
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "narrative_summary": self.latest_narrative,
            "confidence": confidence,
            "snapshot_base64": snapshot_b64,
        }
        provider_count = int(webhook_configured) + int(twilio_configured)
        accepted = 0

        if webhook_configured:
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    response = await client.post(
                        self.settings.alert_webhook_url,
                        json=payload,
                    )
                    response.raise_for_status()
                accepted += 1
                logger.info("Webhook provider accepted the alert request.")
            except Exception as exc:
                logger.error("Webhook alert request failed (%s).", type(exc).__name__)

        if twilio_configured:
            try:
                twilio_url = (
                    f"https://api.twilio.com/2010-04-01/Accounts/"
                    f"{self.settings.twilio_account_sid}/Messages.json"
                )
                body = (
                    f"FALL ALERT ({confidence:.1f}%): "
                    f"{self.latest_narrative or 'Possible fall detected.'}"
                )
                async with httpx.AsyncClient(timeout=10.0) as client:
                    response = await client.post(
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
                    response.raise_for_status()
                accepted += 1
                logger.info("Twilio accepted the SMS request.")
            except Exception as exc:
                logger.error("Twilio alert request failed (%s).", type(exc).__name__)

        status = (
            "ACCEPTED_BY_PROVIDER"
            if accepted == provider_count
            else "PARTIAL_ACCEPTED"
            if accepted > 0
            else "FAILED"
        )
        await self._emit_event(
            EscalationEvent(
                state=STATE_DISPATCHED,
                alert_active=True,
                dispatch_status=status,
            )
        )
