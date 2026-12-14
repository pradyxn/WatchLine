"""Validated browser-held session snapshots for WebSocket reconnects.

Vercel can end a WebSocket when the function reaches its maximum duration. The
server keeps no durable session store, so the browser holds the last snapshot
and sends it back on reconnect. Every field is validated and bounded here
before it can change server state.
"""

from __future__ import annotations

import math
import re
import time
from typing import Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.activity import ACTIVITY_LABELS, normalize_scores

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

EscalationState = Literal[
    "MONITORING",
    "FALL_REVIEW",
    "VOICE_CHECK_1",
    "VOICE_ESCALATION",
    "DISPATCHED",
    "RECOVERED",
]

DISPATCH_STATUSES = {
    "NOT_ATTEMPTED",
    "PENDING",
    "SIMULATION",
    "SIMULATION_SUPPRESSED",
    "NOT_CONFIGURED",
    "ACCEPTED_BY_PROVIDER",
    "PARTIAL_ACCEPTANCE",
    "FAILED",
}


class SessionSnapshot(BaseModel):
    """Bounded, validated state that the browser may restore after a reconnect."""

    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(min_length=8, max_length=64)
    last_seq: int = Field(default=0, ge=0, le=1_000_000_000)
    privacy_mode: Literal["LOCAL_ONLY", "CLOUD_ASSISTED"] = "LOCAL_ONLY"
    escalation_state: EscalationState = "MONITORING"
    consecutive_fall_count: int = Field(default=0, ge=0, le=100)
    countdown_remaining: Optional[int] = Field(default=None, ge=0, le=15)
    simulation_mode: bool = False
    latest_scores: Dict[str, float] = Field(default_factory=dict)
    latest_narrative: str = Field(default="", max_length=500)
    samples_received: int = Field(default=0, ge=0, le=10_000_000)
    elapsed_sec: int = Field(default=0, ge=0, le=86_400)
    dismissed_cooldown_remaining: float = Field(default=0.0, ge=0.0, le=60.0)
    dispatch_status: str = "NOT_ATTEMPTED"
    dispatch_target: Optional[Literal["emergency", "family"]] = None
    saved_at: float = Field(default_factory=time.time)

    @field_validator("session_id")
    @classmethod
    def valid_session_id(cls, value: str) -> str:
        if not SESSION_ID_RE.match(value):
            raise ValueError("session_id must be 8-64 URL-safe characters")
        return value

    @field_validator("latest_scores")
    @classmethod
    def valid_scores(cls, value: Dict[str, float]) -> Dict[str, float]:
        if not value:
            return {}
        cleaned: Dict[str, float] = {}
        for label in ACTIVITY_LABELS:
            number = value.get(label, 0.0)
            try:
                number = float(number)
            except (TypeError, ValueError):
                raise ValueError(f"score for {label} must be numeric")
            if not math.isfinite(number) or number < 0.0 or number > 100.0:
                raise ValueError(f"score for {label} must be finite and 0-100")
            cleaned[label] = number
        return normalize_scores(cleaned)

    @field_validator("dispatch_status")
    @classmethod
    def valid_dispatch_status(cls, value: str) -> str:
        return value if value in DISPATCH_STATUSES else "NOT_ATTEMPTED"

    @model_validator(mode="after")
    def countdown_matches_state(self) -> "SessionSnapshot":
        if self.escalation_state != "VOICE_ESCALATION":
            self.countdown_remaining = None
        return self


def validate_snapshot(
    raw: object,
    max_age_sec: float = 600.0,
    now: Optional[float] = None,
) -> SessionSnapshot:
    """Validate an untrusted snapshot from the browser.

    Raises ValueError when the payload is malformed, too old, or from the
    future. The caller answers with an explicit session-expired message.
    """
    if not isinstance(raw, dict):
        raise ValueError("snapshot must be an object")
    snapshot = SessionSnapshot.model_validate(raw)
    reference = now if now is not None else time.time()
    age = reference - float(snapshot.saved_at)
    if age < -30.0:
        raise ValueError("snapshot timestamp is in the future")
    if age > max_age_sec:
        raise ValueError("snapshot is too old")
    return snapshot


__all__ = ["SessionSnapshot", "validate_snapshot", "DISPATCH_STATUSES"]
