"""Pydantic message schemas for the WebSocket protocol.

Only structured pose data crosses the network. Raw camera frames are never
accepted by the backend.
"""

from __future__ import annotations

import math
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.landmarks import LANDMARK_COUNT


class LandmarkPoint(BaseModel):
    model_config = ConfigDict(extra="ignore")

    x: float = Field(ge=-2.0, le=3.0)
    y: float = Field(ge=-2.0, le=3.0)
    z: float = Field(default=0.0, ge=-10.0, le=10.0)
    visibility: float = Field(default=0.0, ge=0.0, le=1.0)
    presence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("x", "y", "z", "visibility", "presence")
    @classmethod
    def must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("landmark values must be finite")
        return value


class PoseFrameMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["pose_frame"]
    landmarks: List[LandmarkPoint] = Field(default_factory=list)
    world_landmarks: Optional[List[LandmarkPoint]] = None
    frame_width: Optional[int] = Field(default=None, ge=0, le=10000)
    frame_height: Optional[int] = Field(default=None, ge=0, le=10000)
    inference_ms: Optional[float] = Field(default=None, ge=0, le=60000)
    t_client_ms: Optional[float] = None

    @field_validator("landmarks")
    @classmethod
    def validate_landmark_count(cls, value: List[LandmarkPoint]) -> List[LandmarkPoint]:
        if value and len(value) != LANDMARK_COUNT:
            raise ValueError(
                f"landmarks must contain {LANDMARK_COUNT} points or be empty"
            )
        return value

    @field_validator("world_landmarks")
    @classmethod
    def validate_world_landmark_count(
        cls, value: Optional[List[LandmarkPoint]]
    ) -> Optional[List[LandmarkPoint]]:
        if value is not None and value and len(value) != LANDMARK_COUNT:
            raise ValueError(
                f"world_landmarks must contain {LANDMARK_COUNT} points or be empty"
            )
        return value


class VoiceResultMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["voice_result"]
    transcript: str = Field(default="", max_length=500)
    is_final: bool = True


class ManualResponseMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["manual_response"]
    transcript: str = Field(default="", max_length=500)


class PrivacyModeMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["set_privacy_mode"]
    mode: Literal["LOCAL_ONLY", "CLOUD_ASSISTED"]
    action_id: Optional[str] = Field(default=None, max_length=64)


class SessionStartMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["session_start"]
    session_id: Optional[str] = Field(default=None, min_length=8, max_length=64)


class SessionResumeMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["session_resume"]
    session_id: str = Field(min_length=8, max_length=64)
    last_seq: int = Field(default=0, ge=0, le=1_000_000_000)
    snapshot: Optional[dict] = None


class SessionStopMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["session_stop"]
    action_id: Optional[str] = Field(default=None, max_length=64)


class ResetMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["reset"]
    action_id: Optional[str] = Field(default=None, max_length=64)


class SimulateFallMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["simulate_fall"]
    action_id: Optional[str] = Field(default=None, max_length=64)


class VoiceTimeoutMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["voice_timeout"]


class ClientDiagnosticsMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["client_diagnostics"]
    browser: Optional[str] = None
    speech_recognition_supported: Optional[bool] = None
    speech_synthesis_supported: Optional[bool] = None
    microphone_permission: Optional[str] = None
    tts_status: Optional[str] = None
    stt_status: Optional[str] = None
    tts_finished_at_ms: Optional[float] = None
    stt_started_at_ms: Optional[float] = None
    stt_start_delay_ms: Optional[float] = None
    last_transcript: Optional[str] = None
    last_recognition_error: Optional[str] = None
    camera_width: Optional[int] = None
    camera_height: Optional[int] = None
    pose_model_status: Optional[str] = None
    pose_delegate: Optional[str] = None
    inference_ms: Optional[float] = None
    inference_fps: Optional[float] = None
    landmark_count: Optional[int] = None
