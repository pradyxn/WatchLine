from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Video Source ("browser" or integer camera index like "0" or RTSP URL)
    video_source: str = "browser"

    # Google Gemini API
    gemini_enabled: bool = True
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_input_cost_per_1m: float = 0.75
    gemini_output_cost_per_1m: float = 3.75

    @property
    def gemini_key_configured(self) -> bool:
        """Return false for blank/example keys without inspecting or logging their value."""
        key = (self.gemini_api_key or "").strip()
        if not key:
            return False
        normalized = key.casefold()
        placeholders = {
            "your_gemini_api_key_here",
            "your_api_key",
            "replace_me",
            "changeme",
            "placeholder",
            "none",
            "null",
        }
        return normalized not in placeholders and not any(
            marker in normalized
            for marker in ("your_gemini_api_key", "paste_your_key", "replace_with")
        )

    @property
    def gemini_ready(self) -> bool:
        return bool(self.gemini_enabled and self.gemini_key_configured)

    # MediaPipe PoseLandmarker model
    models_dir: Path = Path("models")
    pose_model_filename: str = "pose_landmarker_lite.task"
    pose_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )

    # Alerting & Notifications (Optional)
    alert_webhook_url: Optional[str] = None
    twilio_account_sid: Optional[str] = None
    twilio_auth_token: Optional[str] = None
    twilio_from_number: Optional[str] = None
    twilio_to_number: Optional[str] = None

    # Server
    host: str = "0.0.0.0"
    port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
