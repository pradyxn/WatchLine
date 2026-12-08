from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


PLACEHOLDER_GEMINI_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "placeholder",
    "changeme",
    "none",
}


def is_real_gemini_key(value: Optional[str]) -> bool:
    """Return false for empty and common example/template API-key values."""
    normalized = (value or "").strip()
    return bool(normalized) and normalized.lower() not in PLACEHOLDER_GEMINI_KEYS


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Video source: "browser" (default webcam), an OpenCV camera index, or RTSP URL.
    video_source: str = "browser"

    # Optional Gemini analysis. Disabled until a real key is deliberately configured.
    gemini_enabled: bool = False
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_input_cost_per_1m: float = 0.75
    gemini_output_cost_per_1m: float = 3.75

    # Free-tier-only multimodal provider routing. Paid providers are intentionally excluded.
    ai_provider_order: str = "groq,cloudflare,gemini"
    groq_api_key: str = ""
    groq_free_tier_only: bool = False
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_free_tier_only: bool = False
    gemini_free_tier_only: bool = True

    # MediaPipe PoseLandmarker model.
    models_dir: Path = Path("models")
    pose_model_filename: str = "pose_landmarker_lite.task"
    pose_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )

    # Alerting & Notifications (Optional).
    alert_webhook_url: Optional[str] = None
    twilio_account_sid: Optional[str] = None
    twilio_auth_token: Optional[str] = None
    twilio_from_number: Optional[str] = None
    twilio_to_number: Optional[str] = None

    # Local-only server by default.
    host: str = "127.0.0.1"
    port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
