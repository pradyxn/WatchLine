from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

PrivacyMode = Literal["LOCAL_ONLY", "CLOUD_ASSISTED"]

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

    # Privacy mode. LOCAL_ONLY never sends landmark data to a cloud service.
    privacy_mode: PrivacyMode = "LOCAL_ONLY"

    # Google Gemini API (optional cloud analysis of landmark telemetry).
    gemini_enabled: bool = False
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_input_cost_per_1m: float = 0.75
    gemini_output_cost_per_1m: float = 3.75
    gemini_timeout_sec: float = 30.0
    gemini_max_retries: int = 1
    gemini_free_tier_only: bool = True

    # Free-tier-only provider routing. Paid providers are intentionally excluded.
    ai_provider_order: str = "groq,cloudflare,gemini"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    groq_free_tier_only: bool = False
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_model: str = "@cf/google/gemma-4-26b-a4b-it"
    cloudflare_free_tier_only: bool = False

    # MediaPipe PoseLandmarker model (served to the browser, verified at startup).
    models_dir: Path = Path("models")
    pose_model_filename: str = "pose_landmarker_lite.task"
    pose_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )

    # Session resume. A browser-held snapshot older than this is rejected.
    session_snapshot_max_age_sec: float = 600.0
    session_snapshot_max_bytes: int = 16_384

    # Alerting & Notifications (Optional).
    alert_webhook_url: Optional[str] = None
    twilio_account_sid: Optional[str] = None
    twilio_auth_token: Optional[str] = None
    twilio_from_number: Optional[str] = None
    twilio_to_number: Optional[str] = None

    # Server.
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def gemini_key_configured(self) -> bool:
        return is_real_gemini_key(self.gemini_api_key)

    @property
    def gemini_ready(self) -> bool:
        return bool(self.gemini_enabled and self.gemini_key_configured)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
