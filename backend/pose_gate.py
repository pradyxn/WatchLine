"""Model asset handling and frame geometry helpers.

BlazePose inference runs in the browser. The backend only verifies that the
model asset is present and loadable, so a broken deployment is reported at
startup instead of failing silently in the browser.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def fit_frame_letterbox(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """Resize a BGR frame into a fixed canvas without cropping or distorting it."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a three-channel BGR image")
    if target_width <= 0 or target_height <= 0:
        raise ValueError("target dimensions must be positive")
    source_height, source_width = frame.shape[:2]
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source frame dimensions must be positive")

    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, min(target_width, int(round(source_width * scale))))
    resized_height = max(1, min(target_height, int(round(source_height * scale))))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_height, target_width, 3), dtype=frame.dtype)
    offset_x = (target_width - resized_width) // 2
    offset_y = (target_height - resized_height) // 2
    canvas[offset_y:offset_y + resized_height, offset_x:offset_x + resized_width] = resized
    return canvas


def ensure_pose_model(models_dir: Path, filename: str, url: str) -> Path:
    """Return the local model path, downloading it once when it is missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / filename
    if not model_path.exists() or model_path.stat().st_size == 0:
        logger.info("Downloading MediaPipe PoseLandmarker model to %s", model_path)
        urllib.request.urlretrieve(url, str(model_path))
        logger.info("Downloaded PoseLandmarker model (%d bytes)", model_path.stat().st_size)
    return model_path


def preflight_pose_model(model_path: Optional[Path]) -> bool:
    """Load and close a PoseLandmarker once to prove the asset is usable."""
    if model_path is None or not Path(model_path).is_file():
        raise FileNotFoundError("PoseLandmarker model asset is missing")

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
    )
    landmarker = mp_vision.PoseLandmarker.create_from_options(options)
    try:
        return True
    finally:
        landmarker.close()
