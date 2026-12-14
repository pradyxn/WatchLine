from __future__ import annotations

import base64
import binascii

import cv2
import numpy as np

MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_BASE64_CHARS = 4 * ((MAX_FRAME_BYTES + 2) // 3)
MAX_FRAME_SIDE = 8192
MAX_FRAME_PIXELS = 16_000_000


def decode_jpeg_base64(value: object) -> bytes:
    """Decode a bounded base64 JPEG payload without allowing unbounded allocation."""
    if not isinstance(value, str):
        raise ValueError("Frame payload must be a base64 string.")
    encoded = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
    if not encoded:
        raise ValueError("Frame payload is empty.")
    if len(encoded) > MAX_BASE64_CHARS:
        raise ValueError("Frame payload exceeds the 4 MiB limit.")
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Frame payload is not valid base64.") from exc
    if not decoded:
        raise ValueError("Frame payload is empty.")
    if len(decoded) > MAX_FRAME_BYTES:
        raise ValueError("Decoded frame exceeds the 4 MiB limit.")
    if not decoded.startswith(b"\xff\xd8"):
        raise ValueError("Frame payload is not a JPEG image.")
    return decoded


def letterbox_bgr_frame(
    frame: np.ndarray,
    target_width: int = 640,
    target_height: int = 360,
) -> np.ndarray:
    """Fit a BGR frame within a target canvas, preserving aspect ratio and padding black."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Frame must be a three-channel BGR image.")
    if frame.dtype != np.uint8:
        raise ValueError("Frame must use uint8 pixels.")
    source_height, source_width = frame.shape[:2]
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Target dimensions must be positive.")

    scale = min(target_width / source_width, target_height / source_height)
    width = max(1, min(target_width, round(source_width * scale)))
    height = max(1, min(target_height, round(source_height * scale)))
    resized = cv2.resize(
        frame,
        (width, height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    x = (target_width - width) // 2
    y = (target_height - height) // 2
    canvas[y : y + height, x : x + width] = resized
    return canvas
