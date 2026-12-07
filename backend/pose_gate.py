from __future__ import annotations

import logging
import math
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Tuple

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

# Core MediaPipe Pose landmark indices
NOSE_IDX = 0
LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
LEFT_HIP_IDX = 23
RIGHT_HIP_IDX = 24
LEFT_ANKLE_IDX = 27
RIGHT_ANKLE_IDX = 28

CORE_LANDMARK_INDICES = (
    NOSE_IDX,
    LEFT_SHOULDER_IDX,
    RIGHT_SHOULDER_IDX,
    LEFT_HIP_IDX,
    RIGHT_HIP_IDX,
    LEFT_ANKLE_IDX,
    RIGHT_ANKLE_IDX,
)

# Stage 1 trigger labels
TRIGGER_SOMEONE_ENTERED = "SOMEONE ENTERED"
TRIGGER_MOVEMENT = "MOVEMENT / POSTURE CHANGE"
TRIGGER_HEARTBEAT = "HEARTBEAT CHECK"
TRIGGER_NO_CHANGE = "NO CLEAR CHANGE"

TRIGGER_PRIORITY = {
    TRIGGER_MOVEMENT: 3,
    TRIGGER_SOMEONE_ENTERED: 2,
    TRIGGER_HEARTBEAT: 1,
    TRIGGER_NO_CHANGE: 0,
}


@dataclass
class PoseMetrics:
    person_present: bool
    visible_core_count: int
    shoulder_mid_y: Optional[float]
    hip_mid_y: Optional[float]
    centroid_x: Optional[float]
    centroid_y: Optional[float]
    torso_angle_deg: Optional[float]
    bbox_aspect_ratio: Optional[float]
    hip_vy: float
    pose_count: int = 0
    frame_width: int = 0
    frame_height: int = 0


@dataclass
class BufferedFrame:
    frame_index: int
    t_mono: float
    jpeg_bytes: bytes
    bgr_image: np.ndarray
    metrics: PoseMetrics


@dataclass
class Stage1Result:
    trigger_label: str
    stage1_ms: int
    metrics: PoseMetrics
    bypass_cooldown: bool
    should_call_vlm: bool
    footer_text: str


def ensure_pose_model(models_dir: Path, filename: str, url: str) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / filename
    if not model_path.exists() or model_path.stat().st_size == 0:
        logger.info("Downloading MediaPipe PoseLandmarker model to %s...", model_path)
        urllib.request.urlretrieve(url, str(model_path))
        logger.info("Downloaded PoseLandmarker model (%d bytes).", model_path.stat().st_size)
    return model_path


class PoseGate:
    """Stage 1 local fast motion & pose gate using MediaPipe PoseLandmarker."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        buffer_maxlen: int = 60,
        landmarker: Optional[object] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.buffer: Deque[BufferedFrame] = deque(maxlen=buffer_maxlen)
        self.total_frames: int = 0

        self._prev_person_present: bool = False
        self._prev_hip_mid_y: Optional[float] = None
        self._prev_torso_angle_deg: Optional[float] = None
        self._prev_bbox_aspect_ratio: Optional[float] = None
        self._prev_centroid: Optional[Tuple[float, float]] = None
        self._prev_t_mono: Optional[float] = None

        self._landmarker = landmarker
        if self._landmarker is None and model_path is not None:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = mp_vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    def reset(self) -> None:
        with self._lock:
            self.buffer.clear()
            self.total_frames = 0
            self._prev_person_present = False
            self._prev_hip_mid_y = None
            self._prev_torso_angle_deg = None
            self._prev_bbox_aspect_ratio = None
            self._prev_centroid = None
            self._prev_t_mono = None

    def close(self) -> None:
        close_landmarker = getattr(self._landmarker, "close", None)
        if close_landmarker is not None:
            close_landmarker()
        self._landmarker = None

    @property
    def initialized(self) -> bool:
        return self._landmarker is not None

    def get_buffer_snapshot(self) -> list[BufferedFrame]:
        with self._lock:
            return list(self.buffer)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            if not self.buffer:
                return None
            return self.buffer[-1].jpeg_bytes

    def _detect_landmarks(self, rgb_image: np.ndarray):
        if self._landmarker is None:
            raise RuntimeError("MediaPipe PoseLandmarker is not initialized")
        import mediapipe as mp

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_image),
        )
        result = self._landmarker.detect(mp_image)
        poses = result.pose_landmarks if result and result.pose_landmarks else []
        return (poses[0] if poses else []), len(poses)

    def process_frame(
        self,
        jpeg_bytes: bytes,
        last_vlm_t_mono: Optional[float],
        escalation_active: bool = False,
        t_mono: Optional[float] = None,
    ) -> Stage1Result:
        t_start = time.monotonic()
        now_mono = t_mono if t_mono is not None else t_start

        np_arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr_image is None:
            raise ValueError("Failed to decode JPEG frame")
        if bgr_image.ndim != 3 or bgr_image.shape[2] != 3 or bgr_image.dtype != np.uint8:
            raise ValueError("Decoded frame must be a 3-channel uint8 image")

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        frame_height, frame_width = bgr_image.shape[:2]
        landmarks, pose_count = self._detect_landmarks(rgb_image)

        metrics = self._compute_metrics(
            landmarks,
            now_mono,
            pose_count=pose_count,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        with self._lock:
            self.total_frames += 1
            frame_idx = self.total_frames
            self.buffer.append(
                BufferedFrame(
                    frame_index=frame_idx,
                    t_mono=now_mono,
                    jpeg_bytes=jpeg_bytes,
                    bgr_image=bgr_image,
                    metrics=metrics,
                )
            )

            trigger_label, bypass_cooldown = self._classify_trigger(
                metrics=metrics,
                now_mono=now_mono,
                last_vlm_t_mono=last_vlm_t_mono,
            )

            # Update previous state
            self._prev_person_present = metrics.person_present
            if metrics.person_present:
                self._prev_hip_mid_y = metrics.hip_mid_y
                self._prev_torso_angle_deg = metrics.torso_angle_deg
                self._prev_bbox_aspect_ratio = metrics.bbox_aspect_ratio
                if metrics.centroid_x is not None and metrics.centroid_y is not None:
                    self._prev_centroid = (metrics.centroid_x, metrics.centroid_y)
            else:
                self._prev_hip_mid_y = None
                self._prev_torso_angle_deg = None
                self._prev_bbox_aspect_ratio = None
                self._prev_centroid = None
            self._prev_t_mono = now_mono

        stage1_ms = max(1, int(round((time.monotonic() - t_start) * 1000)))
        should_call_vlm = trigger_label != TRIGGER_NO_CHANGE or escalation_active
        footer_text = f"{trigger_label} / {stage1_ms} MS"

        return Stage1Result(
            trigger_label=trigger_label,
            stage1_ms=stage1_ms,
            metrics=metrics,
            bypass_cooldown=bypass_cooldown,
            should_call_vlm=should_call_vlm,
            footer_text=footer_text,
        )

    def _compute_metrics(
        self,
        landmarks,
        now_mono: float,
        pose_count: int = 0,
        frame_width: int = 0,
        frame_height: int = 0,
    ) -> PoseMetrics:
        if not landmarks:
            return PoseMetrics(
                person_present=False,
                visible_core_count=0,
                shoulder_mid_y=None,
                hip_mid_y=None,
                centroid_x=None,
                centroid_y=None,
                torso_angle_deg=None,
                bbox_aspect_ratio=None,
                hip_vy=0.0,
                pose_count=pose_count,
                frame_width=frame_width,
                frame_height=frame_height,
            )

        visible_core = [
            landmarks[i]
            for i in CORE_LANDMARK_INDICES
            if i < len(landmarks) and getattr(landmarks[i], "visibility", 0.0) > 0.5
        ]
        visible_core_count = len(visible_core)
        # A webcam crop may contain only the face and both shoulders.
        person_present = visible_core_count >= 3

        if not person_present:
            return PoseMetrics(
                person_present=False,
                visible_core_count=visible_core_count,
                shoulder_mid_y=None,
                hip_mid_y=None,
                centroid_x=None,
                centroid_y=None,
                torso_angle_deg=None,
                bbox_aspect_ratio=None,
                hip_vy=0.0,
                pose_count=pose_count,
                frame_width=frame_width,
                frame_height=frame_height,
            )

        def visible(index: int) -> bool:
            return (
                index < len(landmarks)
                and getattr(landmarks[index], "visibility", 0.0) > 0.5
            )

        shoulder_mid_x: Optional[float] = None
        shoulder_mid_y: Optional[float] = None
        hip_mid_x: Optional[float] = None
        hip_mid_y: Optional[float] = None
        if visible(LEFT_SHOULDER_IDX) and visible(RIGHT_SHOULDER_IDX):
            ls = landmarks[LEFT_SHOULDER_IDX]
            rs = landmarks[RIGHT_SHOULDER_IDX]
            shoulder_mid_x = (ls.x + rs.x) / 2.0
            shoulder_mid_y = (ls.y + rs.y) / 2.0
        if visible(LEFT_HIP_IDX) and visible(RIGHT_HIP_IDX):
            lh = landmarks[LEFT_HIP_IDX]
            rh = landmarks[RIGHT_HIP_IDX]
            hip_mid_x = (lh.x + rh.x) / 2.0
            hip_mid_y = (lh.y + rh.y) / 2.0

        # Torso angle relative to vertical axis (0 deg = upright, 90 deg = horizontal)
        if (
            shoulder_mid_x is not None
            and shoulder_mid_y is not None
            and hip_mid_x is not None
            and hip_mid_y is not None
        ):
            vx = hip_mid_x - shoulder_mid_x
            vy = hip_mid_y - shoulder_mid_y
            norm = math.hypot(vx, vy)
            if norm > 1e-6:
                cos_theta = max(-1.0, min(1.0, vy / norm))
                torso_angle_deg = math.degrees(math.acos(cos_theta))
            else:
                torso_angle_deg = 0.0
        else:
            torso_angle_deg = None

        # Bounding box over visible landmarks (fallback to core if needed)
        visible_all = [
            lm for lm in landmarks if getattr(lm, "visibility", 0.0) > 0.5
        ]
        pts = visible_all if len(visible_all) >= 4 else visible_core
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        bbox_width = max(xs) - min(xs)
        bbox_height = max(ys) - min(ys)
        bbox_aspect_ratio = bbox_height / max(bbox_width, 0.01)

        centroid_x = sum(xs) / len(xs)
        centroid_y = sum(ys) / len(ys)

        hip_vy = 0.0
        if (
            hip_mid_y is not None
            and self._prev_hip_mid_y is not None
            and self._prev_t_mono is not None
        ):
            dt = max(now_mono - self._prev_t_mono, 0.01)
            hip_vy = (hip_mid_y - self._prev_hip_mid_y) / dt

        return PoseMetrics(
            person_present=True,
            visible_core_count=visible_core_count,
            shoulder_mid_y=shoulder_mid_y,
            hip_mid_y=hip_mid_y,
            centroid_x=centroid_x,
            centroid_y=centroid_y,
            torso_angle_deg=torso_angle_deg,
            bbox_aspect_ratio=bbox_aspect_ratio,
            hip_vy=hip_vy,
            pose_count=pose_count,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    def _classify_trigger(
        self,
        metrics: PoseMetrics,
        now_mono: float,
        last_vlm_t_mono: Optional[float],
    ) -> Tuple[str, bool]:
        bypass_cooldown = False

        if not self._prev_person_present and metrics.person_present:
            return TRIGGER_SOMEONE_ENTERED, False

        if metrics.person_present:
            rapid_torso_transition = (
                metrics.torso_angle_deg is not None
                and metrics.torso_angle_deg > 60.0
                and (
                    self._prev_torso_angle_deg is None
                    or self._prev_torso_angle_deg <= 60.0
                )
            )
            if metrics.hip_vy > 0.55 or rapid_torso_transition:
                bypass_cooldown = True

            movement_detected = False
            if metrics.hip_vy > 0.35:
                movement_detected = True
            elif (
                metrics.torso_angle_deg is not None
                and self._prev_torso_angle_deg is not None
                and abs(metrics.torso_angle_deg - self._prev_torso_angle_deg) > 22.0
            ):
                movement_detected = True
            elif (
                metrics.torso_angle_deg is not None
                and metrics.torso_angle_deg > 52.0
                and (
                    self._prev_torso_angle_deg is None
                    or self._prev_torso_angle_deg <= 52.0
                )
            ) or (
                metrics.bbox_aspect_ratio is not None
                and metrics.bbox_aspect_ratio < 0.85
                and (
                    self._prev_bbox_aspect_ratio is None
                    or self._prev_bbox_aspect_ratio >= 0.85
                )
            ):
                movement_detected = True
            elif (
                metrics.centroid_x is not None
                and metrics.centroid_y is not None
                and self._prev_centroid is not None
            ):
                dx = metrics.centroid_x - self._prev_centroid[0]
                dy = metrics.centroid_y - self._prev_centroid[1]
                if math.hypot(dx, dy) > 0.06:
                    movement_detected = True

            if movement_detected:
                return TRIGGER_MOVEMENT, bypass_cooldown

        # Heartbeat check
        heartbeat_interval = 10.0 if metrics.person_present else 20.0
        if last_vlm_t_mono is None or (now_mono - last_vlm_t_mono) >= heartbeat_interval:
            return TRIGGER_HEARTBEAT, False

        return TRIGGER_NO_CHANGE, False
