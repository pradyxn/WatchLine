import unittest
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

from backend.pose_gate import PoseGate, PoseMetrics, TRIGGER_HEARTBEAT, TRIGGER_NO_CHANGE


class FixedLandmarker:
    def __init__(self, landmarks):
        self.landmarks = landmarks
        self.last_image = None

    def detect(self, image):
        self.last_image = image
        poses = [self.landmarks] if self.landmarks else []
        return SimpleNamespace(pose_landmarks=poses)


def encode_frame(bgr):
    ok, encoded = cv2.imencode(".jpg", bgr)
    if not ok:
        raise AssertionError("Failed to encode test frame")
    return encoded.tobytes()


class PoseGateTests(unittest.TestCase):
    def test_detects_person_from_visible_head_and_shoulders(self):
        landmarks = [
            SimpleNamespace(x=0.5, y=0.5, visibility=0.0) for _ in range(33)
        ]
        landmarks[0] = SimpleNamespace(x=0.5, y=0.2, visibility=0.9)
        landmarks[11] = SimpleNamespace(x=0.4, y=0.35, visibility=0.9)
        landmarks[12] = SimpleNamespace(x=0.6, y=0.35, visibility=0.9)
        detector = FixedLandmarker(landmarks)
        gate = PoseGate(landmarker=detector)

        result = gate.process_frame(
            encode_frame(np.zeros((360, 640, 3), dtype=np.uint8)),
            last_trigger_t_mono=None,
            t_mono=1.0,
        )

        self.assertTrue(result.metrics.person_present)
        self.assertEqual(result.metrics.visible_core_count, 3)
        self.assertEqual(result.metrics.pose_count, 1)
        self.assertEqual((result.metrics.frame_width, result.metrics.frame_height), (640, 360))
        self.assertIsNone(result.metrics.hip_mid_y)
        self.assertIsNone(result.metrics.torso_angle_deg)
        self.assertEqual(detector.last_image.image_format, mp.ImageFormat.SRGB)
        self.assertEqual(detector.last_image.numpy_view().shape, (360, 640, 3))

    def test_static_low_bounding_box_is_not_retriggered_as_movement(self):
        gate = PoseGate(landmarker=FixedLandmarker([]))
        gate._prev_person_present = True
        gate._prev_torso_angle_deg = 70.0
        gate._prev_bbox_aspect_ratio = 0.6
        gate._prev_centroid = (0.5, 0.5)
        metrics = PoseMetrics(
            person_present=True,
            visible_core_count=3,
            shoulder_mid_y=None,
            hip_mid_y=None,
            centroid_x=0.5,
            centroid_y=0.5,
            torso_angle_deg=70.0,
            bbox_aspect_ratio=0.6,
            hip_vy=0.0,
        )

        trigger, bypass = gate._classify_trigger(metrics, 2.0, 1.0)

        self.assertEqual(trigger, TRIGGER_NO_CHANGE)
        self.assertFalse(bypass)

    def test_heartbeat_waits_for_interval_after_last_pose_trigger_attempt(self):
        gate = PoseGate(landmarker=FixedLandmarker([]))
        absent = PoseMetrics(
            person_present=False,
            visible_core_count=0,
            shoulder_mid_y=None,
            hip_mid_y=None,
            centroid_x=None,
            centroid_y=None,
            torso_angle_deg=None,
            bbox_aspect_ratio=None,
            hip_vy=0.0,
        )

        trigger, _ = gate._classify_trigger(
            absent,
            now_mono=19.9,
            last_trigger_t_mono=1.0,
        )
        self.assertEqual(trigger, TRIGGER_NO_CHANGE)

        trigger, _ = gate._classify_trigger(
            absent,
            now_mono=21.1,
            last_trigger_t_mono=1.0,
        )
        self.assertEqual(trigger, TRIGGER_HEARTBEAT)

    def test_visible_person_heartbeat_uses_ten_second_interval(self):
        gate = PoseGate(landmarker=FixedLandmarker([]))
        gate._prev_person_present = True
        gate._prev_centroid = (0.5, 0.5)
        visible = PoseMetrics(
            person_present=True,
            visible_core_count=5,
            shoulder_mid_y=0.3,
            hip_mid_y=0.6,
            centroid_x=0.5,
            centroid_y=0.5,
            torso_angle_deg=0.0,
            bbox_aspect_ratio=1.5,
            hip_vy=0.0,
        )

        trigger, _ = gate._classify_trigger(
            visible,
            now_mono=10.9,
            last_trigger_t_mono=1.0,
        )
        self.assertEqual(trigger, TRIGGER_NO_CHANGE)

        trigger, _ = gate._classify_trigger(
            visible,
            now_mono=11.1,
            last_trigger_t_mono=1.0,
        )
        self.assertEqual(trigger, TRIGGER_HEARTBEAT)

    def test_bgr_frame_is_converted_to_rgb_before_tasks_inference(self):
        detector = FixedLandmarker([])
        gate = PoseGate(landmarker=detector)
        bgr = np.zeros((24, 32, 3), dtype=np.uint8)
        bgr[:, :, 2] = 255

        gate.process_frame(encode_frame(bgr), last_trigger_t_mono=1.0, t_mono=1.0)

        pixel = detector.last_image.numpy_view()[10, 10]
        self.assertGreater(int(pixel[0]), 240)
        self.assertLess(int(pixel[2]), 15)

    def test_buffer_keeps_latest_sixty_decoded_frames(self):
        detector = FixedLandmarker([])
        gate = PoseGate(landmarker=detector)
        jpeg = encode_frame(np.zeros((24, 32, 3), dtype=np.uint8))

        for index in range(61):
            gate.process_frame(
                jpeg,
                last_trigger_t_mono=float(index),
                t_mono=float(index),
            )

        snapshot = gate.get_buffer_snapshot()
        self.assertEqual(len(snapshot), 60)
        self.assertEqual(snapshot[0].frame_index, 2)
        self.assertEqual(gate.total_frames, 61)

    def test_oversized_decoded_frame_is_rejected_before_inference(self):
        detector = FixedLandmarker([])
        gate = PoseGate(landmarker=detector)
        oversized = encode_frame(np.zeros((4100, 4100, 3), dtype=np.uint8))

        with self.assertRaisesRegex(ValueError, "exceed the processing limit"):
            gate.process_frame(oversized, last_trigger_t_mono=None)
        self.assertIsNone(detector.last_image)

    def test_invalid_jpeg_is_reported(self):
        gate = PoseGate(landmarker=FixedLandmarker([]))
        with self.assertRaisesRegex(ValueError, "decode JPEG"):
            gate.process_frame(b"not a jpeg", last_trigger_t_mono=None)


if __name__ == "__main__":
    unittest.main()
