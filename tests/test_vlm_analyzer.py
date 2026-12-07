import unittest
import asyncio

import numpy as np

from backend.pose_gate import BufferedFrame, PoseMetrics
from backend.config import Settings, is_real_gemini_key
from backend.vlm_analyzer import VLMAnalyzer, sample_temporal_frames


def make_buffer(frame_count):
    metrics = PoseMetrics(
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
    return [
        BufferedFrame(
            frame_index=index,
            t_mono=index / 4,
            jpeg_bytes=b"",
            bgr_image=np.full((80, 120, 3), index % 255, dtype=np.uint8),
            metrics=metrics,
        )
        for index in range(frame_count)
    ]


class TemporalSamplerTests(unittest.TestCase):
    def test_short_buffer_selects_eight_unique_frames(self):
        frames = make_buffer(12)
        sampled = sample_temporal_frames(frames)

        self.assertEqual(len(sampled), 8)
        self.assertEqual(sampled[0][0], "-2.8S")
        self.assertEqual(sampled[-1][0], "0.0S")
        self.assertEqual(len({label for label, _ in sampled}), 8)

    def test_full_buffer_uses_fixed_temporal_window_and_preserves_input(self):
        frames = make_buffer(60)
        original_images = [frame.bgr_image.copy() for frame in frames]

        sampled = sample_temporal_frames(frames)

        self.assertEqual(len(sampled), 8)
        self.assertEqual(sampled[0][0], "-14.8S")
        self.assertEqual(sampled[-1][0], "0.0S")
        for frame, original in zip(frames, original_images):
            np.testing.assert_array_equal(frame.bgr_image, original)

    def test_fewer_than_eight_frames_waits_for_more_input(self):
        self.assertEqual(sample_temporal_frames(make_buffer(7)), [])

    def test_placeholder_gemini_key_never_creates_a_client(self):
        settings = Settings(
            gemini_enabled=True,
            gemini_api_key="your_gemini_api_key_here",
        )
        analyzer = VLMAnalyzer(settings)
        self.assertIsNone(analyzer.client)
        self.assertFalse(is_real_gemini_key(settings.gemini_api_key))
        with self.assertRaisesRegex(RuntimeError, "not configured"):
            asyncio.run(analyzer.analyze_buffer(make_buffer(8), "TEST"))


if __name__ == "__main__":
    unittest.main()
