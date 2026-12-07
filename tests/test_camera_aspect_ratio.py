import unittest

import numpy as np

from backend.pose_gate import fit_frame_letterbox


class FrameAspectRatioTests(unittest.TestCase):
    def test_portrait_frame_is_contained_with_horizontal_padding(self):
        source = np.full((1478, 1080, 3), 255, dtype=np.uint8)
        original = source.copy()
        result = fit_frame_letterbox(source, 640, 360)

        self.assertEqual(result.shape, (360, 640, 3))
        # 1080:1478 scales to 263:360; remaining canvas is black padding.
        self.assertTrue(np.all(result[:, :188] == 0))
        self.assertTrue(np.all(result[:, 451:] == 0))
        self.assertTrue(np.all(result[:, 188:451] == 255))
        np.testing.assert_array_equal(source, original)

    def test_16_by_9_frame_fills_the_target_without_padding(self):
        source = np.full((720, 1280, 3), 123, dtype=np.uint8)
        result = fit_frame_letterbox(source, 640, 360)
        self.assertEqual(result.shape, (360, 640, 3))
        self.assertTrue(np.all(result == 123))

    def test_4_by_3_frame_is_letterboxed_without_vertical_crop(self):
        source = np.full((480, 640, 3), 200, dtype=np.uint8)
        result = fit_frame_letterbox(source, 640, 360)
        self.assertTrue(np.all(result[:, :80] == 0))
        self.assertTrue(np.all(result[:, 80:560] == 200))
        self.assertTrue(np.all(result[:, 560:] == 0))

    def test_invalid_target_dimensions_are_rejected(self):
        source = np.zeros((10, 10, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "positive"):
            fit_frame_letterbox(source, 0, 360)


if __name__ == "__main__":
    unittest.main()
