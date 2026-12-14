import base64
import unittest

import cv2
import numpy as np

from backend.frame_utils import (
    MAX_FRAME_BYTES,
    decode_jpeg_base64,
    letterbox_bgr_frame,
)


class FrameUtilityTests(unittest.TestCase):
    def test_portrait_frame_is_letterboxed_without_stretching(self):
        source = np.full((480, 360, 3), 200, dtype=np.uint8)
        result = letterbox_bgr_frame(source)
        self.assertEqual(result.shape, (360, 640, 3))
        self.assertTrue(np.all(result[:, :185] == 0))
        self.assertTrue(np.all(result[:, 455:] == 0))
        self.assertTrue(np.all(result[:, 185:455] == 200))

    def test_landscape_frame_preserves_aspect_inside_target(self):
        source = np.full((360, 640, 3), 100, dtype=np.uint8)
        result = letterbox_bgr_frame(source)
        np.testing.assert_array_equal(result, source)

    def test_base64_jpeg_decoder_accepts_data_url_and_rejects_invalid_input(self):
        ok, encoded = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
        self.assertTrue(ok)
        jpeg = encoded.tobytes()
        self.assertEqual(decode_jpeg_base64(base64.b64encode(jpeg).decode()), jpeg)
        self.assertEqual(
            decode_jpeg_base64("data:image/jpeg;base64," + base64.b64encode(jpeg).decode()),
            jpeg,
        )
        with self.assertRaisesRegex(ValueError, "valid base64"):
            decode_jpeg_base64("not base64!")
        with self.assertRaisesRegex(ValueError, "JPEG"):
            decode_jpeg_base64(base64.b64encode(b"not jpeg").decode())
        with self.assertRaisesRegex(ValueError, "4 MiB"):
            decode_jpeg_base64("A" * (4 * ((MAX_FRAME_BYTES + 2) // 3) + 4))

    def test_invalid_frame_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "three-channel"):
            letterbox_bgr_frame(np.zeros((20, 20), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
