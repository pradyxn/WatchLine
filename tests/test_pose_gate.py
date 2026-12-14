import tempfile
import unittest
from pathlib import Path

from backend.pose_gate import ensure_pose_model, preflight_pose_model

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_lite.task"


class PoseModelAssetTests(unittest.TestCase):
    def test_ensure_pose_model_keeps_an_existing_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            models_dir = Path(directory)
            target = models_dir / "pose_landmarker_lite.task"
            target.write_bytes(b"existing-model-bytes")

            resolved = ensure_pose_model(models_dir, target.name, "https://example.invalid/no")

            self.assertEqual(resolved, target)
            self.assertEqual(target.read_bytes(), b"existing-model-bytes")

    def test_missing_model_asset_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            preflight_pose_model(None)
        with self.assertRaises(FileNotFoundError):
            preflight_pose_model(Path("/nonexistent/pose_landmarker_lite.task"))

    def test_bundled_model_initializes_with_the_tasks_api(self):
        self.assertTrue(MODEL_PATH.is_file(), "bundled PoseLandmarker model is missing")
        self.assertTrue(preflight_pose_model(MODEL_PATH))


if __name__ == "__main__":
    unittest.main()
