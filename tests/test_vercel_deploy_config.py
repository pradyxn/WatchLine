import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class VercelDeploymentConfigTests(unittest.TestCase):
    def test_fastapi_entrypoint_exists(self):
        entrypoint = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("from backend.main import app", entrypoint)

    def test_vercel_function_configuration(self):
        config = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
        self.assertTrue(config["fluid"])
        function = config["functions"]["app.py"]
        self.assertEqual(function["maxDuration"], 300)
        self.assertIn("static/**", function["includeFiles"])
        self.assertIn("models/pose_landmarker_lite.task", function["includeFiles"])

    def test_headless_opencv_override_is_present(self):
        overrides = (ROOT / "vercel-overrides.txt").read_text(encoding="utf-8")
        self.assertIn("opencv-contrib-python", overrides)
        self.assertTrue((ROOT / "scripts" / "install-vercel.sh").is_file())

    def test_supported_vercel_python_version_is_pinned(self):
        self.assertEqual(
            (ROOT / ".python-version").read_text(encoding="utf-8").strip(),
            "3.12",
        )


if __name__ == "__main__":
    unittest.main()
