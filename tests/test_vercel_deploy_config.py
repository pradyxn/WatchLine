import json
import tomllib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class VercelDeploymentConfigTests(unittest.TestCase):
    def test_custom_fastapi_entrypoint_is_declared(self):
        with (ROOT / "pyproject.toml").open("rb") as handle:
            config = tomllib.load(handle)
        self.assertEqual(config["tool"]["vercel"]["entrypoint"], "backend.main:app")

    def test_vercel_uses_the_headless_install_script(self):
        config = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
        self.assertEqual(config["installCommand"], "bash scripts/install-vercel.sh")
        script = (ROOT / "scripts" / "install-vercel.sh").read_text(encoding="utf-8")
        self.assertIn("opencv-contrib-python-headless==4.10.0.84", script)
        self.assertIn("mediapipe.tasks", script)
        self.assertTrue((ROOT / "vercel-overrides.txt").is_file())

    def test_supported_vercel_python_version_is_pinned(self):
        self.assertEqual(
            (ROOT / ".python-version").read_text(encoding="utf-8").strip(),
            "3.12",
        )


if __name__ == "__main__":
    unittest.main()
