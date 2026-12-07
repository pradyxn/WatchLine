import base64
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import app


class ApplicationIntegrationTests(unittest.TestCase):
    def test_http_routes_health_and_real_mediapipe_readiness(self):
        safe_settings = Settings(_env_file=None, gemini_enabled=False)
        with patch("backend.main.get_settings", return_value=safe_settings):
            with TestClient(app) as client:
                homepage = client.get("/")
                self.assertEqual(homepage.status_code, 200)
                self.assertIn('id="fullFrameToggle"', homepage.text)
                self.assertIn("ASSISTIVE PROTOTYPE", homepage.text)

                assets = [
                    "/static/app.js",
                    "/static/camera-framing.mjs",
                    "/static/activity-scores.mjs",
                    "/static/styles.css",
                ]
                for asset in assets:
                    response = client.get(asset)
                    self.assertEqual(response.status_code, 200, asset)

                javascript = client.get("/static/app.js").text
                self.assertIn("hasScoreResult", javascript)
                self.assertIn("—% ", javascript)
                self.assertIn("isValidActivityScores", javascript)

                model_path = Path("models/pose_landmarker_lite.task")
                self.assertTrue(model_path.is_file())
                self.assertGreater(model_path.stat().st_size, 1_000_000)
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                details = health.json()
                self.assertEqual(details["status"], "ready", details)
                self.assertEqual(details["mediapipe_status"], "ready", details)
                self.assertTrue(details["model_ready"], details)
                self.assertIn(details["gemini_status"], {"DISABLED", "UNCONFIGURED"})

    def test_websocket_invalid_frame_simulation_and_disconnect(self):
        safe_settings = Settings(_env_file=None, gemini_enabled=False)
        with patch("backend.main.get_settings", return_value=safe_settings):
            with TestClient(app) as client:
                with client.websocket_connect("/ws") as websocket:
                    ok, encoded = cv2.imencode(
                        ".jpg", np.zeros((48, 64, 3), dtype=np.uint8)
                    )
                    self.assertTrue(ok)
                    websocket.send_json({
                        "type": "client_diagnostics",
                        "camera_width": 640,
                        "camera_height": 480,
                        "outgoing_width": 640,
                        "outgoing_height": 360,
                        "content_width": 480,
                        "content_height": 360,
                        "preview_framing": "full frame",
                        "preview_mirrored": True,
                        "selected_camera_label": "test camera",
                    })
                    websocket.send_json({
                        "type": "frame",
                        "jpeg_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
                        "client_ts": 1.0,
                    })
                    telemetry = websocket.receive_json()
                    self.assertEqual(telemetry["type"], "telemetry_tick")
                    self.assertEqual(telemetry["frames"], 1)
                    self.assertEqual(telemetry["diagnostics"]["camera"]["camera_width"], 640)
                    self.assertEqual(telemetry["diagnostics"]["vision"]["frame_width"], 64)
                    self.assertEqual(telemetry["diagnostics"]["vision"]["frame_height"], 48)

                    websocket.send_json({"type": "frame", "jpeg_b64": "%%%invalid%%%"})
                    diagnostic = websocket.receive_json()
                    self.assertEqual(diagnostic["type"], "diagnostic_error")
                    self.assertEqual(diagnostic["area"], "vision")
                    self.assertIn("base64", diagnostic["error"].lower())

                    websocket.send_json({"type": "simulate_fall"})
                    result = websocket.receive_json()
                    self.assertEqual(result["type"], "vlm_result")
                    self.assertEqual(result["classification_source"], "SIMULATED")
                    self.assertTrue(result["is_simulated"])
                    self.assertIn("SIMULATED", result["narrative"])
                    self.assertTrue(
                        abs(sum(result["scores"].values()) - 100.0) < 0.01
                    )

                    escalation = websocket.receive_json()
                    self.assertEqual(escalation["type"], "escalation_update")
                    self.assertTrue(escalation["simulated"])
                    self.assertEqual(escalation["state"], "VOICE_CHECK_1")
                    # Each escalation event is followed by a telemetry tick.
                    followup_telemetry = websocket.receive_json()
                    self.assertEqual(followup_telemetry["type"], "telemetry_tick")

                    websocket.send_json({
                        "type": "voice_result",
                        "transcript": "I'm okay",
                        "is_final": True,
                    })
                    recovered = websocket.receive_json()
                    self.assertEqual(recovered["type"], "escalation_update")
                    self.assertEqual(recovered["state"], "MONITORING")
                    self.assertFalse(recovered["alert_active"])


if __name__ == "__main__":
    unittest.main()
