import base64
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import app


class ApplicationIntegrationTests(unittest.TestCase):
    def test_http_routes_health_and_websocket_lifecycle(self):
        # CI must not call Gemini or any external alert provider.
        local_settings = Settings(gemini_enabled=False, gemini_api_key="")
        with patch("backend.main.get_settings", return_value=local_settings):
            with TestClient(app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                health_data = health.json()
                self.assertIn(health_data["status"], ("ok", "degraded"))
                self.assertIn("model_ready", health_data)
                self.assertIn("gemini_status", health_data)
                self.assertTrue(health_data["model_ready"], health_data)
                self.assertEqual(health_data["gemini_status"], "DISABLED")

                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("WatchLine", home.text)
                self.assertIn("FULL FRAME", home.text)

                app_js = client.get("/static/app.js")
                self.assertEqual(app_js.status_code, 200)
                self.assertIn("captureAndSendFrame", app_js.text)
                self.assertIn("scores-unavailable", app_js.text)
                self.assertIn("ACTIVITY PERCENTAGES UNAVAILABLE", app_js.text)

                with client.websocket_connect("/ws") as websocket:
                    runtime = websocket.receive_json()
                    self.assertEqual(runtime["type"], "runtime_status")
                    self.assertTrue(runtime["model_initialized"])
                    self.assertEqual(runtime["gemini_status"], "DISABLED")
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")

                    # A real JPEG is processed by the initialized MediaPipe Tasks detector.
                    sample = np.zeros((360, 640, 3), dtype=np.uint8)
                    ok, encoded = cv2.imencode(".jpg", sample)
                    self.assertTrue(ok)
                    jpeg_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
                    websocket.send_json({"type": "frame", "jpeg_b64": jpeg_b64})
                    frame_tick = websocket.receive_json()
                    self.assertEqual(frame_tick["type"], "telemetry_tick")
                    local_scores = websocket.receive_json()
                    self.assertEqual(local_scores["type"], "vlm_result")
                    self.assertEqual(local_scores["classification_source"], "LOCAL_POSE_ONLY")
                    self.assertFalse(local_scores["is_simulated"])
                    self.assertNotIn("scores", local_scores)
                    self.assertEqual(local_scores["classification_source"], "LOCAL_POSE_ONLY")

                    websocket.send_json({"type": "frame", "jpeg_b64": "%%%not-base64%%%"})
                    invalid_frame = websocket.receive_json()
                    self.assertEqual(invalid_frame["type"], "diagnostic_error")
                    self.assertEqual(invalid_frame["area"], "vision")

                    websocket.send_json({"type": "frame", "jpeg_b64": 12345})
                    type_error = websocket.receive_json()
                    self.assertEqual(type_error["type"], "diagnostic_error")
                    self.assertIn("Base64 string", type_error["error"])

                    oversized = "A" * 4_194_308
                    websocket.send_json({"type": "frame", "jpeg_b64": oversized})
                    size_error = websocket.receive_json()
                    self.assertEqual(size_error["type"], "diagnostic_error")
                    self.assertIn("3 MiB limit", size_error["error"])

                    websocket.send_json({"type": "reset"})
                    reset_event = websocket.receive_json()
                    self.assertEqual(reset_event["type"], "escalation_update")
                    self.assertEqual(reset_event["state"], "MONITORING")


if __name__ == "__main__":
    unittest.main()
