import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import app


class ApplicationIntegrationTests(unittest.TestCase):
    def test_http_routes_health_and_real_mediapipe_readiness(self):
        with TestClient(app) as client:
            homepage = client.get("/")
            self.assertEqual(homepage.status_code, 200)
            self.assertIn('id="fullFrameToggle"', homepage.text)
            self.assertIn("ASSISTIVE PROTOTYPE", homepage.text)

            js = client.get("/static/app.js")
            helper = client.get("/static/camera-framing.mjs")
            css = client.get("/static/styles.css")
            self.assertEqual(js.status_code, 200)
            self.assertEqual(helper.status_code, 200)
            self.assertEqual(css.status_code, 200)
            self.assertIn("drawContainedFrame", helper.text)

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
        with TestClient(app) as client:
            with client.websocket_connect("/ws") as websocket:
                websocket.send_json({"type": "frame", "jpeg_b64": "%%%invalid%%%"})
                diagnostic = websocket.receive_json()
                self.assertEqual(diagnostic["type"], "diagnostic_error")
                self.assertEqual(diagnostic["area"], "vision")
                self.assertIn("base64", diagnostic["error"].lower())

                websocket.send_json({"type": "simulate_fall"})
                result = websocket.receive_json()
                self.assertEqual(result["type"], "vlm_result")
                self.assertIn("SIMULATED", result["narrative"])

                escalation = websocket.receive_json()
                self.assertEqual(escalation["type"], "escalation_update")
                self.assertTrue(escalation["simulated"])
                self.assertEqual(escalation["state"], "VOICE_CHECK_1")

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
