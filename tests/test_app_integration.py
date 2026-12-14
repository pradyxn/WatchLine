import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import app
from backend.simulation import standing_landmarks


class ApplicationIntegrationTests(unittest.TestCase):
    def test_http_routes_and_websocket_protocol(self):
        # Tests never call Gemini or a real alert provider.
        local_settings = Settings(
            gemini_enabled=False,
            gemini_api_key="",
            privacy_mode="LOCAL_ONLY",
        )
        with patch("backend.main.get_settings", return_value=local_settings):
            with TestClient(app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                health_data = health.json()
                self.assertTrue(health_data["model_ready"], health_data)
                self.assertEqual(health_data["gemini_status"], "DISABLED")
                self.assertEqual(health_data["privacy_mode"], "LOCAL_ONLY")
                self.assertFalse(health_data["raw_frames_accepted"])
                self.assertEqual(health_data["vision_runtime"], "browser_blazepose")

                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("WatchLine", home.text)
                self.assertIn("Local only", home.text)
                self.assertIn("Simulate fall", home.text)

                app_js = client.get("/static/app.js")
                self.assertEqual(app_js.status_code, 200)
                self.assertIn("pose_frame", app_js.text)
                self.assertNotIn("toDataURL", app_js.text)

                engine_js = client.get("/static/pose-engine.js")
                self.assertEqual(engine_js.status_code, 200)
                self.assertIn("PoseLandmarker", engine_js.text)

                model = client.get("/models/pose_landmarker_lite.task")
                self.assertEqual(model.status_code, 200)
                self.assertGreater(len(model.content), 1000)

                with client.websocket_connect("/ws") as websocket:
                    status = websocket.receive_json()
                    self.assertEqual(status["type"], "session_status")
                    self.assertFalse(status["active"])
                    self.assertEqual(status["privacy_mode"], "LOCAL_ONLY")
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")

                    websocket.send_json({"type": "session_start"})
                    started = websocket.receive_json()
                    self.assertEqual(started["type"], "session_status")
                    self.assertTrue(started["active"])

                    websocket.send_json(
                        {
                            "type": "pose_frame",
                            "landmarks": standing_landmarks(),
                            "inference_ms": 9.5,
                        }
                    )
                    activity = websocket.receive_json()
                    self.assertEqual(activity["type"], "activity_result")
                    self.assertTrue(activity["person_present"])
                    self.assertEqual(activity["activity_scores"]["NO PERSON VISIBLE"], 0.0)
                    self.assertAlmostEqual(
                        sum(activity["activity_scores"].values()), 100.0, places=1
                    )
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")

                    websocket.send_json({"type": "pose_frame", "landmarks": []})
                    empty = websocket.receive_json()
                    self.assertEqual(empty["type"], "activity_result")
                    self.assertEqual(empty["activity_scores"]["NO PERSON VISIBLE"], 100.0)
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")

                    # Raw camera frames are refused for privacy.
                    websocket.send_json({"type": "frame", "jpeg_b64": "AAAA"})
                    refused = websocket.receive_json()
                    self.assertEqual(refused["type"], "diagnostic_error")
                    self.assertEqual(refused["area"], "privacy")

                    # A malformed pose payload is rejected, not guessed at.
                    websocket.send_json(
                        {"type": "pose_frame", "landmarks": [{"x": 0.1, "y": 0.2}]}
                    )
                    invalid = websocket.receive_json()
                    self.assertEqual(invalid["type"], "diagnostic_error")
                    self.assertEqual(invalid["area"], "protocol")

                    websocket.send_json({"type": "simulate_fall"})
                    simulated = websocket.receive_json()
                    self.assertEqual(simulated["type"], "activity_result")
                    self.assertTrue(simulated["is_simulated"])
                    self.assertGreaterEqual(
                        simulated["activity_scores"]["POSSIBLE FALL · REVIEW"], 45.0
                    )
                    session_status = websocket.receive_json()
                    self.assertEqual(session_status["type"], "session_status")
                    self.assertTrue(session_status["simulation_mode"])

                    update = websocket.receive_json()
                    self.assertEqual(update["type"], "escalation_update")
                    self.assertEqual(update["state"], "VOICE_CHECK_1")
                    prompt = websocket.receive_json()
                    self.assertEqual(prompt["type"], "voice_prompt")
                    self.assertEqual(prompt["text"], "Are you okay?")
                    self.assertEqual(prompt["listen_sec"], 8)
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")
                    ack = websocket.receive_json()
                    self.assertEqual(ack["type"], "action_ack")
                    self.assertEqual(ack["status"], "SUCCESS")

                    websocket.send_json({"type": "reset"})
                    reset_update = websocket.receive_json()
                    self.assertEqual(reset_update["type"], "escalation_update")
                    self.assertEqual(reset_update["state"], "MONITORING")
                    while True:
                        message = websocket.receive_json()
                        if message["type"] == "session_status":
                            self.assertFalse(message["simulation_mode"])
                            break
                    # The reset emits a final telemetry tick after its status.
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")
                    self.assertEqual(websocket.receive_json()["type"], "action_ack")

                    websocket.send_json({"type": "unknown_message"})
                    protocol_error = websocket.receive_json()
                    self.assertEqual(protocol_error["type"], "diagnostic_error")
                    self.assertEqual(protocol_error["area"], "protocol")


if __name__ == "__main__":
    unittest.main()
