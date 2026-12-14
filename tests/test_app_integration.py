import base64
import re
import unittest
from pathlib import Path
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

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
                self.assertIn("voiceSessionActive", javascript)
                self.assertIn("sendServerCommand", javascript)
                self.assertIn('id="btnVoiceHelp"', homepage.text)
                self.assertIn('id="btnVoiceOkay"', homepage.text)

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

    def test_cloudflare_whisper_transcription_uses_free_tier_guard(self):
        safe_settings = Settings(
            _env_file=None,
            gemini_enabled=False,
            cloudflare_account_id="test-account",
            cloudflare_api_token="test-token",
            cloudflare_free_tier_only=True,
            groq_free_tier_only=False,
        )
        fake_response = MagicMock()
        fake_response.raise_for_status.return_value = None
        fake_response.json.return_value = {"result": {"transcription_info": {"text": "I'm okay"}}}
        fake_client = MagicMock()
        fake_client.post = AsyncMock(return_value=fake_response)
        fake_client.__aenter__ = AsyncMock(return_value=fake_client)
        fake_client.__aexit__ = AsyncMock(return_value=False)

        with patch("backend.main.get_settings", return_value=safe_settings):
            with patch("backend.main.httpx.AsyncClient", return_value=fake_client):
                with TestClient(app) as client:
                    response = client.post(
                        "/api/transcribe",
                        files={"file": ("voice-checkin.webm", b"test audio", "audio/webm")},
                    )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["transcript"], "I'm okay")
        self.assertEqual(response.json()["provider"], "CLOUDFLARE")
        request = fake_client.post.await_args
        self.assertIn("/ai/run/@cf/openai/whisper-large-v3-turbo", request.args[0])
        self.assertEqual(request.kwargs["json"]["task"], "transcribe")
        self.assertEqual(
            base64.b64decode(request.kwargs["json"]["audio"]),
            b"test audio",
        )

    def test_transcription_is_disabled_without_free_tier_provider(self):
        safe_settings = Settings(_env_file=None, gemini_enabled=False)
        with patch("backend.main.get_settings", return_value=safe_settings):
            with TestClient(app) as client:
                response = client.post(
                    "/api/transcribe",
                    files={"file": ("voice-checkin.webm", b"test audio", "audio/webm")},
                )
        self.assertEqual(response.status_code, 503)

    def test_voice_timeout_scheduler_is_not_recursive_and_has_fallback(self):
        source = Path("static/app.js").read_text(encoding="utf-8")
        match = re.search(
            r"function scheduleVoiceTimeout\(\) \{(?P<body>.*?)\n  \}",
            source,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        body = match.group("body")
        self.assertIn("setTimeout", body)
        self.assertIn("startWhisperFallback", body)
        self.assertNotRegex(body, r"^\s*scheduleVoiceTimeout\(\);\s*$")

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
                    activity = websocket.receive_json()
                    self.assertEqual(activity["type"], "activity_result")
                    self.assertFalse(activity["person_present"])
                    self.assertEqual(activity["activity_scores"]["NO PERSON VISIBLE"], 100.0)
                    self.assertEqual(
                        sum(activity["activity_scores"].values()),
                        100.0,
                    )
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
                    # Every command is acknowledged after its state transition.
                    followup_telemetry = websocket.receive_json()
                    self.assertEqual(followup_telemetry["type"], "telemetry_tick")
                    simulation_ack = websocket.receive_json()
                    self.assertEqual(simulation_ack["type"], "action_ack")
                    self.assertEqual(simulation_ack["action"], "simulate_fall")
                    self.assertTrue(simulation_ack["ok"])

                    websocket.send_json({
                        "type": "voice_result",
                        "request_id": "test-not-okay",
                        "transcript": "I'm not okay",
                        "is_final": True,
                    })
                    confirmation = websocket.receive_json()
                    self.assertEqual(confirmation["type"], "escalation_update")
                    self.assertEqual(confirmation["state"], "VOICE_ESCALATION")
                    self.assertTrue(confirmation["simulated"])
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")
                    help_ack = websocket.receive_json()
                    self.assertEqual(help_ack["type"], "action_ack")
                    self.assertEqual(help_ack["request_id"], "test-not-okay")
                    self.assertEqual(help_ack["result"], "HELP_CONFIRMATION")

                    websocket.send_json({
                        "type": "voice_result",
                        "request_id": "test-okay",
                        "transcript": "I'm okay",
                        "is_final": True,
                    })
                    recovered = websocket.receive_json()
                    self.assertEqual(recovered["type"], "escalation_update")
                    self.assertEqual(recovered["state"], "MONITORING")
                    self.assertFalse(recovered["alert_active"])
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")
                    okay_ack = websocket.receive_json()
                    self.assertEqual(okay_ack["type"], "action_ack")
                    self.assertEqual(okay_ack["result"], "AFFIRMATIVE")

                    websocket.send_json({"type": "reset", "request_id": "test-reset"})
                    reset_event = websocket.receive_json()
                    self.assertEqual(reset_event["type"], "escalation_update")
                    self.assertEqual(reset_event["state"], "MONITORING")
                    self.assertEqual(websocket.receive_json()["type"], "telemetry_tick")
                    reset_ack = websocket.receive_json()
                    self.assertEqual(reset_ack["type"], "action_ack")
                    self.assertEqual(reset_ack["request_id"], "test-reset")
                    self.assertTrue(reset_ack["ok"])


if __name__ == "__main__":
    unittest.main()
