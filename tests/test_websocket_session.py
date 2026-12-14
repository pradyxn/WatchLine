import unittest
from unittest.mock import AsyncMock

from starlette.websockets import WebSocketDisconnect, WebSocketState

from backend.landmarks import extract_features
from backend.main import MonitorSession
from backend.schemas import PoseFrameMessage
from backend.simulation import standing_landmarks


class FakeWebSocket:
    def __init__(self, application_state, client_state):
        self.application_state = application_state
        self.client_state = client_state
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


def open_socket():
    return FakeWebSocket(WebSocketState.CONNECTED, WebSocketState.CONNECTED)


def pose_message(landmarks=None):
    return PoseFrameMessage(
        type="pose_frame",
        landmarks=standing_landmarks() if landmarks is None else landmarks,
        inference_ms=12.0,
    )


class MonitorSessionWebSocketTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_requires_an_accepted_websocket(self):
        websocket = FakeWebSocket(WebSocketState.CONNECTING, WebSocketState.CONNECTING)
        with self.assertRaisesRegex(RuntimeError, "accepted WebSocket"):
            MonitorSession(websocket)

    async def test_send_json_delivers_only_on_an_open_websocket(self):
        websocket = open_socket()
        session = MonitorSession(websocket)
        await session.send_json({"type": "test"})
        self.assertEqual(websocket.sent[0]["type"], "test")
        self.assertEqual(websocket.sent[0]["seq"], 1)

        websocket.application_state = WebSocketState.DISCONNECTED
        await session.send_json({"type": "after_disconnect"})
        self.assertEqual(len(websocket.sent), 1)
        self.assertTrue(session._closed)
        await session.close()

    async def test_send_failure_closes_session_without_hiding_other_errors(self):
        websocket = open_socket()

        async def disconnect(_payload):
            raise WebSocketDisconnect(code=1001)

        websocket.send_json = disconnect
        session = MonitorSession(websocket)
        await session.send_json({"type": "test"})
        self.assertTrue(session._closed)
        await session.close()

    async def test_concurrent_sessions_have_independent_state(self):
        first = MonitorSession(open_socket())
        second = MonitorSession(open_socket())

        self.assertIsNot(first.buffer, second.buffer)
        self.assertIsNot(first.escalation, second.escalation)
        self.assertIsNot(first.router, second.router)

        first.samples_received = 17
        first.escalation.simulation_mode = True
        self.assertEqual(second.samples_received, 0)
        self.assertFalse(second.escalation.simulation_mode)

        await first.close()
        await second.close()

    async def test_pose_frame_produces_activity_result_with_real_scores(self):
        websocket = open_socket()
        session = MonitorSession(websocket)

        await session.handle_pose_frame(pose_message())

        activity = next(m for m in websocket.sent if m["type"] == "activity_result")
        self.assertTrue(activity["person_present"])
        self.assertTrue(activity["pose_detected"])
        self.assertEqual(activity["activity_scores"]["NO PERSON VISIBLE"], 0.0)
        self.assertAlmostEqual(sum(activity["activity_scores"].values()), 100.0, places=1)
        self.assertEqual(activity["classifier_status"], "WARMING_UP")
        self.assertFalse(activity["is_simulated"])
        self.assertIn("telemetry_tick", [m["type"] for m in websocket.sent])
        await session.close()

    async def test_empty_landmarks_report_no_person_at_one_hundred(self):
        websocket = open_socket()
        session = MonitorSession(websocket)

        await session.handle_pose_frame(pose_message(landmarks=[]))

        activity = next(m for m in websocket.sent if m["type"] == "activity_result")
        self.assertFalse(activity["person_present"])
        self.assertEqual(activity["activity_scores"]["NO PERSON VISIBLE"], 100.0)
        self.assertEqual(activity["classifier_status"], "NO_PERSON")
        await session.close()

    async def test_inference_error_is_reported_without_fake_scores(self):
        websocket = open_socket()
        session = MonitorSession(websocket)

        await session.handle_inference_error("BlazePose inference failed")

        error = next(m for m in websocket.sent if m["type"] == "diagnostic_error")
        self.assertEqual(error["area"], "vision")
        activity = next(m for m in websocket.sent if m["type"] == "activity_result")
        self.assertEqual(activity["classifier_status"], "INFERENCE_FAILED")
        self.assertEqual(activity["activity_scores"]["NO PERSON VISIBLE"], 100.0)
        await session.close()

    async def test_simulate_fall_uses_the_real_classifier_and_escalates(self):
        websocket = open_socket()
        session = MonitorSession(websocket)

        await session.handle_simulate_fall()

        activity = next(m for m in websocket.sent if m["type"] == "activity_result")
        self.assertTrue(activity["is_simulated"])
        self.assertGreaterEqual(activity["activity_scores"]["POSSIBLE FALL · REVIEW"], 45.0)
        self.assertEqual(session.escalation.state, "VOICE_CHECK_1")
        self.assertTrue(any(m["type"] == "voice_prompt" for m in websocket.sent))
        await session.close()

    async def test_local_privacy_mode_never_schedules_cloud_analysis(self):
        websocket = open_socket()
        session = MonitorSession(websocket)
        session.settings.gemini_enabled = True
        session.settings.gemini_api_key = "configured-test-value"
        session.privacy_mode = "LOCAL_ONLY"
        session.router.analyze_landmarks = AsyncMock()

        for _ in range(6):
            session.buffer.add(0.0, extract_features(standing_landmarks()))

        await session._maybe_start_vlm("POSSIBLE FALL")

        self.assertEqual(session.gemini_status, "LOCAL_ONLY")
        self.assertFalse(session.vlm_in_flight)
        self.assertIsNone(session._vlm_task)
        session.router.analyze_landmarks.assert_not_awaited()
        await session.close()

    async def test_unconfigured_cloud_mode_does_not_start_a_request(self):
        websocket = open_socket()
        session = MonitorSession(websocket)
        session.settings.gemini_enabled = True
        session.settings.gemini_api_key = ""
        session.privacy_mode = "CLOUD_ASSISTED"

        await session._maybe_start_vlm("POSSIBLE FALL")

        self.assertEqual(session.gemini_status, "UNCONFIGURED")
        self.assertIsNone(session._vlm_task)
        await session.close()

    async def test_cloud_mode_single_flight_queues_a_new_trigger(self):
        websocket = open_socket()
        session = MonitorSession(websocket)
        session.privacy_mode = "CLOUD_ASSISTED"
        session.settings.gemini_enabled = True
        session.settings.gemini_api_key = "configured-test-value"
        session._run_vlm = AsyncMock()
        for _ in range(6):
            session.buffer.add(0.0, extract_features(standing_landmarks()))
        session.vlm_in_flight = True

        await session._maybe_start_vlm("POSSIBLE FALL")

        self.assertEqual(session.queued_trigger, "POSSIBLE FALL")
        self.assertIsNone(session._vlm_task)
        await session.close()

    async def test_reset_clears_buffers_and_returns_to_monitoring(self):
        websocket = open_socket()
        session = MonitorSession(websocket)
        await session.handle_pose_frame(pose_message())
        self.assertGreater(len(session.buffer), 0)

        await session.handle_reset()

        self.assertEqual(len(session.buffer), 0)
        self.assertEqual(session.samples_received, 0)
        self.assertIsNone(session.last_result)
        self.assertEqual(session.escalation.state, "MONITORING")
        self.assertEqual(websocket.sent[-1]["type"], "telemetry_tick")
        await session.close()


if __name__ == "__main__":
    unittest.main()
