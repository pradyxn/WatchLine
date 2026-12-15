import unittest
from unittest.mock import AsyncMock, patch
from collections import deque

from backend.main import MonitorSession, websocket_origin_allowed
from backend.config import Settings
from starlette.websockets import WebSocketDisconnect, WebSocketState


class FakeWebSocket:
    def __init__(self, application_state, client_state):
        self.application_state = application_state
        self.client_state = client_state
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


class MonitorSessionWebSocketTests(unittest.IsolatedAsyncioTestCase):
    def create_session(self, websocket):
        safe_settings = Settings(_env_file=None, gemini_enabled=False)
        with patch("backend.main.get_settings", return_value=safe_settings):
            return MonitorSession(websocket)

    def test_websocket_origin_must_match_local_app_origin(self):
        self.assertTrue(websocket_origin_allowed(
            "http://127.0.0.1:8000", "http", "127.0.0.1:8000"
        ))
        self.assertTrue(websocket_origin_allowed(
            None, "http", "127.0.0.1:8000"
        ))
        self.assertFalse(websocket_origin_allowed(
            "https://attacker.example", "http", "127.0.0.1:8000"
        ))
        self.assertFalse(websocket_origin_allowed(
            "http://127.0.0.1:9000", "http", "127.0.0.1:8000"
        ))
        self.assertFalse(websocket_origin_allowed(
            "not a URL", "http", "127.0.0.1:8000"
        ))

    async def test_session_requires_an_accepted_websocket(self):
        websocket = FakeWebSocket(
            WebSocketState.CONNECTING,
            WebSocketState.CONNECTING,
        )

        with self.assertRaisesRegex(RuntimeError, "accepted WebSocket"):
            MonitorSession(websocket)

    async def test_send_json_delivers_only_on_an_open_websocket(self):
        websocket = FakeWebSocket(
            WebSocketState.CONNECTED,
            WebSocketState.CONNECTED,
        )
        session = MonitorSession(websocket)
        await session.send_json({"type": "test"})
        self.assertEqual(websocket.sent, [{"type": "test"}])

        websocket.application_state = WebSocketState.DISCONNECTED
        await session.send_json({"type": "after_disconnect"})
        self.assertEqual(len(websocket.sent), 1)
        self.assertTrue(session._closed)
        await session.close()

    async def test_send_failure_closes_session_without_hiding_other_errors(self):
        websocket = FakeWebSocket(
            WebSocketState.CONNECTED,
            WebSocketState.CONNECTED,
        )

        async def disconnect(_payload):
            raise WebSocketDisconnect(code=1001)

        websocket.send_json = disconnect
        session = MonitorSession(websocket)
        await session.send_json({"type": "test"})

        self.assertTrue(session._closed)
        await session.close()

    async def test_concurrent_sessions_do_not_share_state_or_pose_buffers(self):
        class IsolatedPoseGate:
            def __init__(self, **_kwargs):
                self.buffer = deque(maxlen=60)
                self.total_frames = 0

            def get_latest_jpeg(self):
                return None

            def get_buffer_snapshot(self):
                return list(self.buffer)

            def reset(self):
                self.buffer.clear()
                self.total_frames = 0

            def close(self):
                pass

        with patch("backend.main.PoseGate", side_effect=IsolatedPoseGate):
            first = MonitorSession(
                FakeWebSocket(WebSocketState.CONNECTED, WebSocketState.CONNECTED)
            )
            second = MonitorSession(
                FakeWebSocket(WebSocketState.CONNECTED, WebSocketState.CONNECTED)
            )

        self.assertIsNot(first.pose_gate, second.pose_gate)
        self.assertIsNot(first.pose_gate.buffer, second.pose_gate.buffer)
        self.assertIsNot(first.escalation, second.escalation)
        first.total_cost_usd = 5.0
        first.frames_received = 10
        first.escalation.latest_scores["POSSIBLE FALL · REVIEW"] = 95.0
        self.assertEqual(second.total_cost_usd, 0.0)
        self.assertEqual(second.frames_received, 0)
        self.assertEqual(second.escalation.latest_scores, {})
        await first.close()
        await second.close()

    async def test_unconfigured_gemini_does_not_schedule_analysis(self):
        websocket = FakeWebSocket(
            WebSocketState.CONNECTED,
            WebSocketState.CONNECTED,
        )
        settings = Settings(
            _env_file=None,
            gemini_enabled=True,
            gemini_api_key="",
        )
        with patch("backend.main.get_settings", return_value=settings):
            session = MonitorSession(websocket)
        session.vlm_analyzer.analyze_buffer = AsyncMock()

        await session._maybe_start_vlm("TEST")

        self.assertEqual(session.gemini_status, "UNCONFIGURED")
        self.assertFalse(session.vlm_in_flight)
        self.assertIsNone(session._vlm_task)
        session.vlm_analyzer.analyze_buffer.assert_not_awaited()
        await session.close()

    async def test_disabled_gemini_does_not_schedule_analysis(self):
        websocket = FakeWebSocket(
            WebSocketState.CONNECTED,
            WebSocketState.CONNECTED,
        )
        session = MonitorSession(websocket)
        session.settings.gemini_enabled = False
        session.vlm_analyzer.analyze_buffer = AsyncMock()

        await session._maybe_start_vlm("TEST")

        self.assertEqual(session.gemini_status, "DISABLED")
        self.assertFalse(session.vlm_in_flight)
        self.assertIsNone(session._vlm_task)
        session.vlm_analyzer.analyze_buffer.assert_not_awaited()
        await session.close()


if __name__ == "__main__":
    unittest.main()
