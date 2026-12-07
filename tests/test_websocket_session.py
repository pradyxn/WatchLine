import unittest
from unittest.mock import AsyncMock

from backend.main import MonitorSession
from starlette.websockets import WebSocketDisconnect, WebSocketState


class FakeWebSocket:
    def __init__(self, application_state, client_state):
        self.application_state = application_state
        self.client_state = client_state
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


class MonitorSessionWebSocketTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_concurrent_sessions_have_independent_state(self):
        first_ws = FakeWebSocket(WebSocketState.CONNECTED, WebSocketState.CONNECTED)
        second_ws = FakeWebSocket(WebSocketState.CONNECTED, WebSocketState.CONNECTED)
        first = MonitorSession(first_ws)
        second = MonitorSession(second_ws)

        self.assertIsNot(first.pose_gate, second.pose_gate)
        self.assertIsNot(first.escalation, second.escalation)
        self.assertIsNot(first.vlm_analyzer, second.vlm_analyzer)
        first.pose_gate.total_frames = 17
        first.escalation.simulation_mode = True
        self.assertEqual(second.pose_gate.total_frames, 0)
        self.assertFalse(second.escalation.simulation_mode)

        await first.close()
        await second.close()

    async def test_oversized_frame_is_rejected_before_decode(self):
        websocket = FakeWebSocket(WebSocketState.CONNECTED, WebSocketState.CONNECTED)
        session = MonitorSession(websocket)
        with self.assertRaisesRegex(ValueError, "3 MiB limit"):
            await session.handle_frame_bytes(b"x" * (3 * 1024 * 1024 + 1))
        self.assertEqual(session.pose_gate.total_frames, 0)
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
