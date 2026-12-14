import time
import unittest

from starlette.websockets import WebSocketState

from backend.main import MonitorSession
from backend.schemas import SessionResumeMessage
from backend.session_state import SessionSnapshot, validate_snapshot


class FakeWebSocket:
    def __init__(self):
        self.application_state = WebSocketState.CONNECTED
        self.client_state = WebSocketState.CONNECTED
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


def valid_snapshot(**overrides):
    data = {
        "session_id": "abc12345def",
        "last_seq": 7,
        "privacy_mode": "LOCAL_ONLY",
        "escalation_state": "VOICE_ESCALATION",
        "consecutive_fall_count": 2,
        "countdown_remaining": 9,
        "simulation_mode": True,
        "latest_scores": {
            "SITTING": 0,
            "STANDING": 0,
            "WALKING": 0,
            "USING AN OBJECT": 0,
            "LYING / RESTING": 20,
            "POSSIBLE FALL · REVIEW": 80,
            "UNCLEAR / OTHER": 0,
            "NO PERSON VISIBLE": 0,
        },
        "latest_narrative": "POSSIBLE FALL",
        "samples_received": 42,
        "elapsed_sec": 30,
        "dismissed_cooldown_remaining": 0,
        "dispatch_status": "NOT_ATTEMPTED",
        "dispatch_target": None,
        "saved_at": time.time(),
    }
    data.update(overrides)
    return data


class SnapshotValidationTests(unittest.TestCase):
    def test_valid_snapshot_is_accepted(self):
        snapshot = validate_snapshot(valid_snapshot())
        self.assertEqual(snapshot.session_id, "abc12345def")
        self.assertEqual(snapshot.escalation_state, "VOICE_ESCALATION")

    def test_bad_session_id_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_snapshot(valid_snapshot(session_id="bad id!"))

    def test_old_snapshot_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_snapshot(valid_snapshot(saved_at=time.time() - 3600))

    def test_non_finite_score_is_rejected(self):
        scores = valid_snapshot()["latest_scores"]
        scores["STANDING"] = float("nan")
        with self.assertRaises(ValueError):
            validate_snapshot(valid_snapshot(latest_scores=scores))

    def test_unknown_state_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_snapshot(valid_snapshot(escalation_state="HACKED"))

    def test_countdown_is_dropped_outside_voice_escalation(self):
        snapshot = SessionSnapshot.model_validate(
            valid_snapshot(escalation_state="MONITORING")
        )
        self.assertIsNone(snapshot.countdown_remaining)


class SessionResumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_restores_state_and_continues_sequence(self):
        websocket = FakeWebSocket()
        session = MonitorSession(websocket, session_id="abc12345def")

        resumed = await session.handle_resume(
            SessionResumeMessage(
                type="session_resume",
                session_id="abc12345def",
                last_seq=7,
                snapshot=valid_snapshot(),
            )
        )

        self.assertTrue(resumed)
        self.assertEqual(session.escalation.state, "VOICE_ESCALATION")
        self.assertEqual(session.escalation.consecutive_fall_count, 2)
        self.assertTrue(session.escalation.simulation_mode)
        self.assertEqual(session.samples_received, 42)
        message = next(m for m in websocket.sent if m["type"] == "session_resumed")
        self.assertTrue(message["resumed"])
        self.assertGreater(message["seq"], 7)
        await session.close()

    async def test_resume_without_snapshot_expires(self):
        websocket = FakeWebSocket()
        session = MonitorSession(websocket, session_id="abc12345def")

        resumed = await session.handle_resume(
            SessionResumeMessage(
                type="session_resume", session_id="abc12345def", snapshot=None
            )
        )

        self.assertFalse(resumed)
        self.assertEqual(websocket.sent[-1]["type"], "session_expired")
        await session.close()

    async def test_resume_with_other_session_id_expires(self):
        websocket = FakeWebSocket()
        session = MonitorSession(websocket, session_id="abc12345def")

        resumed = await session.handle_resume(
            SessionResumeMessage(
                type="session_resume",
                session_id="zzz99999zzz",
                snapshot=valid_snapshot(),
            )
        )

        self.assertFalse(resumed)
        self.assertEqual(websocket.sent[-1]["reason"], "SESSION_MISMATCH")
        await session.close()

    async def test_duplicate_action_is_acknowledged_once(self):
        websocket = FakeWebSocket()
        session = MonitorSession(websocket, session_id="abc12345def")
        calls = []

        async def handler():
            calls.append(1)

        await session.run_action("action-1", "reset", handler)
        await session.run_action("action-1", "reset", handler)

        self.assertEqual(len(calls), 1)
        acks = [m for m in websocket.sent if m["type"] == "action_ack"]
        self.assertEqual(len(acks), 2)
        self.assertTrue(all(ack["status"] == "SUCCESS" for ack in acks))
        await session.close()

    async def test_failed_action_reports_failure(self):
        websocket = FakeWebSocket()
        session = MonitorSession(websocket, session_id="abc12345def")

        async def handler():
            raise RuntimeError("boom")

        await session.run_action("action-2", "simulate_fall", handler)

        ack = websocket.sent[-1]
        self.assertEqual(ack["type"], "action_ack")
        self.assertEqual(ack["status"], "FAILED")
        await session.close()


if __name__ == "__main__":
    unittest.main()
