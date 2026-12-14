import unittest
from unittest.mock import AsyncMock, Mock, patch

from backend.config import Settings
from backend.escalation import (
    STATE_DISPATCHED,
    STATE_MONITORING,
    STATE_VOICE_CHECK_1,
    STATE_VOICE_ESCALATION,
    EscalationManager,
)


FALL_SCORES = {"POSSIBLE FALL · REVIEW": 86.7, "LYING / RESTING": 9.8}


class EscalationSafetyTests(unittest.IsolatedAsyncioTestCase):
    def create_manager(self, settings=None):
        events = []

        async def emit(event):
            events.append(event)

        async def request_vlm(_label):
            return None

        manager = EscalationManager(
            settings=settings or Settings(_env_file=None),
            emit_callback=emit,
            request_vlm_callback=request_vlm,
        )
        return manager, events

    async def test_simulated_fall_never_calls_external_provider(self):
        settings = Settings(
            _env_file=None,
            alert_webhook_url="https://example.invalid/webhook",
            twilio_account_sid="AC_TEST",
            twilio_auth_token="TEST_TOKEN",
            twilio_from_number="+10000000000",
            twilio_to_number="+10000000001",
        )
        manager, events = self.create_manager(settings)
        manager.simulation_mode = True

        with patch("backend.escalation.httpx.AsyncClient") as client:
            await manager.on_activity_result(FALL_SCORES, "SIMULATED")
            self.assertEqual(manager.state, STATE_VOICE_CHECK_1)
            await manager.on_voice_result("help", is_final=True)
            self.assertEqual(manager.state, STATE_DISPATCHED)
            await manager._dispatch_task
            client.assert_not_called()

        self.assertTrue(
            any(event.dispatch_status == "SIMULATION_SUPPRESSED" for event in events)
        )
        self.assertFalse(
            any(event.dispatch_status == "ACCEPTED_BY_PROVIDER" for event in events)
        )
        await manager.reset()
        self.assertFalse(manager.simulation_mode)
        await manager.close()

    async def test_unconfigured_alerts_are_reported_without_http(self):
        manager, events = self.create_manager(Settings(_env_file=None))
        await manager._enter_dispatched()
        await manager._dispatch_task

        self.assertEqual(events[0].dispatch_status, "PENDING")
        self.assertIn("No emergency alert destination", events[0].speak_text)
        self.assertEqual(events[-1].dispatch_status, "NOT_CONFIGURED")
        await manager.close()

    async def test_webhook_payload_has_no_image_snapshot(self):
        settings = Settings(_env_file=None, alert_webhook_url="https://example.invalid/webhook")
        manager, events = self.create_manager(settings)
        response = Mock()
        response.raise_for_status = Mock()
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.post = AsyncMock(return_value=response)

        with patch("backend.escalation.httpx.AsyncClient", return_value=client) as factory:
            manager.latest_scores = {"POSSIBLE FALL · REVIEW": 82.0}
            manager.latest_narrative = "POSSIBLE FALL"
            await manager._dispatch_emergency_alerts()

        factory.assert_called_once()
        client.post.assert_awaited_once()
        payload = client.post.await_args.kwargs["json"]
        self.assertEqual(payload["confidence"], 82.0)
        self.assertEqual(payload["narrative_summary"], "POSSIBLE FALL")
        self.assertNotIn("snapshot_base64", payload)
        self.assertNotIn("image", payload)
        self.assertEqual(events[-1].dispatch_status, "ACCEPTED_BY_PROVIDER")
        await manager.close()

    async def test_failed_webhook_is_not_reported_as_sent(self):
        settings = Settings(_env_file=None, alert_webhook_url="https://example.invalid/webhook")
        manager, events = self.create_manager(settings)
        response = Mock()
        response.raise_for_status.side_effect = RuntimeError("mock failure")
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.post = AsyncMock(return_value=response)

        with patch("backend.escalation.httpx.AsyncClient", return_value=client):
            await manager._dispatch_emergency_alerts()

        self.assertEqual(events[-1].dispatch_status, "FAILED")
        await manager.close()

    async def test_timeout_without_risk_returns_to_monitoring(self):
        manager, _events = self.create_manager()
        await manager.on_activity_result({"POSSIBLE FALL · REVIEW": 10.0}, "UNCLEAR")
        manager.state = STATE_VOICE_CHECK_1
        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_MONITORING)
        await manager.close()

    async def test_emergency_intent_dispatches_and_reset_clears(self):
        manager, _events = self.create_manager()
        await manager.on_activity_result(FALL_SCORES, "POSSIBLE FALL")
        await manager.on_voice_result("help", is_final=False)
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)
        await manager.on_voice_result("please call emergency services", is_final=True)
        self.assertEqual(manager.state, STATE_DISPATCHED)
        await manager._dispatch_task
        await manager.reset()
        self.assertEqual(manager.state, STATE_MONITORING)
        await manager.close()

    async def test_high_risk_timeout_enters_countdown(self):
        manager, _events = self.create_manager()
        await manager.on_activity_result(FALL_SCORES, "POSSIBLE FALL")
        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)
        self.assertEqual(manager.countdown_sec, 15)
        await manager.close()

    async def test_affirmative_response_cancels_escalation(self):
        manager, _events = self.create_manager()
        await manager.on_activity_result(FALL_SCORES, "POSSIBLE FALL")
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)
        await manager.on_voice_result("I'm okay", is_final=True)
        self.assertEqual(manager.state, STATE_MONITORING)
        await manager.close()

    async def test_snapshot_restore_does_not_repeat_a_dispatch(self):
        manager, _events = self.create_manager()
        await manager.restore_state(
            {
                "escalation_state": "DISPATCHED",
                "consecutive_fall_count": 2,
                "simulation_mode": False,
                "latest_scores": {"POSSIBLE FALL · REVIEW": 80.0},
                "latest_narrative": "POSSIBLE FALL",
                "dispatch_status": "PENDING",
                "dispatch_target": "emergency",
            }
        )
        self.assertEqual(manager.state, STATE_DISPATCHED)
        self.assertEqual(manager.last_dispatch_status, "INTERRUPTED_BY_RECONNECT")
        self.assertIsNone(manager._dispatch_task)
        await manager.close()


if __name__ == "__main__":
    unittest.main()
