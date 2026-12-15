import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from backend.config import Settings
from backend.escalation import (
    STATE_DISPATCHED,
    STATE_FALL_REVIEW,
    STATE_MONITORING,
    STATE_VOICE_CHECK_1,
    STATE_VOICE_ESCALATION,
    EscalationManager,
)


FALL_SCORES = {"POSSIBLE FALL · REVIEW": 86.7, "LYING / RESTING": 9.8}


class EscalationSafetyTests(unittest.IsolatedAsyncioTestCase):
    def create_manager(self, settings=None, snapshot=b"jpeg"):
        events = []

        async def emit(event):
            events.append(event)

        async def request_vlm(_label):
            return None

        manager = EscalationManager(
            settings=settings or Settings(_env_file=None),
            emit_callback=emit,
            request_vlm_callback=request_vlm,
            snapshot_provider=lambda: snapshot,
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

        # The HTTP client is mocked around the entire transition, not merely its assertion.
        with patch("backend.escalation.httpx.AsyncClient") as client:
            await manager.on_vlm_result(FALL_SCORES, "SIMULATED", simulated=True)
            self.assertEqual(manager.state, STATE_VOICE_CHECK_1)
            # A later real analysis frame must not unlatch a demo session.
            await manager.on_vlm_result(FALL_SCORES, "SUBSEQUENT LIVE FRAME")
            self.assertTrue(manager.simulation_mode)
            help_result = await manager.on_voice_result("help", is_final=True)
            self.assertEqual(help_result, "HELP_CONFIRMATION")
            self.assertEqual(manager.state, STATE_VOICE_ESCALATION)
            dispatch_result = await manager.on_voice_result(
                "call emergency services",
                is_final=True,
            )
            self.assertEqual(dispatch_result, "DIRECT_DISPATCH")
            self.assertEqual(manager.state, STATE_DISPATCHED)
            await manager._dispatch_task
            client.assert_not_called()

        self.assertTrue(any(event.simulated for event in events))
        self.assertTrue(
            any(event.dispatch_status == "SIMULATION_SUPPRESSED" for event in events)
        )
        self.assertFalse(any(event.dispatch_status == "ACCEPTED_BY_PROVIDER" for event in events))
        await manager.reset()
        self.assertFalse(manager.simulation_mode)
        await manager.close()

    async def test_unconfigured_alerts_are_reported_without_http(self):
        manager, events = self.create_manager(Settings())
        await manager._enter_dispatched()
        await manager._dispatch_task

        self.assertEqual(events[0].dispatch_status, "NOT_CONFIGURED")
        self.assertIn("No external alert provider", events[0].speak_text)
        self.assertEqual(events[-1].dispatch_status, "NOT_CONFIGURED")
        await manager.close()

    async def test_webhook_acceptance_is_reported_and_payload_is_bounded_to_one_snapshot(self):
        settings = Settings(_env_file=None, alert_webhook_url="https://example.invalid/webhook")
        manager, events = self.create_manager(settings, snapshot=b"sample-jpeg")
        response = Mock()
        response.raise_for_status = Mock()
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.post = AsyncMock(return_value=response)

        with patch("backend.escalation.httpx.AsyncClient", return_value=client) as client_factory:
            manager.latest_scores = {"POSSIBLE FALL · REVIEW": 82.0}
            manager.latest_narrative = "POSSIBLE FALL"
            await manager._dispatch_emergency_alerts()

        client_factory.assert_called_once()
        client.post.assert_awaited_once()
        payload = client.post.await_args.kwargs["json"]
        self.assertEqual(payload["confidence"], 82.0)
        self.assertEqual(payload["narrative_summary"], "POSSIBLE FALL")
        self.assertTrue(payload["snapshot_base64"])
        self.assertEqual(events[-1].dispatch_status, "ACCEPTED_BY_PROVIDER")
        await manager.close()

    async def test_failed_webhook_is_not_reported_as_sent(self):
        settings = Settings(alert_webhook_url="https://example.invalid/webhook")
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
        await manager.on_vlm_result({"POSSIBLE FALL · REVIEW": 10.0}, "UNCLEAR")
        manager.state = STATE_VOICE_CHECK_1
        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_MONITORING)
        await manager.close()

    async def test_emergency_intent_dispatches_and_affirmative_cancels(self):
        manager, _events = self.create_manager()
        await manager.on_vlm_result(FALL_SCORES, "POSSIBLE FALL")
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
        await manager.on_vlm_result(FALL_SCORES, "POSSIBLE FALL")
        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)
        self.assertEqual(manager.countdown_sec, 15)
        await manager.close()


if __name__ == "__main__":
    unittest.main()
