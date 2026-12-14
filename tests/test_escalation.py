import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from backend.config import Settings
from backend.escalation import (
    STATE_DISPATCHED,
    STATE_FALL_REVIEW,
    STATE_MONITORING,
    STATE_RECOVERED,
    STATE_VOICE_CHECK_1,
    STATE_VOICE_ESCALATION,
    TARGET_EMERGENCY,
    TARGET_FAMILY,
    EscalationManager,
)


class EscalationManagerTests(unittest.IsolatedAsyncioTestCase):
    def create_manager(self):
        events = []

        async def emit(event):
            events.append(event)

        async def request_vlm(_trigger_label):
            return None

        manager = EscalationManager(
            settings=Settings(),
            emit_callback=emit,
            request_vlm_callback=request_vlm,
        )
        return manager, events

    async def test_interim_voice_result_is_ignored(self):
        manager, _events = self.create_manager()
        scores = {"POSSIBLE FALL · REVIEW": 50.0}

        await manager.on_vlm_result(scores, "POSSIBLE FALL", now_mono=1.0)
        self.assertEqual(manager.state, STATE_FALL_REVIEW)
        await manager.on_vlm_result(scores, "POSSIBLE FALL", now_mono=2.0)
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)

        await manager.on_voice_result("help", is_final=False, now_mono=3.0)
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)
        await manager.on_voice_result("I'm okay", is_final=True, now_mono=4.0)
        self.assertEqual(manager.state, STATE_MONITORING)
        await manager.reset()

    async def test_reset_cancels_dispatch_task(self):
        manager, _events = self.create_manager()
        started = asyncio.Event()

        async def wait_for_cancel():
            started.set()
            await asyncio.Event().wait()

        manager._dispatch_emergency_alerts = wait_for_cancel
        await manager._enter_dispatched(TARGET_EMERGENCY)
        dispatch_task = manager._dispatch_task
        await started.wait()
        self.assertEqual(manager.state, STATE_DISPATCHED)

        await manager.reset()
        await asyncio.gather(dispatch_task, return_exceptions=True)
        self.assertTrue(dispatch_task.cancelled())
        self.assertEqual(manager.state, STATE_MONITORING)

    async def test_close_cancels_and_awaits_all_background_tasks(self):
        manager, events = self.create_manager()
        started = [asyncio.Event() for _ in range(4)]

        async def wait_for_cancel(event):
            event.set()
            await asyncio.Event().wait()

        tasks = [asyncio.create_task(wait_for_cancel(event)) for event in started]
        (
            manager._review_task,
            manager._escalation_task,
            manager._dispatch_task,
            manager._recovery_task,
        ) = tasks
        await asyncio.gather(*(event.wait() for event in started))

        await manager.close()

        self.assertTrue(all(task.cancelled() for task in tasks))
        self.assertEqual(events, [])

    async def test_simulation_dispatch_is_suppressed_even_with_configured_providers(self):
        manager, events = self.create_manager()
        manager.settings.alert_webhook_url = "https://example.invalid/webhook"
        manager.settings.twilio_account_sid = "AC_TEST_ONLY"
        manager.settings.twilio_auth_token = "TEST_TOKEN_ONLY"
        manager.settings.twilio_from_number = "+10000000000"
        manager.settings.twilio_to_number = "+10000000001"
        manager.simulation_mode = True
        manager.latest_scores = {"POSSIBLE FALL · REVIEW": 90.0}
        manager.latest_narrative = "SIMULATED FALL"

        with patch("backend.escalation.httpx.AsyncClient") as client:
            await manager._enter_dispatched(TARGET_EMERGENCY)
            await manager._dispatch_task
            client.assert_not_called()

        self.assertEqual(manager.last_dispatch_status, "SIMULATION_SUPPRESSED")
        self.assertEqual(events[-1].dispatch_status, "SIMULATION_SUPPRESSED")
        await manager.close()

    async def test_unconfigured_dispatch_is_not_reported_as_delivered(self):
        manager, events = self.create_manager()
        await manager._dispatch_emergency_alerts()
        self.assertEqual(manager.last_dispatch_status, "NOT_CONFIGURED")
        self.assertEqual(events[-1].dispatch_status, "NOT_CONFIGURED")
        await manager.close()

    async def test_countdown_expiry_dispatches_without_cancelling_its_own_task(self):
        manager, events = self.create_manager()
        manager.simulation_mode = True
        await manager.on_vlm_result(
            {"POSSIBLE FALL · REVIEW": 80.0}, "SIMULATED FALL", now_mono=1.0
        )
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)

        with patch("backend.escalation.asyncio.sleep", new=AsyncMock(return_value=None)):
            await manager.on_voice_timeout()
            countdown_task = manager._escalation_task
            await countdown_task

        self.assertEqual(manager.state, STATE_DISPATCHED)
        await manager._dispatch_task
        self.assertEqual(manager.last_dispatch_status, "SIMULATION_SUPPRESSED")
        self.assertTrue(any(event.state == STATE_DISPATCHED for event in events))
        await manager.close()

    async def test_provider_failure_is_not_reported_as_accepted(self):
        manager, events = self.create_manager()
        manager.settings.alert_webhook_url = "https://example.invalid/webhook"

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, json):
                raise RuntimeError("mocked provider failure")

        with patch("backend.escalation.httpx.AsyncClient", Client):
            await manager._dispatch_emergency_alerts()

        self.assertEqual(manager.last_dispatch_status, "FAILED")
        self.assertEqual(events[-1].dispatch_status, "FAILED")
        await manager.close()

    async def test_twilio_submission_uses_expected_message_payload(self):
        manager, events = self.create_manager()
        manager.settings.twilio_account_sid = "AC_TEST_ONLY"
        manager.settings.twilio_auth_token = "TEST_TOKEN_ONLY"
        manager.settings.twilio_from_number = "+10000000000"
        manager.settings.twilio_to_number = "+10000000001"
        manager.latest_scores = {"POSSIBLE FALL · REVIEW": 91.0}
        manager.latest_narrative = "POSSIBLE FALL ON FLOOR"

        class Response:
            def raise_for_status(self):
                return None

        captured = []

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, auth=None, data=None, json=None):
                captured.append((url, auth, data, json))
                return Response()

        with patch("backend.escalation.httpx.AsyncClient", Client):
            await manager._dispatch_emergency_alerts()

        self.assertEqual(len(captured), 1)
        self.assertTrue(captured[0][0].endswith("/Accounts/AC_TEST_ONLY/Messages.json"))
        self.assertEqual(captured[0][1], ("AC_TEST_ONLY", "TEST_TOKEN_ONLY"))
        self.assertEqual(captured[0][2]["From"], "+10000000000")
        self.assertEqual(captured[0][2]["To"], "+10000000001")
        self.assertIn("91.0%", captured[0][2]["Body"])
        self.assertEqual(manager.last_dispatch_status, "ACCEPTED_BY_PROVIDER")
        self.assertEqual(events[-1].dispatch_status, "ACCEPTED_BY_PROVIDER")
        await manager.close()

    async def test_countdown_transition_does_not_cancel_its_own_task(self):
        manager, _events = self.create_manager()
        current = asyncio.current_task()
        manager._escalation_task = current
        await manager._cancel_timers()
        self.assertEqual(current.cancelling(), 0)
        await manager.close()

    async def test_webhook_payload_contains_no_camera_snapshot(self):
        manager, _events = self.create_manager()
        manager.settings.alert_webhook_url = "https://example.invalid/webhook"
        manager.latest_scores = {"POSSIBLE FALL · REVIEW": 88.0}
        manager.latest_narrative = "TEST PAYLOAD"
        captured = {}

        class Response:
            def raise_for_status(self):
                return None

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, json):
                captured.update(json)
                return Response()

        with patch("backend.escalation.httpx.AsyncClient", Client):
            await manager._dispatch_emergency_alerts()

        self.assertEqual(set(captured), {
            "timestamp",
            "narrative_summary",
            "confidence",
            "target",
            "source",
        })
        self.assertEqual(manager.last_dispatch_status, "ACCEPTED_BY_PROVIDER")
        await manager.close()

    async def test_timeout_dispatch_and_recovery_transitions(self):
        manager, _events = self.create_manager()
        await manager.on_vlm_result({"POSSIBLE FALL · REVIEW": 80.0}, "FALL", now_mono=1.0)
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)

        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)
        self.assertEqual(manager.countdown_sec, 15)

        started = asyncio.Event()

        async def wait_for_cancel():
            started.set()
            await asyncio.Event().wait()

        manager._dispatch_emergency_alerts = wait_for_cancel
        await manager.on_voice_result("call 911", is_final=True, now_mono=2.0)
        await started.wait()
        self.assertEqual(manager.state, STATE_DISPATCHED)
        self.assertEqual(manager.last_dispatch_target, TARGET_EMERGENCY)

        await manager.on_vlm_result(
            {
                "POSSIBLE FALL · REVIEW": 10.0,
                "STANDING": 70.0,
                "WALKING": 10.0,
                "SITTING": 5.0,
            },
            "NOW UPRIGHT",
            now_mono=3.0,
        )
        self.assertEqual(manager.state, STATE_RECOVERED)
        await manager.reset()
        self.assertEqual(manager.state, STATE_MONITORING)

    async def test_family_request_does_not_contact_emergency_services(self):
        manager, _events = self.create_manager()
        await manager.on_vlm_result({"POSSIBLE FALL · REVIEW": 80.0}, "FALL", now_mono=1.0)
        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)

        started = asyncio.Event()

        async def wait_for_cancel():
            started.set()
            await asyncio.Event().wait()

        manager._dispatch_emergency_alerts = wait_for_cancel
        await manager.on_voice_result("please alert my family", is_final=True, now_mono=2.0)
        await started.wait()

        self.assertEqual(manager.state, STATE_DISPATCHED)
        self.assertEqual(manager.last_dispatch_target, TARGET_FAMILY)
        await manager.close()

    async def test_emergency_request_targets_emergency_services(self):
        manager, _events = self.create_manager()
        await manager.on_vlm_result({"POSSIBLE FALL · REVIEW": 80.0}, "FALL", now_mono=1.0)
        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)

        started = asyncio.Event()

        async def wait_for_cancel():
            started.set()
            await asyncio.Event().wait()

        manager._dispatch_emergency_alerts = wait_for_cancel
        await manager.on_voice_result("I am hurt, help me", is_final=True, now_mono=2.0)
        await started.wait()

        self.assertEqual(manager.last_dispatch_target, TARGET_EMERGENCY)
        await manager.close()

    async def test_cancel_in_escalation_returns_to_monitoring(self):
        manager, _events = self.create_manager()
        await manager.on_vlm_result({"POSSIBLE FALL · REVIEW": 80.0}, "FALL", now_mono=1.0)
        await manager.on_voice_timeout()
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)

        await manager.on_voice_result("cancel", is_final=True, now_mono=2.0)
        self.assertEqual(manager.state, STATE_MONITORING)
        await manager.reset()

    async def test_two_consecutive_reviews_trigger_voice_check(self):
        manager, _events = self.create_manager()
        scores = {"POSSIBLE FALL · REVIEW": 50.0}
        await manager.on_vlm_result(scores, "REVIEW 1", now_mono=1.0)
        self.assertEqual(manager.state, STATE_FALL_REVIEW)
        await manager.on_vlm_result(scores, "REVIEW 2", now_mono=2.0)
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)
        await manager.reset()


if __name__ == "__main__":
    unittest.main()
