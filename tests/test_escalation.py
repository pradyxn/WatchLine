import asyncio
import unittest

from backend.config import Settings
from backend.escalation import (
    STATE_DISPATCHED,
    STATE_FALL_REVIEW,
    STATE_MONITORING,
    STATE_VOICE_CHECK_1,
    STATE_VOICE_ESCALATION,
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
            settings=Settings(_env_file=None),
            emit_callback=emit,
            request_vlm_callback=request_vlm,
            snapshot_provider=lambda: None,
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

    async def test_im_not_okay_enters_help_confirmation_not_dispatch(self):
        manager, events = self.create_manager()
        manager.simulation_mode = True
        await manager.on_vlm_result(
            {"POSSIBLE FALL · REVIEW": 80.0},
            "SIMULATED FALL",
            now_mono=1.0,
        )
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)

        result = await manager.on_voice_result(
            "I'm not okay",
            is_final=True,
            now_mono=2.0,
        )

        self.assertEqual(result, "HELP_CONFIRMATION")
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)
        self.assertIn("alert your family", events[-1].speak_text.lower())
        await manager.reset()

    async def test_standalone_help_enters_confirmation_stage(self):
        manager, _events = self.create_manager()
        manager.simulation_mode = True
        await manager.on_vlm_result(
            {"POSSIBLE FALL · REVIEW": 80.0},
            "SIMULATED FALL",
            now_mono=1.0,
        )

        result = await manager.on_voice_result("help", is_final=True, now_mono=2.0)

        self.assertEqual(result, "HELP_CONFIRMATION")
        self.assertEqual(manager.state, STATE_VOICE_ESCALATION)
        await manager.reset()

    async def test_explicit_emergency_request_dispatches_in_simulation_only(self):
        manager, events = self.create_manager()
        manager.simulation_mode = True
        manager.state = STATE_VOICE_CHECK_1

        result = await manager.on_voice_result(
            "Call emergency services",
            is_final=True,
            now_mono=1.0,
        )
        await manager._dispatch_task

        self.assertEqual(result, "DIRECT_DISPATCH")
        self.assertEqual(manager.state, STATE_DISPATCHED)
        self.assertEqual(events[-1].dispatch_status, "SIMULATION_SUPPRESSED")
        await manager.close()

    async def test_unrecognized_response_is_reported_without_dispatch(self):
        manager, _events = self.create_manager()
        manager.simulation_mode = True
        manager.state = STATE_VOICE_CHECK_1

        result = await manager.on_voice_result(
            "the weather is nice",
            is_final=True,
            now_mono=1.0,
        )

        self.assertEqual(result, "UNRECOGNIZED")
        self.assertEqual(manager.state, STATE_VOICE_CHECK_1)
        await manager.reset()

    async def test_everyday_affirmative_and_help_phrases_are_recognized(self):
        manager, _events = self.create_manager()
        manager.state = STATE_VOICE_CHECK_1
        result = await manager.on_voice_result("I'm good", is_final=True, now_mono=1.0)
        self.assertEqual(result, "AFFIRMATIVE")
        self.assertEqual(manager.state, STATE_MONITORING)

        for phrase in ("call help", "call for help", "I'm not good", "send help"):
            manager.state = STATE_VOICE_CHECK_1
            result = await manager.on_voice_result(phrase, is_final=True, now_mono=2.0)
            self.assertEqual(result, "HELP_CONFIRMATION")
            self.assertEqual(manager.state, STATE_VOICE_ESCALATION)
            await manager.reset()

    async def test_alert_my_family_is_explicit_dispatch_only_in_simulation_test(self):
        manager, events = self.create_manager()
        manager.simulation_mode = True
        manager.state = STATE_VOICE_CHECK_1
        result = await manager.on_voice_result(
            "Alert my family",
            is_final=True,
            now_mono=1.0,
        )
        await manager._dispatch_task
        self.assertEqual(result, "DIRECT_DISPATCH")
        self.assertEqual(manager.state, STATE_DISPATCHED)
        self.assertEqual(events[-1].dispatch_status, "SIMULATION_SUPPRESSED")
        await manager.close()

    async def test_reset_cancels_dispatch_task(self):
        manager, _events = self.create_manager()
        started = asyncio.Event()

        async def wait_for_cancel():
            started.set()
            await asyncio.Event().wait()

        manager._dispatch_emergency_alerts = wait_for_cancel
        await manager._enter_dispatched()
        dispatch_task = manager._dispatch_task
        await started.wait()
        self.assertEqual(manager.state, STATE_DISPATCHED)

        await manager.reset()
        await asyncio.gather(dispatch_task, return_exceptions=True)
        self.assertTrue(dispatch_task.cancelled())
        self.assertEqual(manager.state, STATE_MONITORING)

    async def test_close_cancels_and_awaits_all_background_tasks(self):
        manager, events = self.create_manager()
        started = [asyncio.Event() for _ in range(3)]

        async def wait_for_cancel(event):
            event.set()
            await asyncio.Event().wait()

        tasks = [
            asyncio.create_task(wait_for_cancel(event))
            for event in started
        ]
        manager._review_task, manager._escalation_task, manager._dispatch_task = tasks
        await asyncio.gather(*(event.wait() for event in started))

        await manager.close()

        self.assertTrue(all(task.cancelled() for task in tasks))
        self.assertEqual(events, [])

    async def test_timeout_dispatch_and_recovery_transitions(self):
        manager, _events = self.create_manager()
        scores = {"POSSIBLE FALL · REVIEW": 80.0}
        await manager.on_vlm_result(scores, "POSSIBLE FALL", now_mono=1.0)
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
        self.assertEqual(manager.state, STATE_MONITORING)
        await manager.reset()


if __name__ == "__main__":
    unittest.main()
