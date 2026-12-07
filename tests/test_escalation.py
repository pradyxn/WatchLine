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
