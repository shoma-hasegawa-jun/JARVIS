from __future__ import annotations

import unittest

from jarvis.jobs.queue import InMemoryJobQueue, InvalidTransition, JobState
from jarvis.providers.router import BudgetPolicy, ProviderRouter, RoutingError
from jarvis.voice.adapters import CloudASRPlaceholder, MockASR, MockTTS, VoiceDisabled, VoiceSettings, open_microphone


class RouterTests(unittest.TestCase):
    def test_defaults_route_to_local_only(self) -> None:
        router = ProviderRouter()
        d = router.route("summary_stub", "private", preferred=("claude_code", "meta_model_api", "hermes_agent"))
        self.assertIn(d.provider, {"no_model", "mock_llm"})
        self.assertIn("billing disabled", d.rejected["meta_model_api"])
        self.assertIn("billing disabled", d.rejected["hermes_agent"])
        self.assertIn("not allowed", d.rejected["claude_code"])

    def test_budget_zero_blocks_billable_even_if_flag_set(self) -> None:
        router = ProviderRouter(budget=BudgetPolicy(billable_enabled=True, daily_usd_cap=0))
        d = router.route("summary_stub", "internal", preferred=("meta_model_api",))
        self.assertNotEqual(d.provider, "meta_model_api")

    def test_unknown_task_fails_closed(self) -> None:
        with self.assertRaises(RoutingError):
            ProviderRouter().route("publish_sns", "public")

    def test_quota_is_unknown_not_invented(self) -> None:
        self.assertEqual(ProviderRouter().registry["gemini_cli"].quota, "unknown")


class JobTests(unittest.TestCase):
    def test_idempotent_submit(self) -> None:
        q = InMemoryJobQueue()
        a = q.submit("index", "key-1", {})
        b = q.submit("index", "key-1", {"other": 1})
        self.assertEqual(a.job_id, b.job_id)

    def test_valid_and_invalid_transitions(self) -> None:
        q = InMemoryJobQueue()
        j = q.submit("x", "k", {})
        for s in [JobState.VALIDATED, JobState.PLANNED, JobState.AWAITING_APPROVAL, JobState.QUEUED,
                  JobState.EXECUTING, JobState.VERIFYING, JobState.COMPLETED]:
            q.transition(j.job_id, s)
        with self.assertRaises(InvalidTransition):
            q.transition(j.job_id, JobState.EXECUTING)
        j2 = q.submit("x", "k2", {})
        with self.assertRaises(InvalidTransition):
            q.transition(j2.job_id, JobState.EXECUTING)  # cannot skip validation/approval


class VoiceTests(unittest.TestCase):
    def test_microphone_disabled_by_default(self) -> None:
        with self.assertRaises(VoiceDisabled):
            open_microphone(VoiceSettings())

    def test_cloud_asr_refuses(self) -> None:
        with self.assertRaises(VoiceDisabled):
            CloudASRPlaceholder().transcribe("clip-1")

    def test_mocks(self) -> None:
        self.assertEqual(MockASR({"clip": "こんにちは"}).transcribe("clip").text, "こんにちは")
        self.assertTrue(MockTTS().synthesize("hi", "mock-voice")[0].startswith(b"MOCKAUDIO"))


if __name__ == "__main__":
    unittest.main()
