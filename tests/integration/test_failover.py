"""M3 exit criterion: mock provider faults -> safe reroute or waiting, clear counters, no billing."""

from __future__ import annotations

import unittest
from datetime import timedelta

from jarvis.agents.envelope import InputRef
from jarvis.agents.failover import FailoverPlanner
from jarvis.agents.ledger import HandoffLedger
from jarvis.agents.registry import DEFAULT_AGENTS, AgentProfile, AgentRegistry
from jarvis.providers.health import OwnerNotifications, ProviderHealth
from jarvis.providers.router import ProviderRouter, RoutingError
from jarvis.storage.index import StateStore
from tests.handoff_fixtures import HandoffTestCase


class FailoverCase(HandoffTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.health = ProviderHealth(self.broker.state, clock=self.clock)
        self.notes = OwnerNotifications(self.broker.state, clock=self.clock)
        self.planner = FailoverPlanner(self.ledger, self.health, self.notes)


class HealthTests(FailoverCase):
    def test_rate_limit_respects_retry_after(self) -> None:
        st = self.health.record_failure("claude_code", "rate_limit", "usage limit",
                                        retry_after=self.clock() + timedelta(hours=2))
        self.assertEqual((st.state, st.reason), ("cooling_down", "rate_limit"))
        self.later(hours=1, minutes=59)
        self.assertFalse(self.health.status("claude_code").usable)
        self.later(minutes=2)
        self.assertTrue(self.health.status("claude_code").usable)

    def test_unavailable_backs_off_exponentially_with_cap(self) -> None:
        waits = []
        for _ in range(8):
            st = self.health.record_failure("codex", "unavailable")
            assert st.until is not None
            waits.append((st.until - self.clock()).total_seconds())
        self.assertEqual(waits[:4], [60, 120, 240, 480])
        self.assertEqual(waits[-1], 3600, "capped at one hour")
        self.health.record_success("codex")
        self.assertTrue(self.health.status("codex").usable)

    def test_blocks_need_owner_reset_and_survive_success_and_restart(self) -> None:
        for kind in ("permission_denied", "billing_disabled", "quota_exhausted"):
            with self.subTest(kind=kind):
                self.health.record_failure("codex", kind)
                self.later(days=30)
                self.health.record_success("codex")
                self.broker.state.close()
                self.broker.state = StateStore(self.broker.paths.db)
                self.health = ProviderHealth(self.broker.state, clock=self.clock)
                self.assertEqual(self.health.status("codex").state, "blocked")
                self.health.owner_reset("codex", "fixed in account settings")
                self.assertTrue(self.health.status("codex").usable)

    def test_quota_with_reset_time_is_temporary(self) -> None:
        self.health.record_failure("codex", "quota_exhausted", retry_after=self.clock() + timedelta(days=1))
        self.assertEqual(self.health.status("codex").state, "cooling_down")

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.health.record_failure("codex", "please_enable_billing")

    def test_usage_with_unknown_cost_is_not_zero(self) -> None:
        self.health.record_usage("codex", "h1", None, "1 session")
        self.health.record_usage("codex", "h2", 0.0, "1 session")
        summary = self.health.usage("codex")
        self.assertEqual((summary.calls, summary.unknown_cost_calls), (2, 1))
        self.assertTrue(summary.total.startswith("unknown"))
        with self.assertRaises(ValueError):
            self.health.record_usage("codex", "h3", -1.0)


class HandoffFailoverTests(FailoverCase):
    def test_claude_rate_limit_reroutes_to_codex_preserving_contract(self) -> None:
        hid, env, _ = self.exported(target_agent="claude_code", source_agent="codex", model_role="implementation",
                                    acceptance_tests=("pytest tests/unit -q",))
        res = self.planner.on_failure(hid, "rate_limit", "5-hour limit reached",
                                      retry_after=self.clock() + timedelta(hours=5))
        self.assertEqual((res.action, res.new_target), ("rerouted", "codex"))
        self.assertIn("claude_code", res.rejected)
        new_env, _, new_state = self.ledger.load(res.new_handoff_id or "")
        self.assertEqual(new_state, "issued", "owner still exports it; nothing is sent automatically")
        self.assertEqual(new_env.parent_id, env.task_id)
        self.assertEqual(new_env.expires_at, env.expires_at, "failover never extends the authorization")
        self.assertEqual((new_env.objective, new_env.inputs, new_env.acceptance_tests, new_env.allowed_tools),
                         (env.objective, env.inputs, env.acceptance_tests, env.allowed_tools))
        self.assertEqual(new_env.max_billable_usd, 0)
        self.assertTrue(any("Rerouted from claude_code" in d for d in new_env.prior_decisions))
        self.assertEqual(self.ledger.load(hid)[2], "superseded")
        [(_, kind, _, body, ref)] = self.notes.unread()
        self.assertEqual((kind, ref), ("handoff_rerouted", res.new_handoff_id))
        self.assertIn("No billing or permission was changed", body)
        self.assertTrue(self.broker.state.verify_audit_chain())

    def test_all_agents_down_parks_handoff_and_resumes_later(self) -> None:
        self.health.record_failure("codex", "unavailable")  # cools for 60 s
        hid, _, _ = self.exported(target_agent="claude_code", model_role="code_review")
        res = self.planner.on_failure(hid, "rate_limit", retry_after=self.clock() + timedelta(minutes=30))
        self.assertEqual(res.action, "waiting")
        self.assertEqual(self.ledger.load(hid)[2], "waiting")
        body = self.notes.unread()[0][3]
        self.assertIn("Earliest retry", body)
        self.assertEqual(self.ledger.state.query("SELECT COUNT(*) FROM handoffs")[0][0], 1, "no handoff spawned")

        self.later(seconds=30)
        self.assertEqual([r.action for r in self.planner.resume_waiting()], ["waiting"])
        self.later(seconds=31)  # codex cooldown over, claude still limited
        [resumed] = self.planner.resume_waiting()
        self.assertEqual((resumed.action, resumed.new_target), ("rerouted", "codex"))
        self.assertEqual(self.ledger.load(hid)[2], "superseded")

    def test_blocked_everywhere_requires_owner_action(self) -> None:
        self.health.record_failure("codex", "billing_disabled")
        hid, _, _ = self.exported(target_agent="claude_code")
        res = self.planner.on_failure(hid, "permission_denied")
        self.assertEqual(res.action, "waiting")
        self.assertIn("owner action is required", self.notes.unread()[0][3])
        self.later(hours=12)  # well past any backoff, still inside the 24 h authorization
        self.assertEqual(self.planner.resume_waiting()[0].action, "waiting", "time alone never clears a block")
        self.health.owner_reset("codex", "billing question settled; still zero budget")
        res2 = self.planner.resume_waiting()[0]
        self.assertEqual((res2.action, res2.new_target), ("rerouted", "codex"))

    def test_never_reroutes_to_unauthorized_billable_or_disabled_agents(self) -> None:
        hid, _, _ = self.exported(target_agent="claude_code", model_role="code_review",
                                  allowed_tools=("read_repo",))
        self.health.record_failure("codex", "unavailable")
        res = self.planner.on_failure(hid, "rate_limit")
        self.assertEqual(res.action, "waiting")
        for agent in ("gemini_cli", "hermes_agent", "muse_code"):
            self.assertNotEqual(res.new_target, agent)
        self.assertIn("not authorized", res.rejected.get("gemini_cli", ""))

    def test_respects_input_sensitivity_and_tools(self) -> None:
        wide = AgentProfile("wide_agent", "Wide", "supervised_cli", "file_export", True,
                            frozenset({"public", "internal"}), frozenset({"read_repo"}),
                            frozenset({"code_review", "implementation"}))
        registry = AgentRegistry((*DEFAULT_AGENTS, wide))
        ledger = HandoffLedger(self.broker.state, registry, self.broker, clock=self.clock)
        planner = FailoverPlanner(ledger, self.health, self.notes)
        env = self.envelope(target_agent="claude_code", allowed_tools=("read_repo", "run_tests"),
                            inputs=(InputRef("repo://src/module.py", "a" * 64, "internal"),))
        hid = ledger.create(env)
        self.health.record_failure("codex", "unavailable")
        res = planner.on_failure(hid, "rate_limit")
        self.assertEqual(res.action, "waiting")
        self.assertEqual(res.rejected["wide_agent"], "lacks required tool permissions")

    def test_billable_or_lower_clearance_agents_are_never_chosen(self) -> None:
        roles = frozenset({"code_review", "implementation"})
        tools = frozenset({"read_repo", "run_tests"})
        billable = AgentProfile("paid_agent", "Paid", "supervised_cli", "file_export", True,
                                frozenset({"public", "internal"}), tools, roles, billable=True)
        public_only = AgentProfile("public_agent", "Public", "supervised_cli", "file_export", True,
                                   frozenset({"public"}), tools, roles)
        registry = AgentRegistry((*DEFAULT_AGENTS, billable, public_only))
        ledger = HandoffLedger(self.broker.state, registry, self.broker, clock=self.clock)
        planner = FailoverPlanner(ledger, self.health, self.notes)
        hid = ledger.create(self.envelope(target_agent="claude_code",
                                          inputs=(InputRef("repo://src/module.py", "a" * 64, "internal"),)))
        self.health.record_failure("codex", "unavailable")
        res = planner.on_failure(hid, "rate_limit")
        self.assertEqual(res.action, "waiting")
        self.assertEqual(res.rejected["paid_agent"], "billable (billing disabled)")
        self.assertEqual(res.rejected["public_agent"], "may not see the inputs' sensitivity")

    def test_expired_authorization_is_not_revived(self) -> None:
        hid, _, _ = self.exported(target_agent="claude_code", ttl=timedelta(hours=1))
        self.health.record_failure("codex", "unavailable", retry_after=self.clock() + timedelta(hours=3))
        self.assertEqual(self.planner.on_failure(hid, "rate_limit").action, "waiting")
        self.later(hours=2)
        [res] = self.planner.resume_waiting()
        self.assertEqual(res.action, "expired")
        self.assertEqual(self.ledger.load(hid)[2], "expired")

    def test_failure_on_finished_handoff_rejected(self) -> None:
        hid, env, digest = self.exported()
        self.ingest(hid, self.report(env, digest))
        with self.assertRaises(ValueError):
            self.planner.on_failure(hid, "rate_limit")


class RouterHealthTests(FailoverCase):
    def test_router_skips_unhealthy_and_fails_closed(self) -> None:
        router = ProviderRouter(health=self.health)
        self.assertEqual(router.route("summary_stub", "private").provider, "no_model")
        self.health.record_failure("no_model", "unavailable")
        decision = router.route("summary_stub", "private")
        self.assertEqual(decision.provider, "mock_llm")
        self.assertIn("cooling_down", decision.rejected["no_model"])
        self.health.record_failure("mock_llm", "permission_denied")
        with self.assertRaises(RoutingError):
            router.route("summary_stub", "private")


if __name__ == "__main__":
    unittest.main()
