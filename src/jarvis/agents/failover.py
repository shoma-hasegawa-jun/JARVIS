"""Provider failure handling for handoffs (spec §3.2 step 5, roadmap scenario 3/8).

On `rate_limit` / `permission_denied` / `billing_disabled` / `unavailable` /
`quota_exhausted` / `timeout`:

1. record the event (health becomes cooling_down or blocked);
2. reroute only to another agent that is **already authorized**, healthy,
   non-billable, takes the same role, may use the same tools and may see
   every input's sensitivity — creating a new `issued` handoff that keeps
   the original objective, inputs, acceptance tests and **expiry** (failover
   never extends an authorization window);
3. otherwise park the handoff as `waiting` and notify the owner locally.

No candidate is ever made eligible by this module: it cannot enable billing,
grant tools or change the registry.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass
from datetime import datetime

from jarvis.agents.envelope import HandoffEnvelope
from jarvis.agents.ledger import HandoffLedger
from jarvis.providers.health import OwnerNotifications, ProviderHealth

PREFERENCE = ("claude_code", "codex")  # owner preference for engineering work


@dataclass(frozen=True)
class FailoverResult:
    original_id: str
    action: str                       # rerouted | waiting | expired
    new_handoff_id: str | None
    new_target: str | None
    rejected: dict[str, str]
    notification_id: str


class FailoverPlanner:
    def __init__(self, ledger: HandoffLedger, health: ProviderHealth, notifications: OwnerNotifications) -> None:
        self.ledger = ledger
        self.health = health
        self.notifications = notifications

    def candidates(self, envelope: HandoffEnvelope) -> tuple[list[str], dict[str, str]]:
        registry = self.ledger.registry
        # Evaluate every registered agent so the owner sees why each one was or was not used.
        order = list(PREFERENCE) + sorted(p.agent_id for p in registry.all() if p.agent_id not in PREFERENCE)
        sensitivities = {i.sensitivity for i in envelope.inputs}
        ok: list[str] = []
        rejected: dict[str, str] = {}
        for agent_id in order:
            try:
                p = registry.get(agent_id)
            except KeyError:
                continue
            if not p.owner_allowed or p.channel == "disabled":
                rejected[agent_id] = "not authorized by owner"
            elif p.billable:
                rejected[agent_id] = "billable (billing disabled)"
            elif envelope.model_role not in p.roles:
                rejected[agent_id] = f"does not take role {envelope.model_role}"
            elif not set(envelope.allowed_tools) <= p.allowed_tools:
                rejected[agent_id] = "lacks required tool permissions"
            elif not sensitivities <= p.allowed_sensitivity:
                rejected[agent_id] = "may not see the inputs' sensitivity"
            else:
                status = self.health.status(agent_id)
                if not status.usable:
                    until = f" until {status.until.isoformat()}" if status.until else ""
                    rejected[agent_id] = f"{status.state}: {status.reason}{until}"
                else:
                    ok.append(agent_id)
        return ok, rejected

    def on_failure(self, handoff_id: str, kind: str, detail: str = "",
                   retry_after: datetime | None = None) -> FailoverResult:
        envelope, _, state = self.ledger.load(handoff_id)
        if state not in ("issued", "exported"):
            raise ValueError(f"handoff is {state}; failures are recorded only for issued/exported handoffs")
        self.health.record_failure(envelope.target_agent, kind, detail or f"handoff {handoff_id}", retry_after)
        return self._replan(handoff_id, envelope, state, f"{envelope.target_agent} reported {kind}")

    def resume_waiting(self) -> list[FailoverResult]:
        """Re-plan parked handoffs (e.g. after a cooldown ended or the owner reset a block)."""
        results = []
        for (hid,) in self.ledger.state.query("SELECT handoff_id FROM handoffs WHERE state='waiting'"
                                              " ORDER BY created_at"):
            envelope, _, state = self.ledger.load(hid)
            results.append(self._replan(hid, envelope, state, "retry after waiting"))
        return results

    def _replan(self, handoff_id: str, envelope: HandoffEnvelope, state: str, reason: str) -> FailoverResult:
        now = self.ledger.clock()
        if datetime.fromisoformat(envelope.expires_at) <= now:
            self.ledger.transition(handoff_id, "expired", "jarvis", "expired before failover")
            nid = self.notifications.notify("handoff_expired", f"Handoff {handoff_id[:8]} expired",
                                            "The authorization window ended before an agent was available. "
                                            "Create a new handoff if the work is still needed.", handoff_id)
            return FailoverResult(handoff_id, "expired", None, None, {}, nid)
        ok, rejected = self.candidates(envelope)
        if ok:
            target = ok[0]
            successor = dataclasses.replace(
                envelope, task_id=str(uuid.uuid4()), parent_id=envelope.task_id, target_agent=target,
                created_at=now.isoformat(),
                prior_decisions=(*envelope.prior_decisions,
                                 (f"Rerouted from {envelope.target_agent}: {reason}. Inspect any partial "
                                  "work in the repository before continuing; do not redo completed steps.")))
            # Keep the verification baseline: the successor must be checked against the same commit.
            new_id = self.ledger.create(successor, actor="jarvis", repo_head=self.ledger.repo_head(handoff_id))
            self.ledger.transition(handoff_id, "superseded", "jarvis", f"rerouted to {target} ({new_id})")
            nid = self.notifications.notify(
                "handoff_rerouted", f"Handoff rerouted to {target}",
                f"{reason}. New handoff {new_id} (same objective, inputs, tests and expiry) is ready to export. "
                "No billing or permission was changed.", new_id)
            return FailoverResult(handoff_id, "rerouted", new_id, target, rejected, nid)
        if state != "waiting":
            self.ledger.transition(handoff_id, "waiting", "jarvis", f"no authorized agent available: {reason}")
        soonest = [self.health.status(a).until for a in rejected]
        times = sorted(t for t in soonest if t is not None)
        hint = f" Earliest retry: {times[0].isoformat()}." if times else " An owner action is required."
        nid = self.notifications.notify(
            "handoff_waiting", f"Handoff {handoff_id[:8]} is waiting",
            f"{reason}. No other authorized, healthy, non-billable agent can take it." + hint
            + " Reasons: " + "; ".join(f"{k}: {v}" for k, v in rejected.items()), handoff_id)
        return FailoverResult(handoff_id, "waiting", None, None, rejected, nid)
