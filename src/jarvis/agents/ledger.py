"""Handoff ledger: immutable envelopes, state transitions, report review.

States: issued -> exported -> returned -> (accepted | rejected) ; issued/exported -> cancelled | expired;
issued/exported -> superseded (rerouted after a provider failure) | waiting (no agent available).
`returned` means "awaiting the owner's review"; JARVIS recommends a verdict
but only the owner accepts. Agent-proposed memories are captured into the
untrusted Inbox and never approved here.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from jarvis.agents.envelope import ContractError, HandoffEnvelope, canonical_json, parse_report, sha256_text
from jarvis.agents.registry import AgentRegistry
from jarvis.agents.verify import NoVerifier, VerificationResult, Verifier
from jarvis.memory.broker import DuplicateContent, ForgottenContent, MemoryBroker, SecretDetected
from jarvis.memory.frontmatter import TYPES
from jarvis.policy.broker import ActionProposal, Approval, PolicyBroker, PolicyDenied
from jarvis.storage.index import StateStore

TRANSITIONS: dict[str, set[str]] = {
    "issued": {"exported", "cancelled", "expired", "superseded", "waiting"},
    "exported": {"returned", "cancelled", "expired", "superseded", "waiting"},
    # waiting: the target failed and no other authorized agent is available yet
    "waiting": {"superseded", "cancelled", "expired"},
    "returned": {"accepted", "rejected"},
    "accepted": set(), "rejected": set(), "cancelled": set(), "expired": set(), "superseded": set(),
}


OWNER_FINAL_STATES = frozenset({"accepted", "rejected"})


class TamperedHandoff(RuntimeError):
    pass


class HandoffStateError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReviewOutcome:
    handoff_id: str
    verdict: str  # verified | claims_unverified | stale_inputs | failed_verification | rejected
    reasons: tuple[str, ...]
    verifications: tuple[VerificationResult, ...]
    staged_memory_ids: tuple[str, ...]
    cost_usd: float | None


class HandoffLedger:
    def __init__(self, state: StateStore, registry: AgentRegistry, broker: MemoryBroker,
                 clock: Callable[[], datetime] | None = None, policy: PolicyBroker | None = None) -> None:
        self.state = state
        self.policy = policy  # required for owner decisions; absent -> decisions fail closed
        self.registry = registry
        self.broker = broker
        self.clock = clock or (lambda: datetime.now(UTC))

    def _now(self) -> str:
        return self.clock().isoformat()

    # -- create / load -------------------------------------------------------------
    def create(self, envelope: HandoffEnvelope, actor: str = "owner", repo_head: str | None = None) -> str:
        envelope.validate(self.registry, self.clock())
        text = envelope.canonical()
        digest = sha256_text(text)
        handoff_id = str(uuid.uuid4())
        now = self._now()

        def op(c: sqlite3.Connection) -> None:
            c.execute(
                "INSERT INTO handoffs(handoff_id, task_id, parent_id, source_agent, target_agent, envelope, digest,"
                " state, version, expires_at, created_at, updated_at, repo_head) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (handoff_id, envelope.task_id, envelope.parent_id, envelope.source_agent, envelope.target_agent,
                 text, digest, "issued", 1, envelope.expires_at, now, now, repo_head))
            c.execute("INSERT INTO handoff_events(handoff_id, from_state, to_state, actor, reason, ts)"
                      " VALUES (?,?,?,?,?,?)", (handoff_id, None, "issued", actor, "created", now))
            self.state.append_audit(c, actor, "handoff.create",
                                    {"digest": digest, "to": envelope.target_agent, "repo_head": repo_head,
                                     "inputs": [i.uri for i in envelope.inputs]}, target=handoff_id)

        self.state.transaction(op)
        return handoff_id

    def load(self, handoff_id: str) -> tuple[HandoffEnvelope, str, str]:
        """Return (envelope, digest, state); raises TamperedHandoff if stored text drifted."""
        rows = self.state.query("SELECT envelope, digest, state FROM handoffs WHERE handoff_id=?", (handoff_id,))
        if not rows:
            raise KeyError(handoff_id)
        text, digest, state = rows[0]
        if sha256_text(text) != digest:
            raise TamperedHandoff(handoff_id)
        # Cross-check with the digest sealed into the hash-chained audit log at creation,
        # so rewriting both `envelope` and `digest` columns is still detected.
        sealed = [json.loads(r[0]).get("digest") for r in self.state.query(
            "SELECT details FROM audit_events WHERE action='handoff.create' AND target=?", (handoff_id,))]
        if sealed != [digest]:
            raise TamperedHandoff(f"{handoff_id}: digest differs from audit record")
        envelope = HandoffEnvelope.from_dict(json.loads(text))
        if envelope.canonical() != text:
            raise TamperedHandoff(f"{handoff_id}: non-canonical envelope")
        return envelope, digest, state

    def repo_head(self, handoff_id: str) -> str | None:
        """Repository commit recorded when the handoff was issued (None if not a git checkout)."""
        rows = self.state.query("SELECT repo_head FROM handoffs WHERE handoff_id=?", (handoff_id,))
        stored = str(rows[0][0]) if rows and rows[0][0] else None
        sealed = [json.loads(r[0]).get("repo_head") for r in self.state.query(
            "SELECT details FROM audit_events WHERE action='handoff.create' AND target=?", (handoff_id,))]
        if sealed != [stored]:
            raise TamperedHandoff(f"{handoff_id}: repo_head differs from audit record")
        return stored

    def events(self, handoff_id: str) -> list[tuple[str | None, str, str, str]]:
        rows = self.state.query("SELECT from_state, to_state, actor, reason FROM handoff_events"
                                " WHERE handoff_id=? ORDER BY seq", (handoff_id,))
        return [(r[0], r[1], r[2], r[3]) for r in rows]

    def transition(self, handoff_id: str, new_state: str, actor: str, reason: str,
                   extra: Callable[[sqlite3.Connection], None] | None = None,
                   approval: Approval | None = None) -> None:
        """Move a handoff to `new_state`.

        Owner-final states (accepted/rejected) are authorized *here*, at the only
        code path that writes them, so no public method can skip the check
        (Codex re-review of 79be47b, P1). Without a policy broker they fail closed.
        """
        _, _, current = self.load(handoff_id)
        if new_state not in TRANSITIONS[current]:
            raise HandoffStateError(f"{current} -> {new_state}")
        reason = reason[:500]
        # The reason is sealed in the hash-chained audit entry, not only in handoff_events,
        # so editing the event table is detectable (Codex review 0d4923b2, P2).
        audit: dict[str, Any] = {"from": current, "to": new_state, "reason": reason}
        if new_state in OWNER_FINAL_STATES:
            if self.policy is None:
                raise PolicyDenied("no policy broker configured; owner decisions are disabled")
            self.policy.authorize(self.decision_proposal(handoff_id, new_state == "accepted"), approval)
            audit["approval_id"] = approval.approval_id if approval else None
        now = self._now()

        def op(c: sqlite3.Connection) -> None:
            cur = c.execute("UPDATE handoffs SET state=?, version=version+1, updated_at=?"
                            " WHERE handoff_id=? AND state=?", (new_state, now, handoff_id, current))
            if cur.rowcount != 1:
                raise HandoffStateError("concurrent handoff update")
            c.execute("INSERT INTO handoff_events(handoff_id, from_state, to_state, actor, reason, ts)"
                      " VALUES (?,?,?,?,?,?)", (handoff_id, current, new_state, actor, reason, now))
            self.state.append_audit(c, actor, "handoff.transition", audit, target=handoff_id)
            if extra:
                extra(c)

        self.state.transaction(op)

    def event_mismatches(self, handoff_id: str) -> list[str]:
        """Compare the handoff's transition events with the sealed audit entries.

        Returns human-readable mismatches (empty = consistent). Audit entries written before
        reasons were sealed carry no "reason" key: for those only state and actor are compared,
        and `unsealed_reasons()` counts them so callers can say the reason is unverifiable.
        Call `state.verify_audit_chain()` as well: this check trusts the audit details, the
        chain check is what makes them tamper-evident.
        """
        events = [e for e in self.events(handoff_id) if e[0] is not None]
        audits = self._transition_audits(handoff_id)
        problems: list[str] = []
        if len(events) != len(audits):
            problems.append(f"{len(events)} transition events but {len(audits)} audit entries")
        for i, ((frm, to, actor, reason), (a_actor, det)) in enumerate(zip(events, audits, strict=False)):
            if (frm, to, actor) != (det.get("from"), det.get("to"), a_actor):
                problems.append(f"event {i}: {frm}->{to} by {actor} differs from audit "
                                f"{det.get('from')}->{det.get('to')} by {a_actor}")
            elif "reason" in det and det["reason"] != reason:
                problems.append(f"event {i}: reason differs from the sealed audit reason")
        return problems

    def unsealed_reasons(self, handoff_id: str) -> int:
        """Number of legacy transition audit entries whose reason was not sealed (unverifiable)."""
        return sum(1 for _, det in self._transition_audits(handoff_id) if "reason" not in det)

    def _transition_audits(self, handoff_id: str) -> list[tuple[str, dict[str, Any]]]:
        return [(a["actor"], json.loads(a["details"])) for a in self.state.audit_events()
                if a["target"] == handoff_id and a["action"] == "handoff.transition"]

    def cancel(self, handoff_id: str, actor: str, reason: str) -> None:
        """Withdraw a handoff that has not been returned (issued/exported/waiting).

        Cancelling only removes authority, so it needs no approval, but it must say why:
        the reason goes to the event log and the audit chain. A cancelled handoff cannot
        be reopened and a late report for it is rejected.
        """
        reason = reason.strip()
        if not reason:
            raise ValueError("a cancellation reason is required")
        self.transition(handoff_id, "cancelled", actor, reason)

    def expire_overdue(self) -> list[str]:
        now = self.clock()
        expired = []
        for (hid, exp) in self.state.query("SELECT handoff_id, expires_at FROM handoffs"
                                           " WHERE state IN ('issued','exported','waiting')"):
            if datetime.fromisoformat(exp) <= now:
                self.transition(hid, "expired", "jarvis", "authorization window ended")
                expired.append(hid)
        return expired

    # -- report review -----------------------------------------------------------------
    def ingest_report(self, handoff_id: str, report_text: str, verifier: Verifier | None = None, *,
                      input_checker: Callable[[HandoffEnvelope], list[str]]) -> ReviewOutcome:
        """Review an agent report. `input_checker` returns URIs whose content changed
        since the envelope was issued (e.g. `ContextBuilder.stale_inputs`); it is
        mandatory so that a caller cannot forget to check for changed inputs."""
        envelope, digest, state = self.load(handoff_id)
        if state != "exported":
            raise HandoffStateError(f"handoff is {state}; reports are accepted only for exported handoffs")
        verifier = verifier or NoVerifier()
        try:
            report = parse_report(report_text)
        except ContractError as exc:
            # Never persist an invalid report verbatim: it may contain secrets. Keep only its hash.
            placeholder = f"[not stored: failed contract validation; sha256={sha256_text(report_text)}]"
            return self._finish(handoff_id, "rejected", [f"contract: {exc}"], [], [], None, placeholder)

        reasons: list[str] = []
        fatal = False
        if datetime.fromisoformat(envelope.expires_at) <= self.clock():
            reasons.append("report arrived after the authorization expired")
            fatal = True
        if report.task_id != envelope.task_id:
            reasons.append("task_id does not match the envelope")
            fatal = True
        if report.handoff_digest != digest:
            reasons.append("handoff_digest does not match the issued envelope")
            fatal = True
        if report.agent_id != envelope.target_agent:
            reasons.append(f"report from {report.agent_id}, but handoff was issued to {envelope.target_agent}")
            fatal = True
        if report.external_actions:
            reasons.append(f"external actions are not permitted: {list(report.external_actions)[:5]}")
            fatal = True
        if report.cost_usd is None:
            reasons.append("cost unknown (reported as null)")
        elif report.cost_usd > envelope.max_billable_usd:
            reasons.append(f"reported cost {report.cost_usd} exceeds budget {envelope.max_billable_usd}")
            fatal = True
        if fatal:
            return self._finish(handoff_id, "rejected", reasons, [], [], report.cost_usd, report_text)

        # Inputs changed since issue: the agent worked on (or produced) different content,
        # so test results cannot vouch for the envelope's inputs.
        stale = input_checker(envelope)
        for uri in stale:
            reasons.append(f"input changed since the handoff was issued: {uri}")

        # Claims vs. independent verification of the envelope's own acceptance tests.
        claimed = {t.command: t.exit_code for t in report.observed_tests}
        for test in envelope.acceptance_tests:
            if claimed.get(test) != 0:
                reasons.append(f"agent did not report a passing run of: {test}")
        results: list[VerificationResult] = []
        unsandboxed = getattr(verifier, "isolation", "n/a") == "none"
        if stale:
            reasons.append("verification skipped: inputs are stale")
        elif unsandboxed and "edit_repo" in envelope.allowed_tools:
            reasons.append("verification refused: the agent was allowed to edit the repository, and "
                           "agent-modified code may only run in a sandbox (none is configured)")
        else:
            results = [verifier.verify(test) for test in envelope.acceptance_tests]
        outcomes = {r.outcome for r in results}
        cleanup_unknown = [r.command for r in results if r.cleanup == "unknown"]
        for cmd in cleanup_unknown:
            reasons.append(f"verifier container cleanup unknown (it may still be running): {cmd}")
        if stale:
            verdict = "stale_inputs"
        elif report.status != "completed":
            verdict = "claims_unverified" if report.status == "partial" else "failed_verification"
            reasons.append(f"agent status is {report.status}")
        elif "failed" in outcomes or "timeout" in outcomes:
            verdict = "failed_verification"
        elif (results and outcomes == {"passed"} and not cleanup_unknown
              and not any("did not report" in r for r in reasons)):
            verdict = "verified"
        else:
            verdict = "claims_unverified"
        for r in results:
            if r.outcome != "passed":
                reasons.append(f"verification {r.outcome}: {r.command}")

        staged: list[str] = []
        for mem in report.proposed_memories:
            note_type = mem.note_type if mem.note_type in TYPES else "knowledge"
            try:
                staged.append(self.broker.capture(mem.text, mem.title, source_kind="agent",
                                                  source_uri=f"handoff://{handoff_id}", note_type=note_type))
            except SecretDetected as exc:
                reasons.append(f"proposed memory rejected (secret-like content: {exc.kinds})")
            except (DuplicateContent, ForgottenContent) as exc:
                reasons.append(f"proposed memory skipped: {type(exc).__name__}")
        return self._finish(handoff_id, verdict, reasons, results, staged, report.cost_usd, report_text)

    def _finish(self, handoff_id: str, verdict: str, reasons: list[str], results: list[VerificationResult],
                staged: list[str], cost: float | None, report_text: str) -> ReviewOutcome:
        report_id = str(uuid.uuid4())
        now = self._now()
        detail: dict[str, Any] = {"reasons": reasons, "verifications": [r.__dict__ for r in results],
                                  "staged": staged}

        def store(c: sqlite3.Connection) -> None:
            c.execute("INSERT INTO agent_reports(report_id, handoff_id, report, digest, verdict, reasons, created_at)"
                      " VALUES (?,?,?,?,?,?,?)",
                      (report_id, handoff_id, report_text, sha256_text(report_text), verdict,
                       canonical_json(detail), now))

        self.transition(handoff_id, "returned", "jarvis", f"report reviewed: {verdict}", extra=store)
        return ReviewOutcome(handoff_id, verdict, tuple(reasons), tuple(results), tuple(staged), cost)

    def decision_proposal(self, handoff_id: str, accept: bool) -> ActionProposal:
        """The exact action the owner approves: this handoff, this report, this outcome."""
        _, digest, state = self.load(handoff_id)
        if state != "returned":
            raise HandoffStateError(f"handoff is {state}; only returned handoffs await a decision")
        rows = self.state.query("SELECT digest FROM agent_reports WHERE handoff_id=? ORDER BY created_at DESC"
                                " LIMIT 1", (handoff_id,))
        return ActionProposal("handoff.decide", handoff_id,
                              {"accept": accept, "envelope_digest": digest, "report_digest": rows[0][0]},
                              requested_by="owner-review")

    def owner_decide(self, handoff_id: str, accept: bool, approval: Approval | None, note: str = "") -> None:
        """Record the owner's decision. Requires an owner approval bound to this exact decision.

        Fails closed when no policy broker is configured. Note: an approval minted by code
        running as the same OS user cannot be told apart from the owner's; see
        docs/decisions/ADR-0002-owner-authority-and-test-isolation.md.
        """
        self.transition(handoff_id, "accepted" if accept else "rejected", "owner", note or "owner decision",
                        approval=approval)
