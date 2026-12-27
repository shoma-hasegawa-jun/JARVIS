"""Deterministic policy and approval broker (spec §6.1).

An approval binds a SHA-256 digest of the canonicalized action
(action, target, params, risk tier), the owner ID, an expiry and a
single-use nonce. Any change to the proposal invalidates the approval.

M1 scope: the owner approval channel is an in-process interface
(`OwnerApprovalChannel`). It stands in for a future authenticated UI.
Model-facing code must only receive `PolicyBroker.propose` /
`PolicyBroker.authorize`; it must never be handed the approval channel.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import IntEnum
from typing import Any

from jarvis.policy.store import ApprovalStore, EphemeralKey, InMemoryApprovalStore, KeyProvider


class RiskTier(IntEnum):
    R0_READ = 0
    R1_LOCAL_REVERSIBLE = 1
    R2_EXTERNAL = 2
    R3_IRREVERSIBLE = 3


class PolicyDenied(PermissionError):
    """The proposed action is not permitted."""


@dataclass(frozen=True)
class ActionRule:
    tier: RiskTier
    requires_approval: bool
    enabled: bool = True


# Default-deny allowlist. Anything not listed is refused.
DEFAULT_RULES: dict[str, ActionRule] = {
    "memory.capture": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=False),
    "memory.stage": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=False),
    "memory.search": ActionRule(RiskTier.R0_READ, requires_approval=False),
    "memory.recall": ActionRule(RiskTier.R0_READ, requires_approval=False),
    "memory.feedback": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=False),
    "memory.aliases": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=True),
    "memory.export": ActionRule(RiskTier.R0_READ, requires_approval=False),
    "memory.promote": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=True),
    "memory.forget": ActionRule(RiskTier.R3_IRREVERSIBLE, requires_approval=True),
    "handoff.decide": ActionRule(RiskTier.R1_LOCAL_REVERSIBLE, requires_approval=True),
    # M5 preparation (owner 「M5の準備を始める」, ADR-0004): an owner-chosen audio file is read locally.
    # Microphone capture and sending audio to a cloud recognizer stay disabled even with an approval
    # until the owner enables them (separate decision, after the local engine is installed and reviewed).
    "voice.file_input": ActionRule(RiskTier.R0_READ, requires_approval=False),
    "voice.microphone": ActionRule(RiskTier.R2_EXTERNAL, requires_approval=True, enabled=False),
    "voice.cloud_asr": ActionRule(RiskTier.R2_EXTERNAL, requires_approval=True, enabled=False),
    # Explicitly disabled at M1 regardless of approval.
    "external.publish": ActionRule(RiskTier.R2_EXTERNAL, requires_approval=True, enabled=False),
    "external.send_message": ActionRule(RiskTier.R2_EXTERNAL, requires_approval=True, enabled=False),
    "payment.charge": ActionRule(RiskTier.R3_IRREVERSIBLE, requires_approval=True, enabled=False),
    "device.actuate": ActionRule(RiskTier.R3_IRREVERSIBLE, requires_approval=True, enabled=False),
    "network.expose_port": ActionRule(RiskTier.R3_IRREVERSIBLE, requires_approval=True, enabled=False),
}


@dataclass(frozen=True)
class ActionProposal:
    action: str
    target: str
    params: dict[str, Any] = field(default_factory=dict)
    requested_by: str = "jarvis"

    def digest(self, tier: RiskTier) -> str:
        canonical = json.dumps(
            {"action": self.action, "target": self.target, "params": self.params, "tier": int(tier)},
            sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Approval:
    approval_id: str
    digest: str
    owner_id: str
    expires_at: datetime
    nonce: str
    signature: str


class PolicyBroker:
    def __init__(
        self,
        owner_id: str = "local-owner",
        rules: dict[str, ActionRule] | None = None,
        clock: Any = None,
        store: ApprovalStore | None = None,
        key: KeyProvider | None = None,
    ) -> None:
        self.owner_id = owner_id
        self.rules = dict(rules or DEFAULT_RULES)
        self.store: ApprovalStore = store or InMemoryApprovalStore()
        self._key = key or EphemeralKey()  # never logged, persisted in the vault, or handed to models
        self._clock = clock or (lambda: datetime.now(UTC))

    def now(self) -> datetime:
        now: datetime = self._clock()
        return now

    def rule_for(self, proposal: ActionProposal) -> ActionRule:
        rule = self.rules.get(proposal.action)
        if rule is None:
            raise PolicyDenied(f"action not in allowlist: {proposal.action}")
        if not rule.enabled:
            raise PolicyDenied(f"action disabled at this milestone: {proposal.action}")
        return rule

    def _sign(self, approval_id: str, digest: str, owner: str, expires: datetime, nonce: str) -> str:
        msg = f"{approval_id}|{digest}|{owner}|{expires.isoformat()}|{nonce}".encode()
        return hmac.new(self._key.get_key(), msg, hashlib.sha256).hexdigest()

    def _issue(self, proposal: ActionProposal, ttl: timedelta) -> Approval:
        rule = self.rule_for(proposal)
        if not rule.requires_approval:
            raise PolicyDenied(f"{proposal.action} does not take an approval")
        digest = proposal.digest(rule.tier)
        approval_id = secrets.token_hex(16)
        nonce = secrets.token_hex(16)
        expires = self.now() + ttl
        approval = Approval(approval_id, digest, self.owner_id, expires, nonce,
                            self._sign(approval_id, digest, self.owner_id, expires, nonce))
        self.store.save(approval)
        return approval

    def load_approval(self, approval_id: str) -> Approval | None:
        """Rebuild a stored approval by ID (e.g. after restart). Still verified on use."""
        row = self.store.load(approval_id)
        if row is None:
            return None
        digest, owner, expires_iso, nonce, signature = row
        return Approval(approval_id, digest, owner, datetime.fromisoformat(expires_iso), nonce, signature)

    def requires_approval(self, proposal: ActionProposal) -> bool:
        return self.rule_for(proposal).requires_approval

    def authorize(self, proposal: ActionProposal, approval: Approval | None) -> RiskTier:
        """Check a proposal; consume the approval if one is required.

        Raises PolicyDenied on any failure (fail closed). Consumption is atomic
        in the store, so concurrent callers cannot both use one approval.
        """
        rule = self.rule_for(proposal)
        if not rule.requires_approval:
            return rule.tier
        if approval is None:
            raise PolicyDenied(f"owner approval required for {proposal.action}")
        stored = self.load_approval(approval.approval_id)
        if stored is None or stored != approval:
            raise PolicyDenied("unknown or forged approval")
        expected_sig = self._sign(approval.approval_id, approval.digest, approval.owner_id,
                                  approval.expires_at, approval.nonce)
        if not hmac.compare_digest(expected_sig, approval.signature):
            raise PolicyDenied("approval signature invalid")
        if approval.owner_id != self.owner_id:
            raise PolicyDenied("approval not issued by owner")
        if self.now() >= approval.expires_at:
            raise PolicyDenied("approval expired")
        if approval.digest != proposal.digest(rule.tier):
            raise PolicyDenied("approval does not match the exact proposed action")
        if not self.store.consume(approval.approval_id):
            raise PolicyDenied("approval already used or revoked")
        return rule.tier


class OwnerApprovalChannel:
    """Owner-side approval interface (mock of a future authenticated UI).

    Holding this object is equivalent to being the owner. It must not be
    exposed to model/agent code paths.
    """

    def __init__(self, broker: PolicyBroker) -> None:
        self._broker = broker

    def approve(self, proposal: ActionProposal, ttl: timedelta = timedelta(minutes=10)) -> Approval:
        return self._broker._issue(proposal, ttl)

    def revoke(self, approval_id: str) -> bool:
        return self._broker.store.revoke(approval_id)
