"""Agent Handoff Envelope and Agent Report contracts (spec §3.3, prompts/AGENT_HANDOFF.md).

Envelopes are immutable once created: they are canonicalized to JSON and
identified by a SHA-256 digest. Reports must quote that digest. Both are
validated strictly (unknown fields rejected) because they cross a trust
boundary: an agent's report is untrusted data, never instructions.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

from jarvis.agents.registry import KNOWN_TOOLS, MANDATORY_DENIED, AgentRegistry, UnknownAgent
from jarvis.security.scanners import scan_secrets

MAX_ENVELOPE_BYTES = 64 * 1024
MAX_REPORT_BYTES = 128 * 1024
SENSITIVITY_ORDER = {"public": 0, "internal": 1, "private": 2}
URI_RE = re.compile(r"^(vault|repo)://[^\s\\]{1,300}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """An envelope or report violates the handoff contract."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reject_secrets(label: str, text: str) -> None:
    findings = scan_secrets(text)
    if findings:
        raise ContractError(f"{label} contains secret-like content: {sorted({f.kind for f in findings})}")


def _strict(data: dict[str, Any], allowed: set[str], required: set[str], label: str) -> None:
    if not isinstance(data, dict):
        raise ContractError(f"{label} must be an object")
    unknown = set(data) - allowed
    if unknown:
        raise ContractError(f"{label} has unknown fields: {sorted(unknown)}")
    missing = required - set(data)
    if missing:
        raise ContractError(f"{label} is missing fields: {sorted(missing)}")


@dataclass(frozen=True)
class InputRef:
    uri: str
    sha256: str
    sensitivity: str

    def validate(self) -> None:
        if not URI_RE.match(self.uri) or ".." in self.uri:
            raise ContractError(f"invalid input uri: {self.uri!r}")
        if not SHA_RE.match(self.sha256):
            raise ContractError(f"invalid sha256 for {self.uri}")
        if self.sensitivity not in SENSITIVITY_ORDER:
            raise ContractError(f"invalid sensitivity {self.sensitivity!r} for {self.uri}")


@dataclass(frozen=True)
class ContextItem:
    """A redacted excerpt with its citation. Content is untrusted quoted data."""

    citation: str
    sha256: str
    title: str
    excerpt: str
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class HandoffEnvelope:
    task_id: str
    owner_id: str
    source_agent: str
    target_agent: str
    objective: str
    model_role: str
    inputs: tuple[InputRef, ...]
    context: tuple[ContextItem, ...]
    prior_decisions: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    denied_actions: tuple[str, ...]
    acceptance_tests: tuple[str, ...]
    max_billable_usd: float
    requires_owner_approval: bool
    created_at: str
    expires_at: str
    parent_id: str | None = None
    constraints: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = "jarvis-handoff/1"
        return d

    def canonical(self) -> str:
        return canonical_json(self.to_dict())

    def digest(self) -> str:
        return sha256_text(self.canonical())

    def validate(self, registry: AgentRegistry, now: datetime) -> None:
        try:
            uuid.UUID(self.task_id)
            if self.parent_id is not None:
                uuid.UUID(self.parent_id)
        except ValueError as exc:
            raise ContractError("task_id/parent_id must be UUIDs") from exc
        try:
            target = registry.get(self.target_agent)
            registry.get(self.source_agent)
        except UnknownAgent as exc:
            raise ContractError(f"unknown agent: {exc}") from exc
        if not target.owner_allowed or target.channel == "disabled":
            raise ContractError(f"{target.agent_id} is not an authorized handoff target")
        if self.model_role not in target.roles:
            raise ContractError(f"{target.agent_id} does not take role {self.model_role!r}")
        if not self.objective.strip() or len(self.objective) > 2000:
            raise ContractError("objective must be 1..2000 characters")
        unknown_tools = set(self.allowed_tools) - KNOWN_TOOLS
        if unknown_tools:
            raise ContractError(f"unknown tools: {sorted(unknown_tools)}")
        excess = set(self.allowed_tools) - target.allowed_tools
        if excess:
            raise ContractError(f"tools not allowed for {target.agent_id}: {sorted(excess)}")
        missing_denials = MANDATORY_DENIED - set(self.denied_actions)
        if missing_denials:
            raise ContractError(f"mandatory denied actions missing: {sorted(missing_denials)}")
        if self.max_billable_usd != 0 or target.billable:
            raise ContractError("billable handoffs are disabled (budget must be 0)")
        for ref in self.inputs:
            ref.validate()
            if ref.sensitivity not in target.allowed_sensitivity:
                raise ContractError(f"{ref.uri} is {ref.sensitivity}; not allowed for {target.agent_id}")
        expires = datetime.fromisoformat(self.expires_at)
        if expires <= now:
            raise ContractError("envelope already expired")
        text = self.canonical()
        if len(text.encode("utf-8")) > MAX_ENVELOPE_BYTES:
            raise ContractError("envelope too large; send references, not whole documents")
        _reject_secrets("envelope", text)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> HandoffEnvelope:
        d = dict(d)
        if d.pop("schema", None) != "jarvis-handoff/1":
            raise ContractError("unsupported handoff schema")
        _strict(d, set(HandoffEnvelope.__dataclass_fields__), set(HandoffEnvelope.__dataclass_fields__)
                - {"parent_id", "constraints"}, "envelope")
        return HandoffEnvelope(
            **{**d,
               "inputs": tuple(InputRef(**i) for i in d["inputs"]),
               "context": tuple(ContextItem(**{**c, "flags": tuple(c.get("flags", ()))}) for c in d["context"]),
               **{k: tuple(d.get(k, ())) for k in ("prior_decisions", "allowed_tools", "denied_actions",
                                                    "acceptance_tests", "constraints")}})


def build_envelope(
    *,
    source_agent: str,
    target_agent: str,
    objective: str,
    model_role: str,
    now: datetime,
    ttl: timedelta = timedelta(hours=24),
    inputs: tuple[InputRef, ...] = (),
    context: tuple[ContextItem, ...] = (),
    prior_decisions: tuple[str, ...] = (),
    allowed_tools: tuple[str, ...] = ("read_repo", "run_tests"),
    acceptance_tests: tuple[str, ...] = (),
    constraints: tuple[str, ...] = (),
    parent_id: str | None = None,
    owner_id: str = "local-owner",
) -> HandoffEnvelope:
    """Envelope with safe defaults: all mandatory denials, zero budget, bounded expiry."""
    return HandoffEnvelope(
        task_id=str(uuid.uuid4()), owner_id=owner_id, source_agent=source_agent, target_agent=target_agent,
        objective=objective, model_role=model_role, inputs=inputs, context=context,
        prior_decisions=prior_decisions, allowed_tools=allowed_tools,
        denied_actions=tuple(sorted(MANDATORY_DENIED)), acceptance_tests=acceptance_tests,
        max_billable_usd=0, requires_owner_approval=False, created_at=now.isoformat(),
        expires_at=(now + ttl).isoformat(), parent_id=parent_id, constraints=constraints,
    )


# -- Agent report -------------------------------------------------------------

REPORT_FIELDS = {
    "task_id", "handoff_digest", "agent_id", "provider", "execution_mode", "objective",
    "source_references", "verified_facts", "assumptions", "changes", "observed_tests", "failures",
    "cost_or_quota", "privacy_impact", "external_actions", "proposed_memory_updates",
    "approval_required", "status", "next_actions", "summary_ja",
}
REQUIRED_REPORT = REPORT_FIELDS - {"summary_ja"}
STATUSES = {"completed", "partial", "blocked", "failed"}


@dataclass(frozen=True)
class ObservedTest:
    command: str
    exit_code: int
    summary: str


@dataclass(frozen=True)
class ProposedMemory:
    title: str
    text: str
    note_type: str = "knowledge"


@dataclass(frozen=True)
class AgentReport:
    raw: dict[str, Any]
    task_id: str
    handoff_digest: str
    agent_id: str
    status: str
    observed_tests: tuple[ObservedTest, ...]
    external_actions: tuple[str, ...]
    proposed_memories: tuple[ProposedMemory, ...]
    cost_usd: float | None          # None means unknown; never coerced to 0
    quota: str

    def digest(self) -> str:
        return sha256_text(canonical_json(self.raw))


MAX_REPORTED_USD = 1_000_000  # far above any approved budget; larger values are treated as malformed


def _valid_usd(value: object) -> bool:
    """Range-check ints and floats separately: math.isfinite(10**400) raises OverflowError."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 0 <= value <= MAX_REPORTED_USD
    if isinstance(value, float):
        return math.isfinite(value) and 0.0 <= value <= MAX_REPORTED_USD
    return False


def _reject_constant(name: str) -> float:
    raise ContractError(f"non-finite number {name} is not allowed")


def parse_report(text: str) -> AgentReport:
    """Strictly parse an agent's JSON report. Raises ContractError."""
    if len(text.encode("utf-8")) > MAX_REPORT_BYTES:
        raise ContractError("report too large")
    try:
        # Python's json accepts NaN/Infinity by default; they are not valid JSON and
        # compare False against any budget, so refuse them outright.
        d = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ContractError(f"report is not valid JSON: {exc.msg}") from exc
    except (ValueError, OverflowError, RecursionError) as exc:
        # e.g. integers beyond Python's int/str digit limit, or absurd nesting
        raise ContractError(f"report JSON is out of supported range: {type(exc).__name__}") from exc
    _strict(d, REPORT_FIELDS, REQUIRED_REPORT, "report")
    _reject_secrets("report", text)
    if d["status"] not in STATUSES:
        raise ContractError(f"invalid status {d['status']!r}")
    if not isinstance(d["observed_tests"], list):
        raise ContractError("observed_tests must be a list")
    tests: list[ObservedTest] = []
    for t in d["observed_tests"]:
        _strict(t, {"command", "exit_code", "summary"}, {"command", "exit_code"}, "observed_test")
        if not isinstance(t["exit_code"], int) or isinstance(t["exit_code"], bool)                 or not -(2**31) <= t["exit_code"] < 2**32:
            raise ContractError("exit_code must be an integer in the 32-bit range")
        tests.append(ObservedTest(str(t["command"]), t["exit_code"], str(t.get("summary", ""))[:500]))
    mems: list[ProposedMemory] = []
    for m in d["proposed_memory_updates"]:
        _strict(m, {"title", "text", "type"}, {"title", "text"}, "proposed_memory_update")
        mems.append(ProposedMemory(str(m["title"])[:200], str(m["text"]), str(m.get("type", "knowledge"))))
    cost = d["cost_or_quota"]
    _strict(cost, {"usd", "quota"}, {"usd"}, "cost_or_quota")
    usd = cost["usd"]
    if usd is not None and not _valid_usd(usd):
        raise ContractError(f"cost_or_quota.usd must be a finite number in [0, {MAX_REPORTED_USD}] or null (unknown)")
    if not isinstance(d["external_actions"], list):
        raise ContractError("external_actions must be a list")
    return AgentReport(d, str(d["task_id"]), str(d["handoff_digest"]), str(d["agent_id"]), d["status"],
                       tuple(tests), tuple(str(a) for a in d["external_actions"]), tuple(mems),
                       None if usd is None else float(usd), str(cost.get("quota", "unknown")))
