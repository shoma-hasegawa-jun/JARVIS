"""Provider registry and router (spec §3) — interfaces and mocks only at M1.

The router selects among *already authorized* providers. It cannot grant
permissions and never enables billing. Unknown quotas stay "unknown".
No network code exists in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from jarvis.providers.health import ProviderHealth


class Readiness(str, Enum):
    NOT_CONFIGURED = "not_configured"
    CONFIGURED = "configured"
    AUTHENTICATED = "authenticated"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class BudgetPolicy:
    billable_enabled: bool = False
    daily_usd_cap: float = 0.0
    monthly_usd_cap: float = 0.0
    auto_top_up: bool = False


@dataclass
class ProviderSpec:
    name: str
    kind: str  # supervised_cli | runtime_api | local | mock
    billable: bool
    readiness: Readiness = Readiness.NOT_CONFIGURED
    owner_allowed: bool = False
    allowed_sensitivity: frozenset[str] = frozenset({"public"})
    task_types: frozenset[str] = frozenset()
    quota: str = "unknown"
    notes: str = ""


# Registry reflects spec §3.1. Nothing real is configured at M1.
DEFAULT_REGISTRY: tuple[ProviderSpec, ...] = (
    ProviderSpec("no_model", "local", False, Readiness.AUTHENTICATED, True,
                 frozenset({"public", "internal", "private"}),
                 frozenset({"deterministic", "index", "search", "summary_stub"}), "n/a"),
    ProviderSpec("mock_llm", "mock", False, Readiness.AUTHENTICATED, True,
                 frozenset({"public", "internal", "private"}),
                 frozenset({"summary_stub", "chat_stub"}), "n/a", "Deterministic test double"),
    ProviderSpec("claude_code", "supervised_cli", False, notes="Interactive, owner-supervised; not a runtime API"),
    ProviderSpec("codex", "supervised_cli", False, notes="Interactive, owner-supervised; not a runtime API"),
    ProviderSpec("gemini_cli", "supervised_cli", False, notes="Google AI Pro quota unverified"),
    ProviderSpec("hermes_agent", "supervised_cli", True, notes="Backing model/provider not chosen; may bill"),
    ProviderSpec("muse_code", "supervised_cli", False, notes="Availability unverified"),
    ProviderSpec("meta_model_api", "runtime_api", True, notes="Billable; disabled"),
    ProviderSpec("muse_consumer", "human_in_loop", False, notes="Consumer product; no assumed API"),
)


class RoutingError(RuntimeError):
    pass


@dataclass(frozen=True)
class RouteDecision:
    provider: str
    reason: str
    rejected: dict[str, str] = field(default_factory=dict)


class TextProvider(Protocol):
    name: str

    def complete(self, prompt: str) -> str: ...


class MockLLM:
    name = "mock_llm"

    def complete(self, prompt: str) -> str:
        return f"[mock_llm] received {len(prompt)} chars; no model was called."


class ProviderRouter:
    def __init__(self, registry: tuple[ProviderSpec, ...] = DEFAULT_REGISTRY,
                 budget: BudgetPolicy = BudgetPolicy(), health: ProviderHealth | None = None) -> None:
        self.registry = {p.name: p for p in registry}
        self.budget = budget
        self.health = health

    def route(self, task_type: str, sensitivity: str, preferred: tuple[str, ...] = ()) -> RouteDecision:
        order = list(preferred) + [n for n in self.registry if n not in preferred]
        rejected: dict[str, str] = {}
        for name in order:
            spec = self.registry.get(name)
            if spec is None:
                rejected[name] = "unknown provider"
                continue
            reason = self._reject_reason(spec, task_type, sensitivity)
            if reason:
                rejected[name] = reason
                continue
            return RouteDecision(name, "first authorized provider in preference order", rejected)
        raise RoutingError(f"no authorized provider for {task_type}/{sensitivity}: {rejected}")

    def _reject_reason(self, spec: ProviderSpec, task_type: str, sensitivity: str) -> str | None:
        if spec.billable and not (self.budget.billable_enabled and self.budget.daily_usd_cap > 0):
            return "billable provider while billing disabled (cap 0)"
        if not spec.owner_allowed:
            return "not allowed by owner"
        if spec.readiness is not Readiness.AUTHENTICATED:
            return f"readiness={spec.readiness.value}"
        if sensitivity not in spec.allowed_sensitivity:
            return f"sensitivity {sensitivity} not allowed"
        if task_type not in spec.task_types:
            return f"task type {task_type} unsupported"
        if self.health is not None:
            status = self.health.status(spec.name)
            if not status.usable:
                return f"{status.state}: {status.reason}"
        return None
