"""Provider health, usage counters and local owner notifications (spec §3.2 step 5).

Health is event-sourced from `provider_events` so it survives restarts and
every status can be explained by observed events:

- temporary failures (rate_limit, unavailable, timeout, quota_exhausted with a
  known reset time) put the provider in `cooling_down` until the reported
  `retry_after`, else an exponential backoff (60 s doubling, capped at 1 h);
- blocking failures (permission_denied, billing_disabled, quota_exhausted
  without a reset time) put it in `blocked` until the **owner** resets it.
  Nothing here can enable billing or widen permissions.

Usage with unknown cost is stored as NULL and summed as "unknown", never 0.
Notifications are local rows only; nothing is sent off the machine.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from jarvis.storage.index import StateStore

TEMPORARY = {"rate_limit", "unavailable", "timeout"}
BLOCKING = {"permission_denied", "billing_disabled"}
FAILURE_KINDS = TEMPORARY | BLOCKING | {"quota_exhausted"}
BASE_BACKOFF = timedelta(seconds=60)
MAX_BACKOFF = timedelta(hours=1)


@dataclass(frozen=True)
class HealthStatus:
    provider: str
    state: str                    # available | cooling_down | blocked
    reason: str | None = None
    until: datetime | None = None

    @property
    def usable(self) -> bool:
        return self.state == "available"


@dataclass(frozen=True)
class UsageSummary:
    provider: str
    calls: int
    known_usd: float
    unknown_cost_calls: int

    @property
    def total(self) -> str:
        if self.unknown_cost_calls:
            return f"unknown (≥ ${self.known_usd:.4f} known, {self.unknown_cost_calls} call(s) without cost)"
        return f"${self.known_usd:.4f}"


class ProviderHealth:
    def __init__(self, state: StateStore, clock: Callable[[], datetime] | None = None) -> None:
        self.state = state
        self.clock = clock or (lambda: datetime.now(UTC))

    def _event(self, provider: str, kind: str, detail: str, retry_after: datetime | None, actor: str) -> None:
        now = self.clock().isoformat()

        def op(c: sqlite3.Connection) -> None:
            c.execute("INSERT INTO provider_events(provider, kind, detail, retry_after, observed_at)"
                      " VALUES (?,?,?,?,?)",
                      (provider, kind, detail[:500], retry_after.isoformat() if retry_after else None, now))
            self.state.append_audit(c, actor, f"provider.{kind}", {"detail": detail[:200]}, target=provider)

        self.state.transaction(op)

    def record_failure(self, provider: str, kind: str, detail: str = "",
                       retry_after: datetime | None = None, actor: str = "jarvis") -> HealthStatus:
        if kind not in FAILURE_KINDS:
            raise ValueError(f"unknown failure kind {kind!r}")
        self._event(provider, kind, detail, retry_after, actor)
        return self.status(provider)

    def record_success(self, provider: str, detail: str = "") -> None:
        self._event(provider, "success", detail, None, "jarvis")

    def owner_reset(self, provider: str, note: str) -> None:
        """Only the owner clears a block (e.g. after fixing permissions)."""
        self._event(provider, "owner_reset", note or "owner reset", None, "owner")

    def status(self, provider: str) -> HealthStatus:
        rows = self.state.query("SELECT kind, retry_after, observed_at FROM provider_events WHERE provider=?"
                                " ORDER BY seq", (provider,))
        temp_streak = 0
        last_temp: tuple[str, datetime, datetime | None] | None = None
        blocked: str | None = None
        for kind, retry_after, observed in rows:
            at = datetime.fromisoformat(observed)
            ra = datetime.fromisoformat(retry_after) if retry_after else None
            if kind == "owner_reset":
                blocked, temp_streak, last_temp = None, 0, None
            elif kind == "success":
                temp_streak, last_temp = 0, None
            elif kind in BLOCKING or (kind == "quota_exhausted" and ra is None):
                blocked = kind
            else:
                temp_streak += 1
                last_temp = (kind, at, ra)
        if blocked:
            return HealthStatus(provider, "blocked", blocked)
        if last_temp:
            kind, at, ra = last_temp
            until = ra or at + min(BASE_BACKOFF * (2 ** (temp_streak - 1)), MAX_BACKOFF)
            if self.clock() < until:
                return HealthStatus(provider, "cooling_down", kind, until)
        return HealthStatus(provider, "available")

    # -- usage ------------------------------------------------------------------
    def record_usage(self, provider: str, reference: str, usd: float | None, units: str = "") -> None:
        if usd is not None and usd < 0:
            raise ValueError("usd must be non-negative or None (unknown)")
        now = self.clock().isoformat()

        def op(c: sqlite3.Connection) -> None:
            c.execute("INSERT INTO provider_usage(provider, reference, usd, units, observed_at) VALUES (?,?,?,?,?)",
                      (provider, reference, usd, units[:200], now))
            self.state.append_audit(c, "jarvis", "provider.usage", {"usd": usd}, target=provider)

        self.state.transaction(op)

    def usage(self, provider: str) -> UsageSummary:
        rows = self.state.query("SELECT usd FROM provider_usage WHERE provider=?", (provider,))
        known = sum(r[0] for r in rows if r[0] is not None)
        return UsageSummary(provider, len(rows), float(known), sum(1 for r in rows if r[0] is None))


class OwnerNotifications:
    """Local, durable notification inbox for the owner (no external delivery)."""

    def __init__(self, state: StateStore, clock: Callable[[], datetime] | None = None) -> None:
        self.state = state
        self.clock = clock or (lambda: datetime.now(UTC))

    def notify(self, kind: str, subject: str, body: str, reference: str | None = None) -> str:
        nid = str(uuid.uuid4())
        now = self.clock().isoformat()

        def op(c: sqlite3.Connection) -> None:
            c.execute("INSERT INTO owner_notifications(notification_id, kind, subject, body, reference, created_at)"
                      " VALUES (?,?,?,?,?,?)", (nid, kind, subject[:200], body[:2000], reference, now))
            self.state.append_audit(c, "jarvis", "notify.owner", {"kind": kind}, target=nid)

        self.state.transaction(op)
        return nid

    def unread(self) -> list[tuple[str, str, str, str, str | None]]:
        rows = self.state.query("SELECT notification_id, kind, subject, body, reference FROM owner_notifications"
                                " WHERE read_at IS NULL ORDER BY created_at")
        return [(r[0], r[1], r[2], r[3], r[4]) for r in rows]

    def mark_read(self, notification_id: str) -> None:
        self.state.transaction(lambda c: c.execute(
            "UPDATE owner_notifications SET read_at=? WHERE notification_id=?",
            (self.clock().isoformat(), notification_id)))
