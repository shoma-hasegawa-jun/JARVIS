"""Targeted, redacted, cited context for handoffs (spec §4.3 "Retrieve").

Only approved memory is shared, filtered by the target agent's allowed
sensitivity, redacted for the destination, size-capped, and cited with
path + hash so the receiver (and the owner) can see exactly what was sent.
Repository inputs are path-policed and hashed so stale inputs are detected.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from jarvis.agents.envelope import ContextItem, HandoffEnvelope, InputRef
from jarvis.agents.registry import AgentProfile
from jarvis.memory.broker import EditConflict, InvalidState, MemoryBroker
from jarvis.security.paths import PathPolicyError, VaultFS, validate_relative
from jarvis.security.scanners import scan_secrets

MAX_REPO_FILE_BYTES = 512 * 1024
_REPO_DENY_PREFIXES = (".git/", ".venv/", "var/", "state/", "backups/", "exports/")
_REPO_DENY_NAMES = re.compile(r"(?i)(^|/)(\.env(\..*)?|.*\.(key|pem|db|db-wal|db-shm|jbak|zip))$")
_PII = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("phone", re.compile(r"\b0\d{1,4}-\d{1,4}-\d{3,4}\b")),
)


def redact(text: str) -> tuple[str, list[str]]:
    """Mask secrets and direct identifiers. Returns (text, kinds redacted)."""
    kinds: list[str] = []
    spans: list[list[int]] = []
    for f in sorted(scan_secrets(text), key=lambda f: f.start):
        kinds.append(f.kind)
        if spans and f.start <= spans[-1][1]:  # merge overlapping matches
            spans[-1][1] = max(spans[-1][1], f.end)
        else:
            spans.append([f.start, f.end])
    for start, end in reversed(spans):
        text = text[:start] + "[REDACTED:secret]" + text[end:]
    for kind, pattern in _PII:
        text, n = pattern.subn(f"[REDACTED:{kind}]", text)
        kinds += [kind] * n
    return text, sorted(set(kinds))


@dataclass(frozen=True)
class ContextPack:
    items: tuple[ContextItem, ...]
    inputs: tuple[InputRef, ...]
    excluded: tuple[str, ...]  # human-readable reasons, shown to the owner


class ContextBuilder:
    def __init__(self, broker: MemoryBroker, repo_root: Path) -> None:
        self.broker = broker
        self.repo = VaultFS(repo_root)

    # -- repository inputs ----------------------------------------------------
    @staticmethod
    def _denied(rel_posix: str) -> bool:
        # Windows (and default macOS) paths are case-insensitive: compare case-folded.
        folded = rel_posix.casefold()
        return folded.startswith(_REPO_DENY_PREFIXES) or bool(_REPO_DENY_NAMES.search(folded))

    def repo_input(self, rel: str) -> InputRef:
        parts = validate_relative(rel)
        norm = "/".join(parts)
        if self._denied(norm):
            raise PathPolicyError(f"repository path is not shareable: {norm}")
        path = self.repo.resolve(norm)
        if not path.is_file():
            raise FileNotFoundError(norm)
        # Re-check the path as the OS resolved it (canonical case, 8.3 short names expanded),
        # so aliases such as "VAR~1/x" cannot reach a denied directory.
        real = path.resolve(strict=True).relative_to(self.repo.root).as_posix()
        if self._denied(real):
            raise PathPolicyError(f"repository path is not shareable: {norm}")
        data = path.read_bytes()
        if len(data) > MAX_REPO_FILE_BYTES:
            raise PathPolicyError(f"{norm} is too large to reference")
        if scan_secrets(data.decode("utf-8", errors="replace")):
            raise PathPolicyError(f"{norm} contains secret-like content; not shareable")
        return InputRef(f"repo://{norm}", hashlib.sha256(data).hexdigest(), "internal")

    # -- memory context ---------------------------------------------------------
    def pack(self, query: str, target: AgentProfile, *, limit: int = 5, max_chars: int = 600) -> ContextPack:
        items: list[ContextItem] = []
        inputs: list[InputRef] = []
        excluded: list[str] = []
        for hit in self.broker.search(query, limit=limit):
            if hit.stale:
                excluded.append(f"{hit.citation()}: changed since approval")
                continue
            try:
                row, meta, body = self.broker.read_approved(hit.doc_id)
            except (EditConflict, InvalidState) as exc:
                excluded.append(f"{hit.citation()}: {exc}")
                continue
            if row.sensitivity not in target.allowed_sensitivity:
                excluded.append(f"{hit.citation()}: {row.sensitivity} not allowed for {target.agent_id}")
                continue
            text, kinds = redact(body.strip())
            if len(text) > max_chars:
                text = text[: max_chars - 1] + "…"
            flags = tuple(sorted(set(meta.get("flags") or []) | {f"redacted:{k}" for k in kinds}))
            items.append(ContextItem(hit.citation(), row.content_hash, row.title, text, flags))
            inputs.append(InputRef(f"vault://{row.vault_path}", row.content_hash, row.sensitivity))
        return ContextPack(tuple(items), tuple(inputs), tuple(excluded))

    # -- staleness ----------------------------------------------------------------
    def stale_inputs(self, envelope: HandoffEnvelope) -> list[str]:
        """Return URIs whose current content no longer matches the envelope hash."""
        stale: list[str] = []
        for ref in envelope.inputs:
            scheme, _, rel = ref.uri.partition("://")
            try:
                if scheme == "repo":
                    current = self.repo_input(rel).sha256
                else:
                    doc_id = Path(rel).stem
                    current = self.broker.read_approved(doc_id)[0].content_hash
            except (OSError, PathPolicyError, EditConflict, InvalidState, ValueError):
                stale.append(ref.uri)
                continue
            if current != ref.sha256:
                stale.append(ref.uri)
        return stale
