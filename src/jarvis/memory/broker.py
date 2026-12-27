"""Memory Broker: the only normal path to durable vault knowledge (spec §4.3).

Lifecycle (M1):
    capture  -> 00-Inbox/<id>.md        status=untrusted   (no approval)
    stage    -> 90-Quarantine/<id>.md   status=proposed    (validated, rescanned)
    promote  -> 03-Knowledge/<id>.md    status=approved    (owner approval, bound to hash)
    search   -> approved notes only, with path + hash citation
    export   -> JSON bundle outside the vault
    forget   -> file + index removed, hash tombstone blocks reimport (owner approval)

Note text is data. Nothing here interprets body text as an instruction.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jarvis.memory.frontmatter import (
    MalformedNote,
    content_hash,
    normalize_aliases,
    normalize_body,
    parse_note,
    render_note,
)
from jarvis.policy.broker import ActionProposal, Approval, PolicyBroker
from jarvis.security.paths import PathPolicyError, VaultFS, is_reparse_point
from jarvis.security.scanners import scan_injection, scan_secrets
from jarvis.storage.atomic import atomic_write_text, exclusive_lock
from jarvis.storage.index import DocRow, RevisionConflict, StateStore, utcnow

MAX_CAPTURE_BYTES = 64 * 1024

VAULT_DIRS = (
    "00-Inbox", "01-Profile", "02-Projects", "03-Knowledge", "04-Decisions", "05-Preferences",
    "06-Tasks", "07-Agent-Runs", "08-Skills", "09-SNS", "10-Reviews", "90-Quarantine", "99-Archive",
)
STATUS_DIR = {"untrusted": "00-Inbox", "proposed": "90-Quarantine", "approved": "03-Knowledge"}

_PII = (
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    re.compile(r"\b0\d{1,4}-\d{1,4}-\d{3,4}\b"),
)


class MemoryError_(RuntimeError):
    """Base class for broker errors (underscore avoids shadowing builtin)."""


class SecretDetected(MemoryError_):
    def __init__(self, kinds: list[str]) -> None:
        super().__init__(f"secret-like content rejected: {sorted(set(kinds))}")
        self.kinds = sorted(set(kinds))


class DuplicateContent(MemoryError_):
    def __init__(self, existing_id: str) -> None:
        super().__init__(f"duplicate of {existing_id}")
        self.existing_id = existing_id


class ForgottenContent(MemoryError_):
    """Content matches a tombstone; reimport is blocked."""


class EditConflict(MemoryError_):
    """The note changed since it was reviewed."""


class NotFound(MemoryError_):
    pass


class InvalidState(MemoryError_):
    pass


@dataclass(frozen=True)
class JarvisPaths:
    root: Path

    @property
    def vault(self) -> Path:
        return self.root / "vault"

    @property
    def db(self) -> Path:
        return self.root / "state" / "jarvis.db"

    @property
    def locks(self) -> Path:
        return self.root / "state" / "locks"

    @property
    def exports(self) -> Path:
        return self.root / "exports"

    @property
    def backups(self) -> Path:
        return self.root / "backups"


@dataclass(frozen=True)
class ReviewPacket:
    """What the owner sees before approving a promotion."""

    doc_id: str
    title: str
    body: str
    content_hash: str
    revision: int
    flags: list[str]
    source_kind: str
    source_uri: str | None
    aliases: tuple[str, ...] = ()

    def proposal(self) -> ActionProposal:
        params: dict[str, Any] = {"content_hash": self.content_hash, "revision": self.revision}
        if self.aliases:  # aliases change what a note is found by, so the owner approves them too
            params["aliases"] = list(self.aliases)
        return ActionProposal("memory.promote", self.doc_id, params, requested_by="owner-review")


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    vault_path: str
    content_hash: str
    snippet: str
    flags: list[str] = field(default_factory=list)
    stale: bool = False

    def citation(self) -> str:
        return f"vault://{self.vault_path}#sha256={self.content_hash[:12]}"


@dataclass(frozen=True)
class ForgetReport:
    doc_id: str
    removed_path: str
    tombstoned_hash: str
    residual_copies: list[str]
    note: str


def _check_id(doc_id: str) -> str:
    try:
        canonical = str(uuid.UUID(doc_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise PathPolicyError("document id must be a UUID") from exc
    if canonical != doc_id:
        raise PathPolicyError("document id must be canonical lowercase UUID")
    return canonical


def _fts_title(title: str, aliases: tuple[str, ...] | list[str]) -> str:
    """The index's title column: the title plus approved aliases, one per line."""
    return "\n".join([title, *aliases])


def _classify_sensitivity(text: str, requested: str) -> str:
    if requested == "secret":
        raise SecretDetected(["declared_secret"])
    if requested == "private" or any(p.search(text) for p in _PII):
        return "private"
    return requested


class MemoryBroker:
    def __init__(self, paths: JarvisPaths, policy: PolicyBroker, actor: str = "jarvis") -> None:
        self.paths = paths
        self.policy = policy
        self.actor = actor
        self.fs = VaultFS(paths.vault)
        self.state = StateStore(paths.db)
        self._capture_lock = threading.Lock()
        self._init_vault()

    def close(self) -> None:
        self.state.close()

    # -- setup ------------------------------------------------------------
    def _init_vault(self) -> None:
        for d in VAULT_DIRS:
            self.fs.resolve(d).mkdir(parents=True, exist_ok=True)
        index = self.fs.resolve("INDEX.md")
        if not index.exists():
            atomic_write_text(index, "# JARVIS Demo Vault\n\nIsolated demonstration vault. Not personal data.\n")

    def _lock(self, doc_id: str) -> contextlib.AbstractContextManager[None]:
        return exclusive_lock(self.paths.locks, doc_id)

    def _note_path(self, status: str, doc_id: str) -> tuple[str, Path]:
        rel = f"{STATUS_DIR[status]}/{doc_id}.md"
        return rel, self.fs.resolve(rel)

    def _read(self, rel: str) -> tuple[dict[str, Any], str]:
        path = self.fs.resolve(rel)
        if not path.is_file():
            raise NotFound(rel)
        return parse_note(path.read_text(encoding="utf-8"))

    def _reject_secrets(self, text: str, target: str) -> None:
        findings = scan_secrets(text)
        if findings:
            kinds = [f.kind for f in findings]
            # Record only the kinds, never the matched value.
            self.state.audit(self.actor, "memory.secret_rejected", target, {"kinds": sorted(set(kinds))})
            raise SecretDetected(kinds)

    # -- capture ------------------------------------------------------------
    def capture(
        self,
        text: str,
        title: str,
        *,
        source_kind: str = "owner",
        source_uri: str | None = None,
        sensitivity: str = "internal",
        note_type: str = "knowledge",
        project: str | None = None,
        aliases: list[str] | None = None,
    ) -> str:
        self.policy.authorize(ActionProposal("memory.capture", "inbox"), None)
        if len((text + title).encode("utf-8")) > MAX_CAPTURE_BYTES:
            raise MemoryError_("capture exceeds size limit")
        alias_list = normalize_aliases(aliases)
        self._reject_secrets(f"{title}\n{text}\n" + "\n".join(alias_list), "inbox")
        title = " ".join(title.split())[:200] or "untitled"
        body = normalize_body(text)
        h = content_hash(body)
        flags = scan_injection(f"{title}\n{body}\n" + "\n".join(alias_list))
        sens = _classify_sensitivity(body, sensitivity)

        with self._capture_lock:  # serialize dedupe check + insert within this process
            if self.state.is_tombstoned(h):
                self.state.audit(self.actor, "memory.reimport_blocked", "inbox", {"content_hash": h})
                raise ForgottenContent(h)
            existing = self.state.find_by_hash(h)
            if existing:
                raise DuplicateContent(existing.id)
            doc_id = str(uuid.uuid4())
            meta: dict[str, Any] = {
                "id": doc_id, "title": title, "type": note_type, "status": "untrusted",
                "source_kind": source_kind, "source_uri": source_uri, "source_date": None,
                "captured_at": utcnow(), "verified_at": None, "confidence": "unverified",
                "sensitivity": sens, "share_scope": ["local-owner"], "project": project,
                "content_hash": h, "revision": 1, "reviewer": None, "review_at": None,
                "expires_at": None, "flags": flags,
            }
            if alias_list:
                meta["aliases"] = alias_list
            rel, path = self._note_path("untrusted", doc_id)
            atomic_write_text(path, render_note(meta, body))
            try:
                self.state.insert_document(
                    DocRow(doc_id, rel, "untrusted", title, h, 1, sens),
                    (self.actor, "memory.capture", {"content_hash": h, "flags": flags, "source_kind": source_kind}),
                )
            except Exception as exc:
                path.unlink(missing_ok=True)  # keep vault and index consistent
                if "UNIQUE" in str(exc):  # race with another process
                    dup = self.state.find_by_hash(h)
                    raise DuplicateContent(dup.id if dup else "unknown") from exc
                raise
        return doc_id

    # -- stage --------------------------------------------------------------
    def stage(self, doc_id: str) -> ReviewPacket:
        doc_id = _check_id(doc_id)
        self.policy.authorize(ActionProposal("memory.stage", doc_id), None)
        with self._lock(doc_id):
            row = self.state.get(doc_id)
            if row is None:
                raise NotFound(doc_id)
            if row.status != "untrusted":
                raise InvalidState(f"cannot stage from status {row.status}")
            try:
                meta, body = self._read(row.vault_path)
            except MalformedNote as exc:
                self.state.audit(self.actor, "memory.malformed", doc_id, {"error": str(exc)[:200]})
                raise
            if meta["id"] != doc_id:
                raise MalformedNote("frontmatter id does not match index")
            # Content in the inbox is untrusted: ignore any status/reviewer it claims.
            # Aliases the owner typed in Obsidian are kept, but rescanned like the body.
            alias_list = normalize_aliases(meta.get("aliases"))
            self._reject_secrets(f"{meta.get('title', '')}\n{body}\n" + "\n".join(alias_list), doc_id)
            body = normalize_body(body)
            h = content_hash(body)
            revision = row.revision
            if h != row.content_hash:  # edited by a human in the inbox
                if self.state.is_tombstoned(h):
                    raise ForgottenContent(h)
                other = self.state.find_by_hash(h)
                if other and other.id != doc_id:
                    raise DuplicateContent(other.id)
                revision += 1
            title = str(meta.get("title") or row.title)
            flags = scan_injection(f"{title}\n{body}\n" + "\n".join(alias_list))
            meta.update({
                "status": "proposed", "content_hash": h, "revision": revision, "flags": flags,
                "reviewer": None, "review_at": None, "verified_at": None,
                "sensitivity": _classify_sensitivity(body, row.sensitivity),
            })
            if alias_list:
                meta["aliases"] = alias_list
            else:
                meta.pop("aliases", None)
            new_rel, new_path = self._note_path("proposed", doc_id)
            atomic_write_text(new_path, render_note(meta, body))
            try:
                self.state.update_document(
                    DocRow(doc_id, new_rel, "proposed", title, h, revision, meta["sensitivity"]),
                    row.revision,
                    (self.actor, "memory.stage", {"content_hash": h, "revision": revision, "flags": flags}),
                )
            except BaseException:
                new_path.unlink(missing_ok=True)
                raise
            self.fs.resolve(row.vault_path).unlink(missing_ok=True)
        return ReviewPacket(doc_id, title, body, h, revision, flags, meta["source_kind"], meta.get("source_uri"),
                            tuple(alias_list))

    def review_packet(self, doc_id: str) -> ReviewPacket:
        doc_id = _check_id(doc_id)
        row = self.state.get(doc_id)
        if row is None or row.status != "proposed":
            raise InvalidState("document is not awaiting review")
        meta, body = self._read(row.vault_path)
        return ReviewPacket(doc_id, row.title, body, content_hash(body), row.revision,
                            list(meta.get("flags") or []), meta["source_kind"], meta.get("source_uri"),
                            tuple(normalize_aliases(meta.get("aliases"))))

    # -- promote ------------------------------------------------------------
    def promote(self, packet: ReviewPacket, approval: Approval | None, reviewer: str = "local-owner") -> str:
        doc_id = _check_id(packet.doc_id)
        self.policy.authorize(packet.proposal(), approval)
        with self._lock(doc_id):
            row = self.state.get(doc_id)
            if row is None:
                raise NotFound(doc_id)
            if row.status != "proposed":
                raise InvalidState(f"cannot promote from status {row.status}")
            meta, body = self._read(row.vault_path)
            current = content_hash(body)
            current_aliases = tuple(normalize_aliases(meta.get("aliases")))
            if (current != packet.content_hash or row.revision != packet.revision or row.content_hash != current
                    or current_aliases != packet.aliases):
                self.state.audit(self.actor, "memory.promote_conflict", doc_id,
                                 {"reviewed_hash": packet.content_hash, "current_hash": current,
                                  "aliases_changed": current_aliases != packet.aliases})
                raise EditConflict(doc_id)
            now = utcnow()
            meta.update({"status": "approved", "reviewer": reviewer, "review_at": now})
            new_rel, new_path = self._note_path("approved", doc_id)
            atomic_write_text(new_path, render_note(meta, body))
            try:
                self.state.update_document(
                    DocRow(doc_id, new_rel, "approved", row.title, current, row.revision, row.sensitivity),
                    row.revision,
                    (reviewer, "memory.promote", {"content_hash": current, "revision": row.revision,
                                                  "aliases": list(current_aliases)}),
                    fts_body=normalize_body(body), fts_title=_fts_title(row.title, current_aliases),
                )
            except RevisionConflict as exc:
                new_path.unlink(missing_ok=True)
                raise EditConflict(doc_id) from exc
            self.fs.resolve(row.vault_path).unlink(missing_ok=True)
        return new_rel

    # -- aliases on approved notes -------------------------------------------------
    def aliases_proposal(self, doc_id: str, aliases: list[str]) -> ActionProposal:
        """What the owner approves to replace the aliases of an approved note."""
        doc_id = _check_id(doc_id)
        row = self.state.get(doc_id)
        if row is None or row.status != "approved":
            raise InvalidState("aliases can be set here only on approved notes")
        alias_list = normalize_aliases(aliases)
        return ActionProposal("memory.aliases", doc_id, {"content_hash": row.content_hash,
                                                         "revision": row.revision, "aliases": alias_list},
                              requested_by="owner-review")

    def set_aliases(self, proposal: ActionProposal, approval: Approval | None) -> list[str]:
        """Replace an approved note's aliases (frontmatter and index). Body and hash stay unchanged.

        Aliases decide what a note is *found by*, so they need an owner approval bound to the exact
        list and the note's current hash. Aliases edited directly in an approved file are ignored
        by recall until approved through here.
        """
        if proposal.action != "memory.aliases":
            raise InvalidState("not an aliases proposal")
        self.policy.authorize(proposal, approval)
        doc_id = _check_id(proposal.target)
        alias_list = normalize_aliases(proposal.params["aliases"])
        self._reject_secrets("\n".join(alias_list), doc_id)
        with self._lock(doc_id):
            row = self.state.get(doc_id)
            if row is None or row.status != "approved":
                raise InvalidState("document is not approved memory")
            meta, body = self._read(row.vault_path)
            if (content_hash(body) != row.content_hash or row.content_hash != proposal.params["content_hash"]
                    or row.revision != proposal.params["revision"]):
                raise EditConflict(doc_id)
            previous = normalize_aliases(meta.get("aliases"))
            if alias_list:
                meta["aliases"] = alias_list
            else:
                meta.pop("aliases", None)
            meta["flags"] = scan_injection(f"{row.title}\n{body}\n" + "\n".join(alias_list))
            path = self.fs.resolve(row.vault_path)
            original = path.read_text(encoding="utf-8")
            atomic_write_text(path, render_note(meta, body))
            try:
                self.state.update_document(
                    row, row.revision,
                    ("owner", "memory.aliases", {"previous": previous, "aliases": alias_list}),
                    fts_body=normalize_body(body), fts_title=_fts_title(row.title, alias_list),
                )
            except BaseException:
                atomic_write_text(path, original)  # keep file and index consistent
                raise
        return alias_list

    # -- search ---------------------------------------------------------------
    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        self.policy.authorize(ActionProposal("memory.search", "approved"), None)
        terms = [t for t in query.split() if t][:8]
        hits: list[SearchHit] = []
        for doc_id, snippet in self.state.search(terms, ("approved",), max(1, min(limit, 20))):
            row = self.state.get(doc_id)
            if row is None:
                continue
            stale = False
            flags: list[str] = []
            try:
                meta, body = self._read(row.vault_path)
                stale = content_hash(body) != row.content_hash
                flags = list(meta.get("flags") or [])
            except (MalformedNote, NotFound, PathPolicyError):
                stale = True
            hits.append(SearchHit(doc_id, row.title, row.vault_path, row.content_hash, snippet, flags, stale))
        self.state.audit(self.actor, "memory.search", "approved", {"terms": len(terms), "hits": len(hits)})
        return hits

    def read_approved(self, doc_id: str) -> tuple[DocRow, dict[str, Any], str]:
        """Read one approved note, verifying its hash against the index. Raises on drift."""
        doc_id = _check_id(doc_id)
        row = self.state.get(doc_id)
        if row is None or row.status != "approved":
            raise InvalidState("document is not approved memory")
        meta, body = self._read(row.vault_path)
        if content_hash(body) != row.content_hash:
            raise EditConflict(f"{doc_id} changed outside the broker; re-review before sharing")
        self.state.audit(self.actor, "memory.read", doc_id, {})
        return row, meta, body

    # -- export ---------------------------------------------------------------
    def export(self, doc_id: str) -> Path:
        doc_id = _check_id(doc_id)
        self.policy.authorize(ActionProposal("memory.export", doc_id), None)
        row = self.state.get(doc_id)
        if row is None:
            raise NotFound(doc_id)
        meta, body = self._read(row.vault_path)
        events = [e for e in self.state.audit_events() if e["target"] == doc_id]
        bundle = {"format": "jarvis-memory-export/1", "vault_path": row.vault_path,
                  "frontmatter": meta, "body": body, "audit": events}
        self.paths.exports.mkdir(parents=True, exist_ok=True)
        out = self.paths.exports / f"{doc_id}.json"
        atomic_write_text(out, json.dumps(bundle, ensure_ascii=False, indent=2))
        self.state.audit(self.actor, "memory.export", doc_id, {"file": out.name})
        return out

    # -- forget ---------------------------------------------------------------
    def forget_proposal(self, doc_id: str) -> ActionProposal:
        doc_id = _check_id(doc_id)
        row = self.state.get(doc_id)
        if row is None:
            raise NotFound(doc_id)
        return ActionProposal("memory.forget", doc_id,
                              {"content_hash": row.content_hash, "vault_path": row.vault_path},
                              requested_by="owner-review")

    def forget(self, proposal: ActionProposal, approval: Approval | None) -> ForgetReport:
        if proposal.action != "memory.forget":
            raise InvalidState("not a forget proposal")
        doc_id = _check_id(proposal.target)
        self.policy.authorize(proposal, approval)
        with self._lock(doc_id):
            row = self.state.get(doc_id)
            if row is None:
                raise NotFound(doc_id)
            if row.content_hash != proposal.params.get("content_hash") or row.vault_path != proposal.params.get("vault_path"):
                raise EditConflict(doc_id)
            path = self.fs.resolve(row.vault_path)
            if path.exists() and (is_reparse_point(path) or not path.is_file()):
                raise PathPolicyError("refusing to delete non-regular file")
            self.state.forget_document(doc_id, row.content_hash,
                                       ("local-owner", "memory.forget", {"content_hash": row.content_hash}))
            path.unlink(missing_ok=True)
        residual: list[str] = []
        export_file = self.paths.exports / f"{doc_id}.json"
        if export_file.exists():
            residual.append(str(export_file))
        if self.paths.backups.exists():
            residual += [str(p) for p in sorted(self.paths.backups.iterdir())
                         if p.suffix in (".zip", ".jbak")]
        return ForgetReport(
            doc_id, row.vault_path, row.content_hash, residual,
            "Removed from the active vault and search index; a hash-only tombstone blocks reimport. "
            "Listed exports/backups may still contain the content and must be deleted separately "
            "if desired. External services and earlier AI conversations are not covered.",
        )
