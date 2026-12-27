"""Standard note frontmatter (spec §4.2): parse, validate, serialize."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from typing import Any

import yaml

MAX_FRONTMATTER_BYTES = 8 * 1024

TYPES = {"knowledge", "decision", "project", "preference", "task", "skill", "review", "source"}
STATUSES = {"untrusted", "proposed", "approved", "superseded", "archived"}
SOURCE_KINDS = {"owner", "agent", "website", "note_article", "transcript", "sensor", "official_docs"}
CONFIDENCE = {"unverified", "low", "medium", "high"}
SENSITIVITY = {"public", "internal", "private"}  # "secret" is always rejected

REQUIRED = (
    "id", "type", "status", "source_kind", "captured_at", "confidence",
    "sensitivity", "share_scope", "content_hash", "revision",
)
KEY_ORDER = (
    "id", "title", "type", "status", "source_kind", "source_uri", "source_date",
    "captured_at", "verified_at", "confidence", "sensitivity", "share_scope",
    "project", "content_hash", "revision", "reviewer", "review_at", "expires_at", "flags", "aliases",
)
MAX_ALIASES = 20
MAX_ALIAS_CHARS = 60

_FM_RE = re.compile(r"\A---\n(.*?)\n---\n?(.*)\Z", re.DOTALL)


class MalformedNote(ValueError):
    """Frontmatter missing, unparsable or failing schema validation."""


def normalize_body(body: str) -> str:
    text = unicodedata.normalize("NFC", body.replace("\r\n", "\n").replace("\r", "\n"))
    lines = [ln.rstrip() for ln in text.split("\n")]
    return "\n".join(lines).strip("\n") + "\n"


def content_hash(body: str) -> str:
    return hashlib.sha256(normalize_body(body).encode("utf-8")).hexdigest()


def parse_note(text: str) -> tuple[dict[str, Any], str]:
    text = text.replace("\r\n", "\n")
    text = text.removeprefix("﻿")
    m = _FM_RE.match(text)
    if not m:
        raise MalformedNote("missing frontmatter block")
    raw_fm, body = m.group(1), m.group(2)
    if len(raw_fm.encode("utf-8")) > MAX_FRONTMATTER_BYTES:
        raise MalformedNote("frontmatter too large")
    try:
        meta = yaml.safe_load(raw_fm)
    except yaml.YAMLError as exc:
        raise MalformedNote(f"invalid YAML: {exc.__class__.__name__}") from exc
    if not isinstance(meta, dict):
        raise MalformedNote("frontmatter is not a mapping")
    validate_meta(meta)
    return meta, body


def validate_meta(meta: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise MalformedNote(f"missing keys: {missing}")
    try:
        uuid.UUID(str(meta["id"]))
    except ValueError as exc:
        raise MalformedNote("id is not a UUID") from exc
    checks = (
        ("type", TYPES), ("status", STATUSES), ("source_kind", SOURCE_KINDS),
        ("confidence", CONFIDENCE),
    )
    for key, allowed in checks:
        if meta[key] not in allowed:
            raise MalformedNote(f"invalid {key}: {meta[key]!r}")
    if meta["sensitivity"] == "secret":
        raise MalformedNote("sensitivity 'secret' may never be stored in the vault")
    if meta["sensitivity"] not in SENSITIVITY:
        raise MalformedNote(f"invalid sensitivity: {meta['sensitivity']!r}")
    if not isinstance(meta["revision"], int) or isinstance(meta["revision"], bool) or meta["revision"] < 1:
        raise MalformedNote("revision must be a positive integer")
    if not isinstance(meta["share_scope"], list) or not all(isinstance(s, str) for s in meta["share_scope"]):
        raise MalformedNote("share_scope must be a list of strings")
    if not re.fullmatch(r"[0-9a-f]{64}", str(meta["content_hash"])):
        raise MalformedNote("content_hash must be a sha256 hex digest")
    for key in ("captured_at", "source_date", "verified_at", "review_at", "expires_at"):
        if meta.get(key) is not None and not isinstance(meta[key], str):
            raise MalformedNote(f"{key} must be a quoted string or null")
    if meta.get("aliases") is not None:
        normalize_aliases(meta["aliases"])


def normalize_aliases(value: Any) -> list[str]:
    """Obsidian-style `aliases`: alternative words a note should be found by.

    Returns a cleaned list (NFC, single spaces, de-duplicated, order kept). Raises MalformedNote
    for anything but a short list of short single-line strings.
    """
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]  # Obsidian accepts a bare string
    if not isinstance(value, list) or not all(isinstance(a, str) for a in value):
        raise MalformedNote("aliases must be a list of strings")
    out: list[str] = []
    for a in value:
        a = " ".join(unicodedata.normalize("NFC", a).split())
        if not a:
            continue
        if len(a) > MAX_ALIAS_CHARS:
            raise MalformedNote(f"alias longer than {MAX_ALIAS_CHARS} characters")
        if a not in out:
            out.append(a)
    if len(out) > MAX_ALIASES:
        raise MalformedNote(f"more than {MAX_ALIASES} aliases")
    return out


def render_note(meta: dict[str, Any], body: str) -> str:
    validate_meta(meta)
    ordered = {k: meta[k] for k in KEY_ORDER if k in meta}
    ordered.update({k: v for k, v in meta.items() if k not in ordered})
    fm = yaml.safe_dump(ordered, allow_unicode=True, sort_keys=False, default_flow_style=False)
    return f"---\n{fm}---\n{normalize_body(body)}"
