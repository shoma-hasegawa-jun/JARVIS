"""Evidence contract in shadow mode (M4 evaluation handoff 2026-11-20, Slice C).

A span binds one cited passage to its source: document id, the note's full content hash, exact character
offsets, the exact quote and the note's sensitivity. Offsets are Python character (code point) indices into the
body exactly as `MemoryBroker.read_approved` returns it, not bytes and not positions in the whitespace-collapsed
display excerpt. A cited excerpt that runs over several paragraphs is several spans; nothing joins them into one
quote across text that was not shown.

Structural validity and semantic sufficiency are different things:
- `validate_span` checks structure only: the note is approved, its hash is unchanged, it is inside the scope,
  the offsets are in range and the quote is exactly the body slice.
- `Support` says whether the required answer elements are covered. Recall has no validated method to decide that
  for arbitrary questions, so at runtime it is always `NOT_ASSESSED`. `assess_from_mapping` turns an explicit,
  hand-authored mapping (requirement -> supporting spans) into a state; it is for evaluator annotations and
  synthetic tests only. A literal quote alone never yields `FULL`.

Shadow mode: recall attaches spans and `NOT_ASSESSED` to each Evidence without changing the status, the
rendering, the evaluation or any threshold.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jarvis.memory.broker import MemoryBroker

SCOPES = ("public", "internal", "private")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


class Support(StrEnum):
    FULL = "full_support"  # every required answer element is supported by a span
    PARTIAL = "partial_support"  # some are; the missing ones are listed
    NONE = "no_support"  # none is (topic similarity alone is this)
    NOT_ASSESSED = "not_assessed"  # nobody checked; neither a positive nor a negative finding


@dataclass(frozen=True)
class EvidenceSpan:
    doc_id: str
    content_hash: str
    start: int
    end: int
    quote: str
    sensitivity: str


@dataclass(frozen=True)
class SupportAssessment:
    state: Support
    supported: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    method: str = "not assessed: no validated semantic method for arbitrary questions"


NOT_ASSESSED = SupportAssessment(Support.NOT_ASSESSED)


def paragraph_spans(body: str) -> list[tuple[int, int]]:
    """(start, end) of every non-blank paragraph, trimmed of surrounding whitespace, in body offsets.
    Paragraphs are separated exactly as recall's excerpt splits them (a blank line)."""
    out: list[tuple[int, int]] = []
    for seg_start, seg_end in _segments(body):
        seg = body[seg_start:seg_end]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg) - len(seg.rstrip())
            out.append((seg_start + lead, seg_end - trail))
    return out


def _segments(body: str) -> list[tuple[int, int]]:
    segs: list[tuple[int, int]] = []
    pos = 0
    for m in _PARAGRAPH_BREAK.finditer(body):
        segs.append((pos, m.start()))
        pos = m.end()
    segs.append((pos, len(body)))
    return segs


def collapsed(text: str) -> str:
    return " ".join(text.split())


def raw_prefix_end(body: str, start: int, end: int, n: int) -> int:
    """Body offset after the raw text whose whitespace-collapsed form is the first `n` characters of
    collapsed(body[start:end]). Used when the displayed excerpt cuts a paragraph short."""
    count, i, in_space = 0, start, False
    while i < end and body[i].isspace():
        i += 1
    while i < end and count < n:
        if body[i].isspace():
            if not in_space:
                count += 1
                in_space = True
        else:
            count += 1
            in_space = False
        i += 1
    return i


def make_span(doc_id: str, content_hash: str, sensitivity: str, body: str, start: int, end: int) -> EvidenceSpan:
    if not 0 <= start < end <= len(body):
        raise ValueError("span offsets out of range")
    return EvidenceSpan(doc_id, content_hash, start, end, body[start:end], sensitivity)


def validate_span(span: EvidenceSpan, broker: MemoryBroker, max_sensitivity: str) -> list[str]:
    """Structural checks against the broker at disclosure time. Says nothing about whether the span answers."""
    from jarvis.memory.broker import EditConflict, InvalidState, NotFound

    if max_sensitivity not in SCOPES or span.sensitivity not in SCOPES:
        return ["unknown sensitivity"]
    try:
        row, _meta, body = broker.read_approved(span.doc_id)
    except (EditConflict, InvalidState, NotFound) as exc:
        return [f"source not readable as approved memory: {type(exc).__name__}"]
    errors = []
    if row.content_hash != span.content_hash:
        errors.append("content hash changed since the span was made")
    if row.sensitivity != span.sensitivity:
        errors.append("sensitivity differs from the note's")
    if SCOPES.index(row.sensitivity) > SCOPES.index(max_sensitivity):
        errors.append("source is outside the allowed scope")
    if not 0 <= span.start < span.end <= len(body):
        errors.append("offsets out of range")
    elif body[span.start:span.end] != span.quote:
        errors.append("quote does not equal the body slice")
    return errors


def assess_from_mapping(requirements: Sequence[str], spans: Sequence[EvidenceSpan],
                        mapping: Mapping[str, Sequence[int]], method: str) -> SupportAssessment:
    """Support state from an explicit, hand-authored requirement -> span-index mapping (evaluator/tests only).
    An index that does not exist does not count."""
    if not requirements:
        return NOT_ASSESSED
    ok = tuple(r for r in requirements if any(0 <= i < len(spans) for i in mapping.get(r, ())))
    missing = tuple(r for r in requirements if r not in ok)
    state = Support.FULL if not missing else Support.PARTIAL if ok else Support.NONE
    return SupportAssessment(state, ok, missing, method)
