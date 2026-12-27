"""Grounded recall over approved memory (M4, first slice).

`Recall.ask()` answers "what does approved memory say about X?" with **evidence, not prose**:
the most relevant paragraph of each matching approved note, its vault citation and content
hash. When nothing reaches the grounding threshold the result is `unknown` - JARVIS must not
fill the gap from model knowledge and present it as something the owner said (spec 4.3:
"Unknown facts stay unknown").

Design notes
- Lexical ranking only (BM25 over word tokens and CJK character bigrams), so Japanese
  questions without spaces work and nothing leaves the machine. No embeddings or model calls.
- Only `approved` notes are searched. Each cited note is re-read through
  `MemoryBroker.read_approved`, which re-checks its hash; drifted notes are reported as stale
  and never cited.
- Sensitivity scope: notes above `max_sensitivity` are withheld and only *counted*.
- An `unknown` answer may list up to RELATED_K "related" notes, labelled as not confirmed. They
  are not evidence, never change the status, and obey the same scope and hash checks.
- Every query and the evidence returned are logged locally with an id, so the owner can rate
  the result (`feedback`). Feedback is recorded for review and evaluation; it does **not**
  change ranking automatically (spec: growth is staged, evaluated and owner-approved).
- The corpus is scored in Python from the index. That is fine for a personal vault of
  hundreds to a few thousand notes; ADR-0003 records when to move to an indexed ranker.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from jarvis.memory.broker import EditConflict, InvalidState, MemoryBroker, MemoryError_, NotFound
from jarvis.memory.evidence import (
    NOT_ASSESSED,
    EvidenceSpan,
    SupportAssessment,
    collapsed,
    make_span,
    paragraph_spans,
    raw_prefix_end,
)
from jarvis.memory.frontmatter import MalformedNote
from jarvis.policy.broker import ActionProposal
from jarvis.security.paths import PathPolicyError
from jarvis.security.scanners import scan_secrets
from jarvis.storage.index import utcnow

if TYPE_CHECKING:
    from jarvis.memory.embed import RuriEmbedder
    from jarvis.memory.rerank import CrossEncoderReranker

SENSITIVITY_ORDER = ("public", "internal", "private")
RATINGS = ("helpful", "not_helpful", "wrong", "missing")
MAX_QUERY_CHARS = 500
# Search-log retention (owner decision 2026-11-18: 90 days, text only, automatic). After this many days the
# question text and feedback notes are erased; time, status, cited/related ids and rating kinds are kept
# for evaluation. Runs at every recall; each erasure is counted in the audit log (no text).
LOG_RETENTION_DAYS = 90
EXPIRED_QUERY = "[expired]"
MAX_NOTE_CHARS = 1000
EXCERPT_CHARS = 400
EXCERPT_MIN_TOTAL = 200  # a following heading ends the excerpt only after this many characters

# BM25 parameters (standard defaults) and grounding thresholds. The thresholds were set from the
# baseline of the synthetic evaluation set (docs/decisions/ADR-0003); they are not tuned per question.
BM25_K1 = 1.2
BM25_B = 0.75
TITLE_WEIGHT = 2.0
# Chosen from a sweep on the synthetic set (ADR-0003): with and without aliases, 0.50 and 0.55 both
# gave zero false claims; with aliases 0.40 already produced one. 0.50 keeps a step of margin.
MIN_COVERAGE = 0.5  # share of the whole query's weight that the best note must contain
MIN_SUPPORT = 0.5  # share of the query weight that memory knows about, contained in the best note
RELATIVE_CUTOFF = 0.5  # further notes are cited only if they score >= this share of the best
# Every cited note, not only the first, must itself pass MIN_COVERAGE and MIN_SUPPORT (ADR-0003, change A).
HIRAGANA_BIGRAM_WEIGHT = 0.1  # bigrams with hiragana (particles/inflections): kept, nearly neutral
MIXED_SCRIPT_BIGRAM_WEIGHT = 0.5  # katakana+kanji pairs, e.g. "ジム" never, "プ暗" across a word boundary

# Optional semantic grounding (ADR-0003 option B, local embeddings). Only used when an embedder is passed.
# A note is grounded if it passes the lexical gate above, OR its best paragraph is semantically close
# (cosine >= SEM_MIN) AND it still contains at least SEM_MIN_COVERAGE of the question's words, so a
# question about something memory never mentions cannot be answered on meaning alone. Only the first
# cited note can be grounded semantically; further notes need lexical grounding.
# Chosen on the two development sets (ADR-0003, 2026-11-17) for zero false claims on both: 0.91
# already produced one false claim on the history set. The margin is one step.
SEM_MIN = 0.92
SEM_MIN_COVERAGE = 0.20
RRF_K = 60  # reciprocal-rank fusion constant (standard value) for ordering lexical + semantic candidates

# Optional cross-encoder check (ADR-0003 option C, local reranker). Only used when a reranker is passed.
# The top RERANK_POOL candidates are re-ordered by the reranker score of their best paragraph, and a
# first cited note is also grounded when that score >= RERANK_MIN and it contains >= RERANK_MIN_COVERAGE
# of the question's words. Further notes still need lexical grounding and at least RERANK_FURTHER_MIN.
# Chosen on the two development sets (ADR-0003, 2026-11-17) for zero false claims: 0.80 already produced
# one on the history set; 0.85 and 0.88 gave the same passes, so 0.88 keeps two steps of margin.
# 5, not 8 (ADR-0003 2026-11-18): 4 and 5 gave the same passes on the three development sets as 6 and 8
# (set 2 one more), at a third less reranker time; 5 keeps one step of margin.
RERANK_POOL = 5
RERANK_MIN = 0.88
RERANK_MIN_COVERAGE = 0.20
# Near the top the reranker saturates: sibling notes from one conversation all score ~0.99 and its order
# among them is noise, while BM25 still separates them. Scores at or above RERANK_SATURATION are ties,
# broken by BM25 (development sets, ADR-0003 2026-11-18: 0.95 and 0.93 equal, 0.97 one fewer pass).
RERANK_SATURATION = 0.95
RERANK_FURTHER_MIN = 0.30  # further (lexically grounded) notes also need at least this reranker score
# The first cited note needs at least this reranker score, even when grounded lexically; a note below it is
# not claimed but listed first among the related notes ("not confirmed"). History (ADR-0003): 0.10 after set 3
# (false claims at 0.04/0.05); set 5 then had two at 0.178/0.181. On the six spent development sets 0.20 is the
# lowest value with zero false claims; 0.30 keeps one step of margin (sets 3/4/5 passes 33/28/31 of 37/32/32).
RERANK_FIRST_MIN = 0.30

# Related notes (ADR-0003, 2026-11-17). When the answer is `unknown`, the closest in-scope approved notes
# may be listed separately as "related, not confirmed as evidence". They are never cited, never counted
# as an answer, and are hash-checked and scope-filtered exactly like evidence. The floors only keep
# clearly unrelated notes out of the list; they are not grounding thresholds.
RELATED_K = 3
RELATED_SEM_MIN = 0.85  # with an embedder: cosine of the note's best paragraph
RELATED_MIN_COVERAGE = 0.25  # without one: share of the query's weight the note contains
RELATED_EXCERPT_CHARS = 160

_WORD = re.compile(r"[a-z0-9][a-z0-9_.+-]*[a-z0-9]|[a-z0-9]")
_CJK = re.compile(r"[぀-ヿ㐀-鿿豈-﫿ー]+")
_HIRAGANA_ONLY = re.compile(r"^[぀-ゟー]+$")
_EN_STOP = frozenset(
    ["a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in", "on", "for", "and", "or", "with", "what", "which", "who", "whom", "when", "where", "why", "how", "do", "does", "did", "i", "me", "my", "we", "our", "you", "your", "it", "its", "this", "that", "these", "those", "about", "from", "at", "by", "as", "can", "could", "should", "would", "will", "tell", "any", "there", "here"]
)
_JA_STOP = frozenset(["教え", "えて", "てく", "くだ", "ださ", "さい", "何で", "なに", "どこ", "どう", "いつ",
                      "とは", "です", "ます", "した", "して", "ている", "いる", "ある", "って", "のは"])


class RecallError(MemoryError_):
    pass


def tokenize(text: str) -> list[tuple[str, float]]:
    """(token, weight) pairs: lowercase NFKC word tokens plus CJK character bigrams."""
    text = unicodedata.normalize("NFKC", text).lower()
    out: list[tuple[str, float]] = []
    for w in _WORD.findall(text):
        if w not in _EN_STOP and (len(w) > 1 or w.isdigit()):
            out.append((w, 1.0))
    for run in _CJK.findall(text):
        if len(run) == 1:
            out.append((run, 0.5))
            continue
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg in _JA_STOP:
                continue
            out.append((bg, _bigram_weight(bg)))
    return out


def _script(ch: str) -> str:
    if "぀" <= ch <= "ゟ":
        return "hiragana"
    if "゠" <= ch <= "ヿ":
        return "katakana"
    return "kanji"


def _bigram_weight(bg: str) -> float:
    """Japanese word boundaries mostly fall where the script changes, and hiragana carries
    particles and inflections. So: same-script kanji/katakana pairs count fully, pairs that
    involve hiragana are weak, katakana+kanji pairs are in between."""
    a, b = _script(bg[0]), _script(bg[1])
    if "hiragana" in (a, b) or _HIRAGANA_ONLY.match(bg):
        return HIRAGANA_BIGRAM_WEIGHT
    return 1.0 if a == b else MIXED_SCRIPT_BIGRAM_WEIGHT


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    title: str
    citation: str
    content_hash: str
    excerpt: str
    score: float
    flags: tuple[str, ...]
    # Shadow mode (Slice C): where the excerpt sits in the note body, and whether it answers. Not used by
    # the grounding decision, the rendering or the evaluation; `support` is always NOT_ASSESSED at runtime.
    spans: tuple[EvidenceSpan, ...] = ()
    support: SupportAssessment = NOT_ASSESSED


@dataclass(frozen=True)
class Related:
    """A note shown next to an `unknown` answer. Not evidence: the owner must check it."""
    doc_id: str
    title: str
    citation: str
    content_hash: str
    excerpt: str


@dataclass(frozen=True)
class RecallResult:
    query_id: str
    status: str  # grounded | unknown
    evidence: tuple[Evidence, ...]
    withheld: int  # approved notes above the sensitivity scope that matched (not shown)
    stale: tuple[str, ...]  # doc ids that matched but changed outside the broker
    coverage: float
    related: tuple[Related, ...] = ()  # only when status is unknown; never evidence

    def render(self) -> str:
        """Plain-text answer for the owner: sources only, never invented prose."""
        if self.status == "unknown":
            lines = ["承認済みの記憶には、この質問に答える根拠が見つかりませんでした（unknown）。"]
        else:
            lines = [f"承認済みの記憶から {len(self.evidence)} 件の根拠:"]
            for i, ev in enumerate(self.evidence, 1):
                flag = f"  [注意: {', '.join(ev.flags)}]" if ev.flags else ""
                lines.append(f"[{i}] {ev.title} — {ev.citation}{flag}\n    {ev.excerpt}")
        if self.related:
            lines.append("関連する可能性のあるノート（根拠としては未確認です。答えが書かれているとは限りません）:")
            for rel in self.related:
                lines.append(f"  - {rel.title} — {rel.citation}\n    {rel.excerpt}")
        if self.withheld:
            lines.append(f"（公開範囲の外にある一致 {self.withheld} 件は表示していません）")
        if self.stale:
            lines.append(f"（ブローカー外で変更された一致 {len(self.stale)} 件は再レビューが必要なため引用していません）")
        lines.append(f"query_id: {self.query_id}")
        return "\n".join(lines)


@dataclass(frozen=True)
class _Doc:
    doc_id: str
    title: str
    sensitivity: str
    tf: dict[str, float]
    length: float
    body: str = ""
    content_hash: str = ""


class Recall:
    def __init__(self, broker: MemoryBroker, *, max_sensitivity: str = "internal", k: int = 3,
                 embedder: RuriEmbedder | None = None, reranker: CrossEncoderReranker | None = None,
                 scope_first: bool = False) -> None:
        if max_sensitivity not in SENSITIVITY_ORDER:
            raise ValueError(f"max_sensitivity must be one of {SENSITIVITY_ORDER}")
        self.broker = broker
        self.state = broker.state
        self.max_sensitivity = max_sensitivity
        # Slice D experiment 1 (ADR-0003): rank in-scope notes only, so out-of-scope notes cannot influence the
        # statistics, the rerank pool, the gates or related notes. Off by default: it also makes the withheld
        # count always 0, a visible change that needs the owner's decision.
        self.scope_first = scope_first
        self.k = max(1, min(k, 10))
        self.embedder = embedder
        self.reranker = reranker

    # -- ranking -------------------------------------------------------------
    def _corpus(self) -> list[_Doc]:
        rows = self.state.query(
            "SELECT d.id, d.title, d.sensitivity, f.body, f.title, d.content_hash FROM memory_documents d"
            " JOIN memory_fts f ON f.id = d.id WHERE d.status = 'approved'")
        docs = []
        for doc_id, title, sens, body, indexed_title, content_hash in rows:
            tf: defaultdict[str, float] = defaultdict(float)
            for tok, w in tokenize(body):
                tf[tok] += w
            # The indexed title is the title plus owner-approved aliases (one per line).
            for tok, w in tokenize(indexed_title):
                tf[tok] += w * TITLE_WEIGHT
            docs.append(_Doc(doc_id, title, sens, tf, sum(tf.values()) or 1.0, body, content_hash))
        if self.scope_first:
            limit = SENSITIVITY_ORDER.index(self.max_sensitivity)
            docs = [d for d in docs if d.sensitivity in SENSITIVITY_ORDER
                    and SENSITIVITY_ORDER.index(d.sensitivity) <= limit]
        return docs

    def rank(self, query: str, docs: list[_Doc] | None = None) -> list[tuple[_Doc, float, float, float]]:
        """[(doc, bm25, coverage, support)] best first.

        coverage = matched query weight / weight of the whole query;
        support  = matched query weight / weight of the query tokens that occur anywhere in memory.
        Weights are IDF x token weight. Tokens memory never contains cannot be evidence, so
        `support` ignores them, while `coverage` keeps a question mostly about unknown things
        from being answered on one shared word.
        """
        q: dict[str, float] = {}
        for tok, w in tokenize(query):
            q[tok] = max(q.get(tok, 0.0), w)
        docs = self._corpus() if docs is None else docs
        if not q or not docs:
            return []
        n = len(docs)
        avg = sum(d.length for d in docs) / n
        df = {t: sum(1 for d in docs if t in d.tf) for t in q}
        # IDF of tokens absent from memory is computed as if df were 1, so they neither dominate
        # nor vanish from the coverage denominator.
        idf = {t: math.log(1 + (n - max(df[t], 1) + 0.5) / (max(df[t], 1) + 0.5)) for t in q}
        total = sum(idf[t] * q[t] for t in q) or 1.0
        known = sum(idf[t] * q[t] for t in q if df[t]) or 1.0
        scored = []
        for d in docs:
            s, matched = 0.0, 0.0
            for t, qw in q.items():
                f = d.tf.get(t, 0.0)
                if f:
                    matched += idf[t] * qw
                    s += qw * idf[t] * f * (BM25_K1 + 1) / (f + BM25_K1 * (1 - BM25_B + BM25_B * d.length / avg))
            if s > 0:
                scored.append((d, s, matched / total, matched / known))
        # Ties break on the title, then the id, so the order does not depend on random doc ids.
        scored.sort(key=lambda x: (-x[1], x[0].title, x[0].doc_id))
        return scored

    # -- answering -----------------------------------------------------------
    def ask(self, query: str, *, log_text: bool = True) -> RecallResult:
        """Answer from approved memory. With log_text=False (e.g. a voice turn without transcript opt-in)
        the recall log keeps a placeholder instead of the question text."""
        self.broker.policy.authorize(ActionProposal("memory.recall", "approved"), None)
        query = " ".join(query.split())
        if not query or len(query) > MAX_QUERY_CHARS:
            raise RecallError(f"query must be 1-{MAX_QUERY_CHARS} characters")
        scope = SENSITIVITY_ORDER.index(self.max_sensitivity)
        candidates = self._candidates(query)
        rr: dict[str, tuple[float, str]] = {}
        if self.reranker is not None:
            pool = candidates[:RERANK_POOL]
            for c, best_para in zip(pool, self.reranker.best_paragraphs(query, [c[0].body for c in pool]),
                                    strict=True):
                rr[c[0].doc_id] = best_para
            pool.sort(key=lambda c: (-min(rr[c[0].doc_id][0], RERANK_SATURATION), -c[1], c[0].title, c[0].doc_id))
            candidates = pool + candidates[RERANK_POOL:]
        evidence: list[Evidence] = []
        stale: list[str] = []
        withheld = 0
        best = 0.0
        best_coverage = candidates[0][2] if candidates else 0.0
        gated = False  # a candidate already passed the first-note gate (cited, withheld or stale)
        unconfirmed: _Doc | None = None  # matched the words, not confirmed by the reranker: shown as related
        for doc, score, coverage, support, sem, sem_para in candidates:
            lexical_ok = coverage >= MIN_COVERAGE and support >= MIN_SUPPORT
            semantic_ok = self.embedder is not None and sem >= SEM_MIN and coverage >= SEM_MIN_COVERAGE
            rr_score, rr_para = rr.get(doc.doc_id, (0.0, ""))
            rerank_ok = rr_score >= RERANK_MIN and coverage >= RERANK_MIN_COVERAGE
            if evidence:
                # Further notes are cited on lexical evidence only: in a vault where many notes share a
                # topic, semantic closeness alone mostly adds related-but-not-answering notes.
                if score < RELATIVE_CUTOFF * best:
                    if self.embedder is None and self.reranker is None:
                        break  # lexical order: every later note scores lower still
                    continue
                if not lexical_ok:
                    continue
                if self.reranker is not None and rr_score < RERANK_FURTHER_MIN:
                    continue  # lexically close, but the cross-encoder does not see it answering
            elif not (lexical_ok or ((semantic_ok or rerank_ok) and not gated)):
                # Stop rather than guess. Semantic or reranker grounding is only for the note judged most
                # relevant: when that note was withheld (out of scope) or stale, a same-topic note further
                # down must not stand in for it on meaning alone (ADR-0003, held-out set 2, h32).
                break
            elif self.reranker is not None and rr_score < RERANK_FIRST_MIN:
                # The words match, but the cross-encoder does not confirm an answer in the note (ADR-0003, held-out
                # sets 3 and 5: notes that only mention the topic). Do not claim it; show it as a related note.
                unconfirmed = doc
                break
            gated = True
            if SENSITIVITY_ORDER.index(doc.sensitivity) > scope:
                withheld += 1
                continue
            try:
                row, meta, body = self.broker.read_approved(doc.doc_id)
            except (EditConflict, InvalidState, NotFound, MalformedNote, PathPolicyError):
                stale.append(doc.doc_id)
                continue
            if not evidence:
                best, best_coverage = score, coverage
            # The excerpt starts at the paragraph judged to answer (the reranker's best paragraph when one is
            # used, else the semantic or lexical best) and continues into the following paragraphs, so it does
            # not stop at a heading or an introduction (ADR-0003, held-out set 4 review). Display only: the
            # grounding decision above is unchanged.
            anchor = rr_para if rr_para else (sem_para if sem_para and not lexical_ok else None)
            excerpt, offsets = _excerpt_parts(body, query, anchor)
            spans = tuple(make_span(doc.doc_id, row.content_hash, row.sensitivity, body, s, e) for s, e in offsets)
            evidence.append(Evidence(
                doc.doc_id, row.title, f"vault://{row.vault_path}#sha256={row.content_hash[:12]}",
                row.content_hash, excerpt, round(score, 3), tuple(meta.get("flags") or []), spans))
            if len(evidence) >= self.k:
                break
        status = "grounded" if evidence else "unknown"
        now = self._now()
        related = () if evidence else self._related(query, candidates, scope, first=unconfirmed)
        query_id = str(uuid.uuid4())
        if not log_text:
            stored_query = "[not kept: transcript opt-in is off]"
        elif scan_secrets(query):
            stored_query = "[redacted: secret-like content in query]"
        else:
            stored_query = query
        ev_json = json.dumps([{"doc_id": e.doc_id, "content_hash": e.content_hash, "score": e.score}
                              for e in evidence]
                             + [{"doc_id": r.doc_id, "content_hash": r.content_hash, "role": "related"}
                                for r in related], sort_keys=True)

        def op(c: Any) -> None:
            self._expire_log(c, now)
            c.execute("INSERT INTO recall_queries(query_id, query, status, evidence, max_sensitivity, created_at)"
                      " VALUES (?,?,?,?,?,?)", (query_id, stored_query, status, ev_json, self.max_sensitivity,
                                                utcnow()))
            self.state.append_audit(c, self.broker.actor, "memory.recall", {
                "status": status, "cited": [e.doc_id for e in evidence],
                "related": [r.doc_id for r in related], "withheld": withheld,
                "stale": len(stale)}, target=query_id)

        self.state.transaction(op)
        return RecallResult(query_id, status, tuple(evidence), withheld, tuple(stale),
                            round(best_coverage, 3), related)

    def _now(self) -> datetime:
        return datetime.now(UTC)

    def _expire_log(self, c: Any, now: datetime) -> tuple[int, int]:
        """Erase question text and feedback notes older than LOG_RETENTION_DAYS (inside the caller's
        transaction). Returns (queries, notes) erased; records the counts, never the text, in the audit."""
        cutoff = (now - timedelta(days=LOG_RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        q = c.execute("UPDATE recall_queries SET query=? WHERE created_at < ? AND query != ?",
                      (EXPIRED_QUERY, cutoff, EXPIRED_QUERY)).rowcount
        n = c.execute("UPDATE recall_feedback SET note='' WHERE created_at < ? AND note != ''", (cutoff,)).rowcount
        if q or n:
            self.state.append_audit(c, self.broker.actor, "memory.recall_log_expired", {
                "queries": q, "feedback_notes": n, "older_than": cutoff, "retention_days": LOG_RETENTION_DAYS},
                target="recall_log")
        return q, n

    def _related(self, query: str, candidates: list[tuple[_Doc, float, float, float, float, str]],
                 scope: int, first: _Doc | None = None) -> tuple[Related, ...]:
        """Closest in-scope notes for an unknown answer, best first. Out-of-scope notes are skipped
        silently (not even counted), and notes whose file drifted are skipped like stale evidence.
        `first`: a note that matched the words but was not confirmed as an answer; it is listed first."""
        if self.embedder is not None:
            pool = sorted((c for c in candidates if c[4] >= RELATED_SEM_MIN),
                          key=lambda c: (-c[4], c[0].title, c[0].doc_id))
        else:
            pool = [c for c in candidates if c[2] >= RELATED_MIN_COVERAGE]
        if first is not None:
            pool = [c for c in candidates if c[0].doc_id == first.doc_id][:1] + [
                c for c in pool if c[0].doc_id != first.doc_id]
        out: list[Related] = []
        for doc, _score, _coverage, _support, _sem, sem_para in pool:
            if len(out) >= RELATED_K:
                break
            if SENSITIVITY_ORDER.index(doc.sensitivity) > scope:
                continue
            try:
                row, _meta, body = self.broker.read_approved(doc.doc_id)
            except (EditConflict, InvalidState, NotFound, MalformedNote, PathPolicyError):
                continue
            text = " ".join(sem_para.split()) if sem_para else _excerpt(body, query)
            if len(text) > RELATED_EXCERPT_CHARS:
                text = text[:RELATED_EXCERPT_CHARS - 1] + "\u2026"
            out.append(Related(doc.doc_id, row.title, f"vault://{row.vault_path}#sha256={row.content_hash[:12]}",
                               row.content_hash, text))
        return tuple(out)

    def _candidates(self, query: str) -> list[tuple[_Doc, float, float, float, float, str]]:
        """[(doc, bm25, coverage, support, cosine, best paragraph)] in answer order.

        Without an embedder this is the lexical ranking. With one, every approved note gets the cosine
        of its best paragraph, and candidates are ordered by reciprocal-rank fusion of both rankings.
        """
        docs = self._corpus()
        lexical = self.rank(query, docs)
        if self.embedder is None:
            return [(d, s, c, sup, 0.0, "") for d, s, c, sup in lexical]
        # Vectors of notes that are no longer approved (forgotten, edited) are dropped before use.
        # Keep every approved note's vectors, also those outside this scope (scope_first): retain() means "no
        # longer approved", not "not searched now".
        approved = self.state.query("SELECT content_hash FROM memory_documents WHERE status = 'approved'")
        self.embedder.retain({h for (h,) in approved})
        qv = self.embedder.query(query)
        lex = {d.doc_id: (s, c, sup) for d, s, c, sup in lexical}
        sem = {d.doc_id: self.embedder.best_paragraph(qv, d.content_hash, d.body) for d in docs}
        lex_rank = {d.doc_id: i for i, (d, *_rest) in enumerate(lexical)}
        sem_order = sorted(docs, key=lambda d: (-sem[d.doc_id][0], d.title, d.doc_id))
        sem_rank = {d.doc_id: i for i, d in enumerate(sem_order)}

        def fused(d: _Doc) -> float:
            r = 1.0 / (RRF_K + sem_rank[d.doc_id] + 1)
            return r + (1.0 / (RRF_K + lex_rank[d.doc_id] + 1) if d.doc_id in lex_rank else 0.0)

        ordered = sorted(docs, key=lambda d: (-fused(d), d.title, d.doc_id))
        return [(d, *lex.get(d.doc_id, (0.0, 0.0, 0.0)), sem[d.doc_id][0], sem[d.doc_id][1]) for d in ordered]

    # -- feedback -------------------------------------------------------------
    def feedback(self, query_id: str, rating: str, *, doc_id: str | None = None, note: str = "") -> str:
        """Record the owner's rating of one recall result. Does not change ranking."""
        self.broker.policy.authorize(ActionProposal("memory.feedback", query_id), None)
        if rating not in RATINGS:
            raise RecallError(f"rating must be one of {RATINGS}")
        note = " ".join(note.split())
        if len(note) > MAX_NOTE_CHARS:
            raise RecallError(f"note exceeds {MAX_NOTE_CHARS} characters")
        if scan_secrets(note):
            raise RecallError("note contains secret-like content; not stored")
        rows = self.state.query("SELECT evidence FROM recall_queries WHERE query_id=?", (query_id,))
        if not rows:
            raise RecallError("unknown query_id")
        shown = {e["doc_id"] for e in json.loads(rows[0][0])}  # cited evidence and related notes
        if rating in ("helpful", "not_helpful", "wrong") and doc_id is not None and doc_id not in shown:
            raise RecallError("doc_id was not shown in that result")
        if rating == "missing" and doc_id is not None and self.state.get(doc_id) is None:
            raise RecallError("doc_id does not exist")
        feedback_id = str(uuid.uuid4())

        def op(c: Any) -> None:
            c.execute("INSERT INTO recall_feedback(feedback_id, query_id, rating, doc_id, note, created_at)"
                      " VALUES (?,?,?,?,?,?)", (feedback_id, query_id, rating, doc_id, note, utcnow()))
            self.state.append_audit(c, "owner", "memory.feedback",
                                    {"query_id": query_id, "rating": rating, "doc_id": doc_id}, target=query_id)

        self.state.transaction(op)
        return feedback_id

    def feedback_summary(self) -> list[tuple[str, str, dict[str, int]]]:
        """Per cited/missing note: (doc_id, title or '(forgotten)', {rating: count}). For owner review."""
        out: dict[str, Counter[str]] = {}
        for doc_id, rating in self.state.query(
                "SELECT doc_id, rating FROM recall_feedback WHERE doc_id IS NOT NULL"):
            out.setdefault(doc_id, Counter())[rating] += 1
        result = []
        for doc_id, counts in sorted(out.items()):
            row = self.state.get(doc_id)
            result.append((doc_id, row.title if row else "(forgotten)", dict(counts)))
        return result


_HEADING = re.compile(r"^(#{1,6}\s|\*\*[^*]{1,80}\*\*$)")
_SEPARATOR = re.compile(r"^([-*_]\s*){3,}$")


def _is_heading(paragraph: str) -> bool:
    return bool(_HEADING.match(paragraph))


def _excerpt(body: str, query: str, anchor: str | None = None) -> str:
    """Excerpt of up to EXCERPT_CHARS from one note.

    Start: the anchor paragraph (the reranker's or the semantic best), or the paragraph sharing the most query
    tokens. When that lexical best lies 1-3 paragraphs before the anchor (typically the heading or question
    that the anchor answers), start there instead. Then continue into the following paragraphs; separator
    lines are skipped, and a heading ends the excerpt only once EXCERPT_MIN_TOTAL characters are collected,
    so a heading or a short lead-in never ends it on its own.
    """
    return _excerpt_parts(body, query, anchor)[0]


def _excerpt_parts(body: str, query: str, anchor: str | None = None) -> tuple[str, list[tuple[int, int]]]:
    """`_excerpt` plus the body offsets of the text it shows: one (start, end) per paragraph, cut where the
    display is cut (Slice C shadow spans). The excerpt text is exactly what `_excerpt` always returned."""
    raw = paragraph_spans(body)
    pairs = [(collapsed(body[s:e]), (s, e)) for s, e in raw]
    if not pairs:
        pairs = [(collapsed(body), (0, len(body)))]
    kept = [pe for pe in pairs if not _SEPARATOR.match(pe[0])] or pairs
    paragraphs = [p for p, _ in kept]
    q = {t for t, _ in tokenize(query)}
    lexical = max(range(len(paragraphs)), key=lambda i: (len(q & {t for t, _ in tokenize(paragraphs[i])}), -i))
    start = lexical
    if anchor:
        a = " ".join(anchor.split())
        found = next((i for i, p in enumerate(paragraphs) if p == a), None)
        if found is None:
            found = next((i for i, p in enumerate(paragraphs) if a in p or p in a), None)
        if found is not None:
            start = lexical if 0 < found - lexical <= 3 else found
    parts = [paragraphs[start]]
    for p in paragraphs[start + 1:]:
        total = sum(len(x) + 1 for x in parts)
        if total >= EXCERPT_CHARS or (total >= EXCERPT_MIN_TOTAL and _is_heading(p)):
            break
        parts.append(p)
    text = " ".join(parts)
    shown = len(text) if len(text) <= EXCERPT_CHARS else EXCERPT_CHARS - 1
    spans, offset = [], 0
    for i, p in enumerate(parts):
        n = min(len(p), shown - offset)
        if n <= 0:
            break
        s, e = kept[start + i][1]
        end = e if n == len(p) else raw_prefix_end(body, s, e, n)
        if end > s:
            spans.append((s, end))
        offset += len(p) + 1
    return (text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS - 1] + "…"), spans
