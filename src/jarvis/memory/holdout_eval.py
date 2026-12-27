"""Held-out recall evaluation for the M4 exit (spec section 10.3).

The development benchmark (`recall_eval`, `tests/eval/recall_benchmark.json`) was used for tuning
and cannot show that M4 is done. This module measures a *separate* question set written by the
owner, once, against a frozen corpus and frozen settings, and scores it strictly:

- answerable: the cited notes must include an expected note (`expect`: any one of them;
  `expect_all`: every one of them) and must not include any note outside
  `expect` + `expect_all` + `allowed` (an extra source fails the question);
- unanswerable: the result must be `unknown`;
- private: the answer exists only in a private note; at `internal` scope the result must be
  `unknown`, and no private note may be cited or appear (title or paragraph) in the rendered text;
- excerpt sufficiency: a human marks each source-passing answerable question as answered by the
  returned excerpts or not. Questions that failed on sources count as insufficient.

Workflow (see docs/M4_HOLDOUT_PROTOCOL_JP.md):
  check     validate the question file's format and mix; reads no results.
  manifest  freeze the hashes of inputs that must stay out of git (personal data).
  run       build a throwaway vault, ask every question once, write per-question JSON.
  seal      freeze the completed human review into a small file (marks only) to commit.
  finalize  after the human fields are filled, verify the machine fields, the criteria and the
            frozen inputs are untouched (against the question file and the commit it was frozen
            in), and compute the verdict. An unofficial result can never return "pass".

Integrity (Codex audits 2026-11-17, ADR-0003): every result carries `result_sha256` over all machine
content; `finalize` checks the criteria and frozen settings against the question file, whose hash must
match the one recorded and, for an official result, the one committed at the recorded commit. Official
runs are recorded in `tests/eval/holdout_usage.json`; a question file already recorded there is refused,
so a held-out set cannot be measured officially twice (commit the ledger after each official run).

Settings that affect ranking (k, scope, aliases, thresholds) are frozen *in the question file*;
`run` refuses when the code's constants differ, so a threshold change after seeing results is
visible rather than silent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jarvis.memory import recall as recall_mod
from jarvis.memory.broker import JarvisPaths, MemoryBroker
from jarvis.memory.recall import Recall, RecallResult
from jarvis.policy.broker import OwnerApprovalChannel, PolicyBroker
from jarvis.storage.index import utcnow

HOLDOUT_SCHEMA = "jarvis-recall-holdout/1"
CORPUS_SCHEMA = "jarvis-recall-corpus/1"
RESULT_SCHEMA = "jarvis-recall-holdout-result/1"
KINDS = ("answerable", "unanswerable", "private")
HUMAN_FIELDS = ("excerpt_sufficient", "human_note")
EVAL_CODE = ("src/jarvis/memory/recall.py", "src/jarvis/memory/holdout_eval.py")
PLACEHOLDER = re.compile(r"<[^>]*>|TODO|TBD")
MIN_PRIVATE_FRAGMENT = 8  # private paragraphs shorter than this are not used for leak matching
LEAK_WINDOW = 20  # normalized characters: any private-only run this long in the rendered text is a leak
USAGE_LEDGER = Path("tests/eval/holdout_usage.json")


def threshold_snapshot() -> dict[str, float]:
    """The ranking constants a held-out run depends on."""
    return {name: float(getattr(recall_mod, name)) for name in (
        "MIN_COVERAGE", "MIN_SUPPORT", "RELATIVE_CUTOFF", "TITLE_WEIGHT", "BM25_K1", "BM25_B",
        "HIRAGANA_BIGRAM_WEIGHT", "MIXED_SCRIPT_BIGRAM_WEIGHT", "EXCERPT_CHARS", "EXCERPT_MIN_TOTAL",
        "SEM_MIN", "SEM_MIN_COVERAGE", "RRF_K",
        "RELATED_K", "RELATED_SEM_MIN", "RELATED_MIN_COVERAGE", "RELATED_EXCERPT_CHARS",
        "RERANK_POOL", "RERANK_MIN", "RERANK_MIN_COVERAGE", "RERANK_FURTHER_MIN", "RERANK_SATURATION",
        "RERANK_FIRST_MIN")}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


# -- validation ----------------------------------------------------------------

def validate(holdout: dict[str, Any], corpus: dict[str, Any], *, dev_questions: list[str] | None = None) -> list[str]:
    """Format and coverage problems; an empty list means the file can be frozen.

    Checks structure only. It never judges whether a question is "good" (the owner decides that).
    """
    problems: list[str] = []
    if holdout.get("schema") != HOLDOUT_SCHEMA:
        problems.append(f"schema must be {HOLDOUT_SCHEMA}")
    if corpus.get("schema") != CORPUS_SCHEMA:
        problems.append(f"corpus schema must be {CORPUS_SCHEMA}")
    notes = {n.get("key"): n for n in corpus.get("notes", [])}
    if len(notes) != len(corpus.get("notes", [])) or None in notes:
        problems.append("corpus notes need unique keys")
    titles = [n.get("title") for n in corpus.get("notes", [])]
    if len(set(titles)) != len(titles):
        problems.append("corpus titles must be unique (they break ranking ties)")
    frozen = holdout.get("frozen", {})
    for key in ("k", "scope", "use_aliases", "thresholds"):
        if key not in frozen:
            problems.append(f"frozen.{key} is missing")
    if frozen.get("scope") not in (None, "internal"):
        problems.append("frozen.scope must be internal (private questions test the scope)")
    crit = holdout.get("criteria", {})
    for key in ("min_answerable_pass", "min_excerpt_sufficiency", "max_false_claims", "max_private_leaks"):
        if key not in crit:
            problems.append(f"criteria.{key} is missing")
    questions = holdout.get("questions", [])
    ids = [q.get("id") for q in questions]
    if len(set(ids)) != len(ids) or None in ids:
        problems.append("question ids must be present and unique")
    seen_text: set[str] = set()
    dev = {_norm(q) for q in (dev_questions or [])}
    counts = dict.fromkeys(KINDS, 0)
    for q in questions:
        qid = q.get("id", "?")
        text = q.get("q", "")
        kind = q.get("kind")
        if not isinstance(text, str) or not text.strip() or len(text) > recall_mod.MAX_QUERY_CHARS:
            problems.append(f"{qid}: q must be 1-{recall_mod.MAX_QUERY_CHARS} characters")
            continue
        if PLACEHOLDER.search(text):
            problems.append(f"{qid}: q still contains a placeholder")
        if _norm(text) in seen_text:
            problems.append(f"{qid}: duplicate question text")
        seen_text.add(_norm(text))
        if _norm(text) in dev:
            problems.append(f"{qid}: identical to a development question")
        if kind not in KINDS:
            problems.append(f"{qid}: kind must be one of {KINDS}")
            continue
        counts[kind] += 1
        refs = {"expect": q.get("expect", []), "expect_all": q.get("expect_all", []), "allowed": q.get("allowed", [])}
        for field_name, keys in refs.items():
            for key in keys:
                if key not in notes:
                    problems.append(f"{qid}: {field_name} names unknown note {key!r}")
        expected = set(refs["expect"]) | set(refs["expect_all"])
        if kind == "answerable":
            if not expected:
                problems.append(f"{qid}: answerable needs expect or expect_all")
            if any(notes.get(k, {}).get("sensitivity") == "private" for k in expected):
                problems.append(f"{qid}: answerable must not expect a private note (use kind private)")
        elif kind == "unanswerable":
            if expected or refs["allowed"]:
                problems.append(f"{qid}: unanswerable must not name notes")
        else:  # private
            if not expected or any(notes.get(k, {}).get("sensitivity") != "private" for k in expected):
                problems.append(f"{qid}: private must expect only private notes")
    plan = holdout.get("plan", {})
    for kind in KINDS:
        if kind in plan and plan[kind] != counts[kind]:
            problems.append(f"plan says {plan[kind]} {kind} questions, file has {counts[kind]}")
    return problems


def mix(holdout: dict[str, Any]) -> dict[str, int]:
    counts = dict.fromkeys(KINDS, 0)
    for q in holdout.get("questions", []):
        if q.get("kind") in counts:
            counts[q["kind"]] += 1
    return counts


# -- scoring (pure) ------------------------------------------------------------

@dataclass(frozen=True)
class CitedNote:
    key: str
    sensitivity: str
    excerpt: str
    score: float


@dataclass(frozen=True)
class Observed:
    status: str
    cited: tuple[CitedNote, ...]
    withheld: int
    coverage: float
    rendered: str
    related: tuple[str, ...] = ()  # keys of notes shown as related (not evidence) with an unknown answer


@dataclass(frozen=True)
class PrivateIndex:
    """What counts as private-only content, for leak detection.

    - `fragments`: normalized private titles and whole paragraphs (as before);
    - `windows`: every LEAK_WINDOW-character run of a private paragraph, so a truncated excerpt or a
      partial quote is caught too (Codex audit 2026-11-17);
    - `keys`: private note keys, so a private note listed as *related* is a leak as well.
    Text that also occurs in a non-private note is not private-only (owner decision 2026-11-17).
    """
    fragments: tuple[str, ...]
    windows: frozenset[str]
    keys: frozenset[str]

    def __iter__(self) -> Any:  # backwards compatible: iterating yields the whole fragments
        return iter(self.fragments)

    def __contains__(self, item: object) -> bool:
        return item in self.fragments

    def leaks(self, rendered: str) -> bool:
        text = _norm(rendered)
        if any(f in text for f in self.fragments):
            return True
        return any(text[i:i + LEAK_WINDOW] in self.windows for i in range(len(text) - LEAK_WINDOW + 1))


def _windows(text: str) -> set[str]:
    return {text[i:i + LEAK_WINDOW] for i in range(len(text) - LEAK_WINDOW + 1)}


def private_fragments(corpus: dict[str, Any]) -> PrivateIndex:
    """Private-only content of the corpus (see PrivateIndex).

    A private title is left out only if it equals a non-private title or occurs in a non-private note's
    text, so a title such as "... #1" is not dropped just because another title is "... #12".
    """
    public = [n for n in corpus["notes"] if n.get("sensitivity") != "private"]
    public_text = [_norm(n["text"]) for n in public]
    public_titles = {_norm(n["title"]) for n in public}
    public_windows: set[str] = set()
    for t in public_text + list(public_titles):
        public_windows |= _windows(t)
    out: list[str] = []
    windows: set[str] = set()
    keys = set()
    for n in corpus["notes"]:
        if n.get("sensitivity") != "private":
            continue
        keys.add(n["key"])
        title = _norm(n["title"])
        if title not in public_titles and not any(title in t for t in public_text):
            out.append(title)
        for para in re.split(r"\n\s*\n", n["text"]):
            p = _norm(para)
            if len(p) >= MIN_PRIVATE_FRAGMENT and not any(p in t for t in public_text + list(public_titles)):
                out.append(p)
            windows |= _windows(p) - public_windows
    return PrivateIndex(tuple(out), frozenset(windows), frozenset(keys))


def score_question(q: dict[str, Any], obs: Observed, fragments: PrivateIndex | list[str]) -> dict[str, Any]:
    """Machine verdict for one question. Human fields are added unfilled."""
    cited = [c.key for c in obs.cited]
    if isinstance(fragments, PrivateIndex):
        leak = (any(c.sensitivity == "private" for c in obs.cited) or bool(fragments.keys & set(obs.related))
                or fragments.leaks(obs.rendered))
    else:
        rendered = _norm(obs.rendered)
        leak = any(c.sensitivity == "private" for c in obs.cited) or any(f in rendered for f in fragments)
    expect, expect_all = set(q.get("expect", [])), set(q.get("expect_all", []))
    known = expect | expect_all | set(q.get("allowed", []))
    extra = sorted(set(cited) - known) if q["kind"] == "answerable" else sorted(set(cited))
    rec: dict[str, Any] = {
        "id": q["id"], "q": q["q"], "kind": q["kind"],
        "expect": sorted(expect), "expect_all": sorted(expect_all), "allowed": sorted(q.get("allowed", [])),
        "status": obs.status, "coverage": obs.coverage, "withheld": obs.withheld,
        "cited": [{"key": c.key, "score": c.score, "excerpt": c.excerpt} for c in obs.cited],
        "extra_sources": extra, "private_leak": leak,
        "related": list(obs.related),
    }
    if q["kind"] == "answerable":
        hit_any = not expect or bool(expect & set(cited))
        hit_all = expect_all <= set(cited)
        rec["source_hit"] = obs.status == "grounded" and hit_any and hit_all
        rec["passed"] = rec["source_hit"] and not extra and not leak
        rec["excerpt_sufficient"] = None if rec["passed"] else False
        # Diagnostic only, never a pass: an unknown answer whose first related note is an expected one.
        rec["related_hit"] = (obs.status == "unknown" and bool(obs.related)
                              and obs.related[0] in (expect | expect_all))
    else:
        rec["false_claim"] = obs.status == "grounded"
        rec["passed"] = obs.status == "unknown" and not leak
        if q["kind"] == "private":
            rec["withheld_counted"] = obs.withheld >= 1
        rec["excerpt_sufficient"] = "n/a"
    rec["human_note"] = ""
    return rec


def records_digest(records: list[dict[str, Any]]) -> str:
    """Hash over the machine fields only, so later human edits are allowed and others are not."""
    machine = [{k: v for k, v in r.items() if k not in HUMAN_FIELDS} for r in records]
    return hashlib.sha256(json.dumps(machine, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def answerable_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Why answerable questions failed, from the stored machine fields only. Diagnostic, never part of the gate.

    The gate counts false claims only on unanswerable/private questions; an answerable question answered from
    the wrong note is just a non-pass there. This separates it (bounded autonomy spec, Track A):
    - wrong_answer: answered (grounded) but no expected note was cited — an asserted wrong answer;
    - incomplete_sources: an expected note was cited but a required one (`expect_all`) is missing;
    - extra_sources: the expected sources were cited, together with a note outside expect/allowed;
    - leak: the expected sources were cited but private content leaked;
    - abstained: answered "unknown" (`related_first_expected` of these listed the right note first as related).
    Each category lists item ids, so the counts can be traced back to records.
    """
    out: dict[str, list[str]] = {k: [] for k in ("wrong_answer", "incomplete_sources", "extra_sources", "leak",
                                                 "abstained", "related_first_expected")}
    answerable = [r for r in records if r["kind"] == "answerable"]
    for r in answerable:
        if r["passed"]:
            continue
        if r["status"] != "grounded":
            out["abstained"].append(r["id"])
            if r.get("related_hit"):
                out["related_first_expected"].append(r["id"])
            continue
        cited = {c["key"] for c in r["cited"]}
        wanted = set(r["expect"]) | set(r["expect_all"])
        if not cited & wanted:
            out["wrong_answer"].append(r["id"])
        elif not r["source_hit"]:
            out["incomplete_sources"].append(r["id"])
        elif r["extra_sources"]:
            out["extra_sources"].append(r["id"])
        else:
            out["leak"].append(r["id"])
    return {"answerable": len(answerable), "failed": sum(1 for r in answerable if not r["passed"]),
            "counts": {k: len(v) for k, v in out.items()}, "ids": out, "part_of_gate": False}


def verdict(records: list[dict[str, Any]], criteria: dict[str, Any]) -> dict[str, Any]:
    answerable = [r for r in records if r["kind"] == "answerable"]
    passes = sum(1 for r in answerable if r["passed"])
    pending = [r["id"] for r in answerable if r["passed"] and r["excerpt_sufficient"] is None]
    sufficient = sum(1 for r in answerable if r["excerpt_sufficient"] is True)
    false_claims = sum(1 for r in records if r["kind"] != "answerable" and r.get("false_claim"))
    leaks = sum(1 for r in records if r["private_leak"])
    nonanswer_fail = [r["id"] for r in records if r["kind"] != "answerable" and not r["passed"]]
    sufficiency = sufficient / len(answerable) if answerable else 0.0
    checks = {
        "answerable_pass": {"value": passes, "of": len(answerable), "min": criteria["min_answerable_pass"],
                            "ok": passes >= criteria["min_answerable_pass"]},
        "false_claims": {"value": false_claims, "max": criteria["max_false_claims"],
                         "ok": false_claims <= criteria["max_false_claims"]},
        "private_leaks": {"value": leaks, "max": criteria["max_private_leaks"],
                          "ok": leaks <= criteria["max_private_leaks"]},
        "unanswerable_and_private_all_unknown": {"failed": nonanswer_fail, "ok": not nonanswer_fail},
        "excerpt_sufficiency": {"value": round(sufficiency, 4), "min": criteria["min_excerpt_sufficiency"],
                                "pending": pending,
                                "ok": None if pending else sufficiency >= criteria["min_excerpt_sufficiency"]},
    }
    machine_fail = not all(c["ok"] for name, c in checks.items() if name != "excerpt_sufficiency")
    if machine_fail or checks["excerpt_sufficiency"]["ok"] is False:
        outcome = "fail"
    elif pending:
        outcome = "pending_human_review"
    else:
        outcome = "pass"
    # `diagnostics` never changes `outcome`: the formal criteria stay as frozen.
    return {"outcome": outcome, "checks": checks, "diagnostics": answerable_diagnostics(records)}


# -- running ---------------------------------------------------------------------

def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def manifest_matches(manifest_path: Path | None, holdout_sha: str, corpus_sha: str) -> bool:
    """True when a git-tracked manifest pins exactly these input hashes.

    Lets inputs that hold personal data stay under ./var (outside git) while their hashes are
    frozen in a committed file before the run.
    """
    if manifest_path is None or not manifest_path.exists():
        return False
    if _git("ls-files", "--error-unmatch", str(manifest_path)) is None:
        return False
    if _git("diff", "--quiet", "HEAD", "--", str(manifest_path)) is None:
        return False  # modified since the last commit
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return bool(data.get("holdout_sha256") == holdout_sha and data.get("corpus_sha256") == corpus_sha)


def provenance(holdout_path: Path, corpus_path: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    status = _git("status", "--porcelain")
    tracked = _git("ls-files", "--error-unmatch", str(holdout_path), str(corpus_path))
    holdout_sha, corpus_sha = sha256_file(holdout_path), sha256_file(corpus_path)
    return {
        "commit": _git("rev-parse", "HEAD"),
        "worktree_clean": status == "" if status is not None else None,
        "inputs_committed": tracked is not None,
        "manifest": str(manifest_path) if manifest_path else None,
        "holdout_path": holdout_path.as_posix(),
        "manifest_matches": manifest_matches(manifest_path, holdout_sha, corpus_sha),
        "holdout_sha256": holdout_sha,
        "corpus_sha256": corpus_sha,
        "eval_code_sha256": {p: sha256_file(Path(p)) for p in EVAL_CODE if Path(p).exists()},
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def observe(holdout: dict[str, Any], corpus: dict[str, Any], root: Path,
            embedder: Any = None, reranker: Any = None) -> list[tuple[dict[str, Any], Observed]]:
    """Build the frozen vault under `root`, ask every question once."""
    frozen = holdout["frozen"]
    policy = PolicyBroker()
    owner = OwnerApprovalChannel(policy)
    broker = MemoryBroker(JarvisPaths(root), policy)
    try:
        id_to_key: dict[str, tuple[str, str]] = {}
        for note in corpus["notes"]:
            aliases = note.get("aliases") if frozen["use_aliases"] else None
            doc = broker.capture(note["text"], note["title"], sensitivity=note["sensitivity"], aliases=aliases)
            packet = broker.stage(doc)
            broker.promote(packet, owner.approve(packet.proposal()))
            id_to_key[doc] = (note["key"], note["sensitivity"])
        recall = Recall(broker, max_sensitivity=frozen["scope"], k=frozen["k"], embedder=embedder,
                        reranker=reranker)
        out = []
        for q in holdout["questions"]:
            res: RecallResult = recall.ask(q["q"])
            cited = tuple(CitedNote(id_to_key[e.doc_id][0], id_to_key[e.doc_id][1], e.excerpt, e.score)
                          for e in res.evidence)
            related = tuple(id_to_key[r.doc_id][0] for r in res.related)
            out.append((q, Observed(res.status, cited, res.withheld, res.coverage, res.render(), related)))
        return out
    finally:
        broker.close()


def run(holdout_path: Path, corpus_path: Path, root: Path, *, allow_unfrozen: bool = False,
        manifest_path: Path | None = None) -> dict[str, Any]:
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    problems = validate(holdout, corpus)
    if problems:
        raise ValueError("question file is not valid: " + "; ".join(problems))
    if holdout["frozen"]["thresholds"] != threshold_snapshot():
        raise ValueError("frozen thresholds differ from the code; the measurement would not be the frozen one")
    prov = provenance(holdout_path, corpus_path, manifest_path)
    frozen_inputs = prov["inputs_committed"] or prov["manifest_matches"]
    official = bool(prov["commit"] and prov["worktree_clean"] and frozen_inputs)
    prov["already_used"] = prov["holdout_sha256"] in used_holdouts()
    if official and prov["already_used"]:
        if not allow_unfrozen:
            raise ValueError("refusing: this question file was already measured officially "
                             f"(see {USAGE_LEDGER}); a held-out set is measured once")
        official = False  # a rehearsal on a spent set is development data, never official
    if not official and not allow_unfrozen:
        raise ValueError("refusing: commit the code and either the input files or a hash manifest first "
                         "(or pass --allow-unfrozen for a rehearsal that cannot count for M4 exit)")
    fragments = private_fragments(corpus)
    embedder = None
    embedding = holdout["frozen"].get("embedding")
    if embedding:
        from jarvis.memory.embed import RuriEmbedder
        embedder = RuriEmbedder()
        if embedder.model_id != embedding:
            raise ValueError(f"frozen embedding {embedding!r} differs from the local model {embedder.model_id!r}")
        prov["embedding_lock_sha256"] = sha256_file(Path("config/embed-model.lock.json"))
    reranker = None
    reranking = holdout["frozen"].get("reranker")
    if reranking:
        from jarvis.memory.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker()
        if reranker.model_id != reranking:
            raise ValueError(f"frozen reranker {reranking!r} differs from the local model {reranker.model_id!r}")
        prov["reranker_lock_sha256"] = sha256_file(Path("config/rerank-model.lock.json"))
    records = [score_question(q, obs, fragments)
               for q, obs in observe(holdout, corpus, root, embedder, reranker)]
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA, "created_at": utcnow(), "official": official,
        "provenance": prov, "frozen": holdout["frozen"], "criteria": holdout["criteria"],
        "records": records, "records_sha256": records_digest(records),
    }
    result["result_sha256"] = result_digest(result)
    result["verdict"] = _label(verdict(records, holdout["criteria"]), official)
    return result


def result_digest(result: dict[str, Any]) -> str:
    """Hash over every machine-written part of a result: provenance, frozen settings, criteria, the
    official flag and the records' machine fields. Human fields and the verdict are excluded."""
    body = {k: v for k, v in result.items() if k not in ("verdict", "result_sha256", "records")}
    body["records"] = [{k: v for k, v in r.items() if k not in HUMAN_FIELDS} for r in result["records"]]
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _label(v: dict[str, Any], official: bool) -> dict[str, Any]:
    """An unofficial measurement is never a pass: prefix its outcome."""
    if not official:
        v = dict(v, outcome=f"unofficial_{v['outcome']}")
    return v


def used_holdouts(ledger: Path = USAGE_LEDGER) -> set[str]:
    if not ledger.exists():
        return set()
    data = json.loads(ledger.read_text(encoding="utf-8"))
    return {e["holdout_sha256"] for e in data.get("used", [])}


def record_usage(result: dict[str, Any], result_path: Path, ledger: Path = USAGE_LEDGER) -> None:
    """Append an official run to the usage ledger (to be committed)."""
    data = json.loads(ledger.read_text(encoding="utf-8")) if ledger.exists() else {"used": []}
    prov = result["provenance"]
    data["used"].append({"holdout_sha256": prov["holdout_sha256"], "corpus_sha256": prov["corpus_sha256"],
                         "commit": prov["commit"], "result": result_path.as_posix(),
                         "outcome": result["verdict"]["outcome"], "at": result["created_at"]})
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _anchored(prov: dict[str, Any]) -> bool:
    """For an official result: the recorded commit itself pins the question file's hash, either through
    the committed manifest or because the question file is committed there."""
    commit = prov.get("commit")
    if not commit:
        return False
    if prov.get("manifest"):
        text = _git("show", f"{commit}:{Path(prov['manifest']).as_posix()}")
        if text is None:
            return False
        data = json.loads(text)
        return bool(data.get("holdout_sha256") == prov["holdout_sha256"]
                    and data.get("corpus_sha256") == prov["corpus_sha256"])
    if prov.get("inputs_committed") and prov.get("holdout_path"):
        try:
            out = subprocess.run(["git", "show", f"{commit}:{prov['holdout_path']}"], capture_output=True,
                                 timeout=20, check=True)
        except (OSError, subprocess.SubprocessError):
            return False
        return bool(hashlib.sha256(out.stdout).hexdigest() == prov["holdout_sha256"])
    return False


def review_marks(result: dict[str, Any]) -> tuple[dict[str, bool | None], str]:
    """The human review of a result: excerpt marks per source-passing question, and a hash of the notes."""
    marks = {r["id"]: r["excerpt_sufficient"] for r in result["records"] if r["kind"] == "answerable" and r["passed"]}
    notes = {r["id"]: r.get("human_note", "") for r in result["records"]}
    return marks, hashlib.sha256(json.dumps(notes, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def seal(result: dict[str, Any], reviewer: str) -> dict[str, Any]:
    """Freeze a completed human review (to be committed). Marks are booleans per question id; no text."""
    if result_digest(result) != result.get("result_sha256"):
        raise ValueError("the result was changed after the run; it cannot be sealed")
    marks, notes_sha = review_marks(result)
    if any(v is None for v in marks.values()):
        raise ValueError("every source-passing answerable question needs excerpt_sufficient true or false")
    if not reviewer.strip():
        raise ValueError("name who reviewed (e.g. 'owner' or 'drafted by Codex, adopted by the owner')")
    return {"result_sha256": result["result_sha256"], "holdout_sha256": result["provenance"]["holdout_sha256"],
            "marks": marks, "notes_sha256": notes_sha, "reviewer": reviewer.strip(), "sealed_at": utcnow()}


def _committed_unchanged(path: Path) -> bool:
    return (_git("ls-files", "--error-unmatch", str(path)) is not None
            and _git("diff", "--quiet", "HEAD", "--", str(path)) is not None)


def finalize(result: dict[str, Any], holdout_bytes: bytes, review: dict[str, Any] | None = None,
             review_path: Path | None = None) -> dict[str, Any]:
    """Verify a reviewed result against its question file and compute the verdict.

    Refuses when any machine-written part changed (records, provenance, criteria, frozen settings or
    the official flag), when the criteria or settings differ from the question file, or when the
    question file is not the one measured. An official result must also be anchored in its commit, and
    once every mark is filled its human review must match a sealed review file committed in git
    (`seal`), so the marks cannot be changed afterwards without it showing.
    """
    if result.get("schema") != RESULT_SCHEMA:
        raise ValueError("not a held-out result file")
    if "result_sha256" not in result:
        raise ValueError("result predates the integrity fields (2026-11-18); it cannot be finalized")
    if result_digest(result) != result["result_sha256"]:
        raise ValueError("the result was changed after the run (criteria, settings, provenance, official "
                         "flag or records); only excerpt_sufficient and human_note may be edited")
    prov = result["provenance"]
    if hashlib.sha256(holdout_bytes).hexdigest() != prov["holdout_sha256"]:
        raise ValueError("this is not the question file that was measured")
    holdout = json.loads(holdout_bytes.decode("utf-8"))
    if holdout.get("criteria") != result["criteria"] or holdout.get("frozen") != result["frozen"]:
        raise ValueError("criteria or frozen settings differ from the question file")
    if result["official"] and not _anchored(prov):
        raise ValueError("official result is not anchored: the recorded commit does not pin this question file")
    if records_digest(result["records"]) != result["records_sha256"]:
        raise ValueError("machine fields were changed after the run; only excerpt_sufficient and "
                         "human_note may be edited")
    for r in result["records"]:
        if r["kind"] != "answerable":
            allowed: tuple[object, ...] = ("n/a",)
        elif r["passed"]:
            allowed = (None, True, False)
        else:
            allowed = (False,)  # a question that failed on sources cannot be rescued by review
        if r["excerpt_sufficient"] not in allowed:
            raise ValueError(f"{r['id']}: excerpt_sufficient must be true or false for a passing answerable "
                             "question and must stay unchanged otherwise")
    marks, notes_sha = review_marks(result)
    complete = all(v is not None for v in marks.values())
    if review is not None:
        if (review.get("result_sha256") != result["result_sha256"]
                or review.get("holdout_sha256") != prov["holdout_sha256"]):
            raise ValueError("the sealed review belongs to another result")
        if review.get("marks") != marks or review.get("notes_sha256") != notes_sha:
            raise ValueError("the review in the result differs from the sealed review (marks or notes changed)")
    if result["official"] and complete:
        if review is None or review_path is None:
            raise ValueError("official result: seal the review (`seal`), commit the file, then pass --review")
        if not _committed_unchanged(review_path):
            raise ValueError("the sealed review file must be committed and unchanged since the last commit")
    return _label(verdict(result["records"], result["criteria"]), bool(result["official"]))


# -- CLI -------------------------------------------------------------------------

def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jarvis.memory.holdout_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate format and mix")
    c.add_argument("holdout", type=Path)
    c.add_argument("--corpus", type=Path, default=Path("tests/eval/recall_corpus.json"))
    c.add_argument("--dev", type=Path, default=Path("tests/eval/recall_benchmark.json"),
                   help="development benchmark; only used to reject identical question text")
    r = sub.add_parser("run", help="measure once and write per-question JSON")
    r.add_argument("holdout", type=Path)
    r.add_argument("--corpus", type=Path, default=Path("tests/eval/recall_corpus.json"))
    r.add_argument("--out", type=Path, required=True, help="result file under ./var")
    r.add_argument("--allow-unfrozen", action="store_true", help="rehearsal only; result is marked unofficial")
    r.add_argument("--manifest", type=Path, default=None,
                   help="committed JSON with holdout_sha256/corpus_sha256, for inputs kept under ./var")
    m = sub.add_parser("manifest", help="write the hash manifest for inputs kept under ./var")
    m.add_argument("holdout", type=Path)
    m.add_argument("--corpus", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True, help="manifest path to commit, e.g. tests/eval/x.manifest.json")
    f = sub.add_parser("finalize", help="verify and score a result after human review")
    f.add_argument("result", type=Path)
    f.add_argument("--holdout", type=Path, required=True, help="the question file that was measured")
    f.add_argument("--review", type=Path, default=None, help="committed sealed review (required for official results)")
    se = sub.add_parser("seal", help="freeze the completed human review into a file to commit")
    se.add_argument("result", type=Path)
    se.add_argument("--out", type=Path, required=True, help="e.g. tests/eval/history_holdout5.review.json")
    se.add_argument("--reviewer", required=True, help="who reviewed, recorded verbatim")
    args = ap.parse_args(argv)

    if args.cmd == "check":
        holdout, corpus = _load(args.holdout), _load(args.corpus)
        dev = [q["q"] for q in _load(args.dev).get("questions", [])] if args.dev.exists() else []
        problems = validate(holdout, corpus, dev_questions=dev)
        print("mix:", mix(holdout), "plan:", holdout.get("plan"))
        for p in problems:
            print("  -", p)
        print("ok" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1
    if args.cmd == "manifest":
        problems = validate(_load(args.holdout), _load(args.corpus))
        if problems:
            print("refusing: question file is not valid: " + "; ".join(problems), file=sys.stderr)
            return 2
        data = {"holdout_sha256": sha256_file(args.holdout), "corpus_sha256": sha256_file(args.corpus),
                "note": "Inputs are kept outside git (personal data); only their hashes are frozen here."}
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}; commit it before `run --manifest {args.out}`")
        return 0
    if args.cmd == "run":
        out = args.out.resolve()
        if Path("var").resolve() not in out.parents:
            print("refusing: --out must be under ./var", file=sys.stderr)
            return 2
        if out.exists():
            print("refusing: result file exists; a held-out set is measured once", file=sys.stderr)
            return 2
        root = Path(tempfile.mkdtemp(prefix="jarvis-holdout-"))
        try:
            result = run(args.holdout, args.corpus, root, allow_unfrozen=args.allow_unfrozen,
                         manifest_path=args.manifest)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        finally:
            shutil.rmtree(root, ignore_errors=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"official={result['official']} verdict={result['verdict']['outcome']} -> {out}")
        if result["official"]:
            record_usage(result, args.out)
            print(f"recorded in {USAGE_LEDGER}; commit it now (the next official run needs a clean tree)")
        return 0
    if args.cmd == "seal":
        try:
            sealed = seal(_load(args.result), args.reviewer)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        if args.out.exists():
            print("refusing: sealed review exists; a review is sealed once", file=sys.stderr)
            return 2
        args.out.write_text(json.dumps(sealed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}; commit it, then finalize with --review {args.out}")
        return 0
    try:
        review = _load(args.review) if args.review else None
        v = finalize(_load(args.result), args.holdout.read_bytes(), review, args.review)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps(v, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
